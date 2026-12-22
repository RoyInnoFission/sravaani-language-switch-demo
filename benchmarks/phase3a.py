"""Private VoxLock development replay. No HTTP, assistant actions or saved audio/text."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
import argparse
import json
import os
import threading
import time

import numpy as np

from benchmarks.phase01 import peak_mb, read_clip, replay
from benchmarks.phase2b import bounds, trial_keys, verify_pins, voice_mask
from benchmarks.phase2b_review import development, reviews
from playback.speech_check import (CallerIdentity, SpeechChecks, raw_speaker_embedding,
                                   single_thread_options, speaker_encoder)
from playback.voice_fusion import VoiceEncoder

RATE = 16000
SAMPLE = 3*RATE
STEP = 640
ROOT = Path("models/speech-selection")
LOCAL = Path(".local-demo/phase3a")


def load_original():
    from voxlock import VoxLock
    from voxlock.core import REVISION
    path = ROOT/"voxlock"
    pin = json.loads((path/"revision.json").read_text())
    manifest = json.loads(Path("benchmarks/phase01-models.json").read_text())
    if version("voxlock")!="1.3.1" or pin["revision"]!=REVISION:
        raise ValueError("Unexpected VoxLock version")
    for name in ("enroll.onnx","chunk_int8.onnx"):
        with (path/name).open("rb") as f:
            digest = file_digest(f,"sha256").hexdigest()
        if not digest==pin["sha256"][name]==manifest[(path/name).as_posix()]:
            raise ValueError("Checkpoint mismatch")
    return VoxLock(model_dir=path,precision="int8",threads=2)


def power(x):
    x = np.asarray(x,dtype=np.float64)
    return float(np.mean(x*x))


def db(ratio):
    return 10*np.log10(max(1e-12,ratio))


def sisdr(clean,estimate):
    s = clean.astype(float)-np.mean(clean,dtype=float)
    y = estimate.astype(float)-np.mean(estimate,dtype=float)
    if not power(s) or not power(y):
        return None
    projected = s*(np.sum(y*s)/np.sum(s*s))
    return float(db(power(projected)/max(1e-20,power(y-projected))))


def quality(source,out,target,mask):
    if len(source)!=len(out) or not np.isfinite(out).all() or not power(source):
        raise ValueError("Invalid extraction")
    row = dict(gain_db=float(db(power(out)/power(source))))
    if target is None:
        return row
    row["sisdr"] = sisdr(target,out)
    if not np.array_equal(target,source):
        initial = sisdr(target,source)
        row["input_sisdr"] = initial
        if row["sisdr"] is not None and initial is not None:
            row["improvement"] = row["sisdr"]-initial
        # Least-squares attribution of the two known synthetic sources.
        basis = np.stack([target,source-target],axis=1).astype(float)
        gain = np.linalg.lstsq(basis,out.astype(float),rcond=None)[0]
        row["background_projection_db"] = float(db(gain[1]**2))
    else:
        kept = total = 0
        for i in range(0,len(source),320):
            region = mask[i:i+320]
            a,b = target[i:i+320][region],out[i:i+320][region]
            if len(a) and power(a)>0:
                total += len(a)
                if power(b)>=.01*power(a):
                    kept += len(a)
        row.update(supported=total,preserved=kept)
    return row


def mixture(patient,other,sir):
    if len(other)<len(patient) or not power(other[:len(patient)]) or not power(patient):
        raise ValueError("Insufficient mixture support")
    noise = other[:len(patient)]
    background = noise*np.sqrt(power(patient)/power(noise)*10**(-sir/10))
    scale = max(1.,float(np.max(np.abs(patient+background)))/.95)
    return ((patient+background)/scale).astype("f"),(patient/scale).astype("f")


def run_stream(stream,x,*,paced=False):
    """Native push loop. Flush once per known segment and preserve the model's state."""
    frames,work,lag = [],[],[]
    t0 = time.perf_counter()
    locked = None
    for i in range(0,len(x),STEP):
        chunk = x[i:i+STEP]
        due = t0+(i+len(chunk))/RATE
        if paced:
            time.sleep(max(0,due-time.perf_counter()))
        t = time.perf_counter()
        frames.append(stream.push(chunk))
        done = time.perf_counter()
        work.append(done-t)
        if paced:
            lag.append((done-due)*1000)
        if locked is None and getattr(stream,"locked",False):
            locked = i+len(chunk)
    t = time.perf_counter()
    frames.append(stream.flush())
    tail = time.perf_counter()-t
    out = np.concatenate(frames)
    if len(out)!=len(x) or not np.isfinite(out).all():
        raise ValueError("Invalid sample clock")
    return out,dict(push=work,lag=lag,tail=tail,lock_sample=locked)


def fragmented(vl,ref,x):
    # Fixed 800 ms test cuts WITHIN a real recording. Leave no tail shorter than a frame.
    cuts = [0]+list(range(12800,len(x)-512,12800))+[len(x)]
    pieces = []
    for a,b in zip(cuts,cuts[1:]):
        pieces.append(run_stream(vl.stream(ref),x[a:b])[0])
    return np.concatenate(pieces)


def pcm16(y):
    return np.clip(np.rint(y*32768),-32768,32767).astype("<i2")


def summary(times):
    return np.percentile(times,[50,95]).round(2).tolist() if times else []


class Observer:
    """Read-only, one asynchronous job at a time. No veto or write into the stream."""
    def __init__(self):
        self.ec = speaker_encoder(ROOT)
        self.we = VoiceEncoder(ROOT,single_thread_options())
        self.pool = ThreadPoolExecutor(1)

    def vectors(self,x):
        a = raw_speaker_embedding(self.ec,x)
        return a/np.linalg.norm(a),self.we(x)

    def compare(self,anchor,x):
        return [float(a@b) for a,b in zip(anchor,self.vectors(x))]

    def process(self,stream,x,anchor):
        # End the observation window after 800 ms or at end for shorter probes.
        parent = self
        class Tap:
            def __init__(self):
                self.n = 0
                self.future = None

            def push(self,chunk):
                self.n += len(chunk)
                if self.future is None and self.n>=min(len(x),12800):
                    self.future = parent.pool.submit(parent.compare,anchor,x[:self.n].copy())
                return stream.push(chunk)

            def flush(self):
                return stream.flush()
        tap = Tap()
        y,timing = run_stream(tap,x,paced=True)
        timing["ready"] = tap.future.done()
        timing["cosines"] = tap.future.result()
        return y,timing


def panel(groups,labels,pcm,masks,clean):
    patients,controls = trial_keys(groups,labels)
    cases = []
    for keys in patients.values():
        refs = [k for k in keys if len(pcm[k])>=SAMPLE and k in clean]
        if not refs or len(keys)<2:
            continue
        key = refs[0]
        a,b = bounds(masks[key],SAMPLE)
        # Keep only probes recorded after the independent opening.
        target = keys[keys.index(key)+1:]
        if not target:
            continue
        negatives = []
        for first,second,q in controls:
            if key in (first,second):
                negatives.append(q)
            elif key==q:
                negatives.extend([first,second])
        cases.append((key,a,b,target,list(dict.fromkeys(negatives))))
    return cases,controls


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    args = ap.parse_args()
    start = time.perf_counter()
    timer = threading.Timer(830,lambda:os._exit(124))
    timer.daemon = True
    timer.start()
    os.environ.update(SRAVAANI_HI_FINAL="precision",SRAVAANI_EN_FINAL="whisper",
                      SRAVAANI_REQUIRE_CALLER_MATCH="on",SRAVAANI_CALLER_FUSION="trained",
                      SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on",SRAVAANI_CALLER_ISOLATION="off")
    from playback.turn_routing import TurnModel
    from voicebot_worker import warm_final_models
    verify_pins()
    vl = load_original()
    groups = development(args.root)
    labels = reviews(groups)
    patients,controls = trial_keys(groups,labels)
    pcm = {k:read_clip(groups[i][k]) for i,keys in patients.items() for k in keys}
    if len(pcm)>46 or not controls:
        raise ValueError("Expected reviewed development subset")
    prior = json.loads(Path(".local-demo/phase1b/diagnostics.json").read_text())
    clean = {r["key"] for r in prior["rows"] if (r["sample"] or {}).get("clean")}
    audio = {k:x.astype("f")/32768 for k,x in pcm.items()}
    model = TurnModel()
    masks = {k:voice_mask(x,model.turn_vad) for k,x in pcm.items()}
    cases,controls = panel(groups,labels,pcm,masks,clean)
    if not cases:
        raise ValueError("No disjoint reference")
    checks = SpeechChecks(ROOT)
    checks.load_models()
    warm_final_models()
    observer = Observer()
    LOCAL.mkdir(exist_ok=True,parents=True)
    result = dict(version=version("voxlock"),clips=len(pcm),panels=[],opening={},trials=[])
    latency = {}

    def save():
        result.update(seconds=round(time.perf_counter()-start,2),peak_mib=round(peak_mb(),1))
        temp = LOCAL/"results.tmp"
        temp.write_text(json.dumps(result,indent=2,allow_nan=False))
        temp.replace(LOCAL/"results.json")
        print("Checkpoint",len(result["trials"]),result["seconds"],flush=True)

    def decode(y):
        return bool(model.asr.transcribe(pcm16(y).tobytes(),"mixed").strip())

    def baseline(caller,y):
        text,counts,work,delays = replay(model,checks,caller,pcm16(y),None,True)
        return dict(text=bool(text.strip()),work=work,finish_ms=delays[-1],events=dict(counts))

    # Independent one-source opening stress. Lock time is observed before the first
    # sample of any later speaker. Count each distinct source once per role.
    background = {q for a,b,q in controls}
    opening = {keys[0] for keys in patients.values() if keys}
    locks = {}
    for k in sorted(background|opening):
        stream = vl.live()
        y,timing = run_stream(stream,audio[k])
        locks[k] = bool(stream.locked)
        if not stream.locked and not np.array_equal(y,audio[k]):
            raise ValueError("Unexpected automatic pass-through")
    for name,keys in (("target_first",opening),("other_first",background)):
        result["opening"][name] = dict(total=len(keys),locked=sum(locks[k] for k in keys),
                                        long=sum(len(audio[k])>=SAMPLE for k in keys))
    save()

    for index,(key,a,b,tests,others) in enumerate(cases):
        ref = audio[key][a:b].copy()
        if key in tests or key in others or len(ref)!=SAMPLE:
            raise ValueError("Reference overlap")
        support = int(masks[key][a:b].sum())
        primary = support==SAMPLE
        meta = dict(fully_voiced=primary,reference_ms=support/16,natural=len(tests))
        result["panels"].append(meta)
        t = time.perf_counter()
        known = vl.stream(ref)
        meta["setup_ms"] = (time.perf_counter()-t)*1000
        parallel = vl.stream(ref)
        anchor = observer.vectors(ref)
        live = vl.live()
        _,opening_timing = run_stream(live,audio[key])
        meta["auto_lock_sample"] = opening_timing["lock_sample"]
        # Independent array copies of a pristine, warmed state. Share only model sessions.
        pristine = deepcopy(live,{id(vl):vl})
        meta["auto_opening_work"] = sum(opening_timing["push"])+opening_timing["tail"]
        caller = CallerIdentity(isolate_caller=False)
        baseline(caller,audio[key])
        after_open = deepcopy(caller)

        def evaluate(name,x,target,mask,natural=False):
            if natural:
                c,e,d = known,parallel,live
                guard = caller
            else:
                # Identical uncontaminated start for each counterfactual.
                c,e,d = vl.stream(ref),vl.stream(ref),deepcopy_live()
                guard = deepcopy(after_open)
            row = dict(panel=index,condition=name,seconds=len(x)/RATE,
                       voiced_ms=int(mask.sum())/16 if mask is not None else None)
            t = time.perf_counter()
            row["A"] = dict(text=decode(x),work=time.perf_counter()-t)
            row["B"] = baseline(guard,x)
            out = {}
            for arm,stream in (("C",c),("D",d),("E",e)):
                if arm=="D" and not stream.locked:
                    row[arm] = dict(unavailable=True)
                    continue
                cpu = time.process_time()
                if arm=="E":
                    y,timing = observer.process(stream,x,anchor)
                else:
                    y,timing = run_stream(stream,x,paced=True)
                compute = time.process_time()-cpu
                out[arm] = y
                stats = quality(x,y,target,mask)
                stats.update(work=sum(timing["push"])+timing["tail"],cpu=compute,
                             tail_ms=timing["tail"]*1000)
                t = time.perf_counter()
                stats["text"] = decode(y)
                stats["decode_ms"] = (time.perf_counter()-t)*1000
                if arm=="E":
                    stats.update(observer_done=timing["ready"],cosines=timing["cosines"])
                times = latency.setdefault(arm,[[],[]])
                times[0].extend(1000*z for z in timing["push"])
                times[1].extend(timing["lag"])
                row[arm] = stats
            row["identical_ce"] = np.array_equal(out["C"],out["E"])
            y = run_stream(vl.stream(ref),x)[0]
            row["fresh"] = dict(**quality(x,y,target,mask),text=decode(y))
            if len(x)>12800:
                z = fragmented(vl,ref,x)
                row["reset"] = dict(**quality(x,z,target,mask),text=decode(z))
            result["trials"].append(row)
            save()

        def deepcopy_live():
            return deepcopy(pristine,{id(vl):vl})

        for k in tests:
            evaluate("patient" if k in clean else "patient_flagged",audio[k],audio[k],masks[k],True)
        if primary:
            good = [k for k in tests if k in clean]
            if good:
                k = min(good,key=lambda j:len(audio[j]))
                quiet = audio[k]*.1
                evaluate("quiet",quiet,quiet,masks[k])
                for ms in (300,650):
                    l,r = bounds(masks[k],ms*16)
                    short = audio[k][l:r]
                    evaluate("crop"+str(ms),short,short,masks[k][l:r])
            for q in others:
                if q not in clean:
                    continue
                evaluate("other",audio[q],None,None)
                for k in good:
                    if len(audio[q])>=len(audio[k]):
                        for sir in (0,-6):
                            x,target = mixture(audio[k],audio[q],sir)
                            evaluate("mix"+str(sir),x,target,masks[k])
    observer.pool.shutdown()
    checks.work.shutdown()
    result["timing"] = {k:dict(push_ms=summary(v[0]),lag_ms=summary(v[1])) for k,v in latency.items()}
    result["complete"] = True
    save()
    timer.cancel()


if __name__=="__main__":
    main()
