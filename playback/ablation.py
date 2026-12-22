"""Phase 5A lab only. No path to assistant actions or production speaker decisions."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from copy import copy
import json
from threading import Lock
import time

import numpy as np
import onnxruntime as ort

from playback import live_lab as lab
from playback.speech_check import (Models, raw_speaker_embedding, single_thread_options,
                                   MIN_BRIEF_PROBE, covered_samples)
from playback.voice_fusion import VoiceEncoder, combine
from playback.telephone_verifier import load_verifier

RATE = 16000
DIR = lab.ROOT/"models/speech-selection"
PRESETS = {"A":("dual","on"),"B":("ecapa","on"),"C":("wespeaker","on"),
           "D":("ecapa","conditional"),"E":("wespeaker","conditional"),"F":("native","on")}
CLOCK = time.perf_counter


def negative_limit(pairs, encoder):
    field = {"ecapa":"A","wespeaker":"B"}[encoder]
    values = [p[field] for p in pairs if p["kind"]=="different"]
    if len(values)<2 or not np.isfinite(values).all():
        return None
    return max(values)


def validate(options):
    if not isinstance(options,dict) or set(options)!={"encoder","isolation","trusted"}:
        raise ValueError("Invalid Phase 5A configuration")
    if options["encoder"] not in ("dual","ecapa","wespeaker","native"):
        raise ValueError("Unknown speaker model")
    if options["isolation"] not in ("on","conditional","off"):
        raise ValueError("Unknown extraction mode")
    if options["encoder"]=="native" and options["isolation"]!="on":
        raise ValueError("Native extraction needs VoxLock")
    intervals = options["trusted"]
    if (not isinstance(intervals,list) or len(intervals)>12 or
            any(not isinstance(pair,list) or len(pair)!=2 or
                not all(type(t) in (int,float) for t in pair) or
                not 0<=pair[0]<pair[1]<=180 for pair in intervals)):
        raise ValueError("Invalid trusted intervals")
    return options


class Profile:
    def __init__(self):
        self.data = {}
        self.lock = Lock()

    def run(self, name, fn, *args, **kwargs):
        t,c = CLOCK(),time.thread_time()
        try:
            return fn(*args,**kwargs)
        finally:
            wall,cpu = CLOCK()-t,time.thread_time()-c
            with self.lock:
                v = self.data.setdefault(name,[0,0.,0.])
                v[0] += 1
                v[1] += wall*1000
                v[2] += cpu*1000

    def snapshot(self):
        with self.lock:
            return {k:[n,round(w,2),round(c,2)] for k,(n,w,c) in self.data.items()}


class Measured:
    def __init__(self, obj, profile, name):
        self.obj, self.profile, self.name = obj, profile, name

    def __getattr__(self, key):
        return getattr(self.obj,key)

    def run(self,*args,**kwargs):
        return self.profile.run(self.name,self.obj.run,*args,**kwargs)

    def __call__(self,*args,**kwargs):
        return self.profile.run(self.name,self.obj,*args,**kwargs)


def instrument(model, profile):
    m = copy(model)
    m.asr = copy(model.asr)
    for attr in ("encoder","ctc"):
        setattr(m.asr,attr,Measured(getattr(model.asr,attr),profile,"SraVaani "+attr))
    m.turn_vad = Measured(model.turn_vad,profile,"Silero")
    if model.completion_model:
        m.completion_model = Measured(model.completion_model,profile,"Smart Turn")
    return m


class Encoders(Models):
    """Reuse the unchanged powerset segmentation and slot selection code."""
    def __init__(self, kind, profile):
        self.kind, self.profile = kind,profile
        self.secondary = None
        self.ec = self.we = self.verifier = self.limit = None
        if kind=="native":
            return
        def load(p):
            return ort.InferenceSession(str(DIR/p),single_thread_options(),providers=["CPUExecutionProvider"])
        self.segmentation = Measured(load("sherpa-onnx-pyannote-segmentation-3-0/model.onnx"),profile,"pyannote")
        self.segmentation_meta = self.segmentation.get_modelmeta().custom_metadata_map
        if kind in ("ecapa","dual"):
            self.ec = load("ecapa_tdnn.onnx")
        if kind in ("wespeaker","dual"):
            self.we = VoiceEncoder(DIR,single_thread_options())
        if kind=="dual":
            self.center = np.load(DIR/"telephone_mean.npy")
            self.verifier = load_verifier(DIR)
        else:
            path = lab.ROOT/".local-demo/phase2b/extended.json"
            if path.exists():
                self.limit = negative_limit(json.loads(path.read_text("utf8"))["pairs"],kind)

    def embed(self,audio,publish=None):
        v = {}
        if self.ec is not None:
            a = self.profile.run("ECAPA",raw_speaker_embedding,self.ec,audio)
            norm = np.linalg.norm(a)
            if not np.isfinite(norm) or not norm>0:
                raise ValueError("Invalid ECAPA embedding")
            v["ecapa"] = a/norm
        if self.we is not None:
            v["wespeaker"] = self.profile.run("WeSpeaker",self.we,audio)
        if self.verifier:
            v["dual"] = combine(v["ecapa"],v["wespeaker"],self.center)
        return v

    def consistent(self,a,b):
        if self.verifier:
            return (float(a["ecapa"]@b["ecapa"])>=.20 and
                    self.verifier.enrollment_score(a["dual"],b["dual"])>=self.verifier.enrollment_min)
        return self.limit is not None and float(a[self.kind]@b[self.kind])>self.limit

    def compare(self, anchors, v, n):
        scores = {}
        for k in ("ecapa","wespeaker"):
            if k in v:
                scores[k] = [float(a[k]@v[k]) for a in anchors]
        if self.verifier:
            z = self.profile.run("fusion",self.verifier.score,anchors[0]["dual"],anchors[1]["dual"],v["dual"],n)
            scores["trained"] = z
            match = z >= (self.verifier.brief_min if n<24000 else self.verifier.normal_min)
        else:
            match = self.limit is not None and min(scores[self.kind])>self.limit
        return scores,bool(match)


def tiles(regions):
    """Separate different speech bursts. Balance long windows without a tiny trailing tile."""
    for r in regions:
        a,b = r["start"],r["end"]
        count = max(1,(b-a+31999)//32000)
        for i in range(count):
            yield a+(b-a)*i//count,a+(b-a)*(i+1)//count,bool(r.get("tentative"))


def decision(probes, voiced, version):
    valid = [p for p in probes if p.get("clean") and p["version"]==version]
    covered = sum(p["end"]-p["start"] for p in valid)
    if len({p["turn"] for p in probes})>1 or any(
            p["start"]>=p["end"] or (i and probes[i-1]["end"]>p["start"])
            for i,p in enumerate(probes)):
        return "invalid_clock",0
    if not version:
        reason = "reference_required"
    elif any(p.get("overlap") for p in probes):
        reason = "overlap"
    elif any(p.get("match") is False for p in valid):
        reason = "speaker_conflict"
    elif not voiced or covered!=voiced or len(valid)!=len(probes):
        reason = "incomplete_coverage"
    elif not all(p.get("match") is True for p in valid):
        reason = "unscored"
    else:
        reason = "all_windows_match"
    return reason, round(100*covered/voiced,2) if voiced else 0


class Evidence:
    """One ordered worker per session. Freeze two disjoint, operator-designated turns."""
    def __init__(self, model, options, profile):
        self.model, self.opts, self.profile = model,validate(options),profile
        self.enc = profile.run("voice init",Encoders,options["encoder"],profile)
        self.candidates = deque(maxlen=6)
        self.held = deque(maxlen=6)
        self.anchors = ()
        self.anchor_ids = ()
        self.sample = None
        self.sample_id = None
        self.risk = False
        self.last_end = 0
        self.retrospective = []
        self.vox = None

    def trusted(self,left,right):
        return any(a*RATE<=left and right<=b*RATE for a,b in self.opts["trusted"])

    def inspect(self,key,base,x,submitted):
        if base<self.last_end or not len(x):
            raise ValueError("Repeated or empty turn")
        self.last_end = base+len(x)
        regions = self.model.speech_regions(x)
        voiced = sum(r["end"]-r["start"] for r in regions)
        version = int(bool(self.anchors))
        probes, cache = [],[]
        native = self.enc.kind=="native"
        trusted = bool(regions and self.trusted(base+regions[0]["start"],base+regions[-1]["end"]))
        for i,(a,b,weak) in enumerate(tiles(regions)):
            p = dict(id=f"{key}.{i+1}",turn=key,start=base+a,end=base+b,version=version,
                     voiced_ms=(b-a)/16,age_ms=(len(x)-b)/16)
            probes.append(p)
            if native or weak or b-a<MIN_BRIEF_PROBE:
                p["skip"] = "native" if native else "weak" if weak else "short"
                continue
            v,over,voice,conf,isolated,activity = self.enc.inspect_guard(x[a:b].tobytes(),enrolling=not version)
            p.update(overlap_pct=round(100*over,2),overlap=bool(over>=.18 or conf>=.08),
                     clean=bool(not isolated and over<.18 and conf<.08 and voice>=.45
                                and activity.solo and covered_samples(activity.solo)>=.45*(b-a)))
            if version:
                p["scores"],p["match"] = self.enc.compare(self.anchors,v,b-a)
            cache.append((p,v))
        status,coverage = decision(probes,voiced,version)
        if native:
            status = "native_unverified"
        clean = bool(probes and all(p.get("clean") for p in probes))
        if trusted and (clean or native) and self.sample is None and self.opts["isolation"]!="off":
            for r in regions:
                a = r["start"]
                if not r.get("tentative") and r["end"]-a>=48000:
                    self.sample = x[a:a+48000].astype("f")/32768
                    self.sample_id = key
                    break
        if not version and not native and clean and trusted:
            p,v = max(cache,key=lambda item:item[0]["voiced_ms"])
            if p["voiced_ms"]>=650:
                for prior,other in self.candidates:
                    if prior!=key and self.enc.consistent(other,v):
                        self.anchors = (other,v)
                        self.anchor_ids = (prior,key)
                        self.candidates.clear()
                        break
                if not self.anchors:
                    self.candidates.append((key,v))
        if not version and not native:
            self.held.append((key,cache,voiced))
            if self.anchors:
                for old,entries,n in self.held:
                    if old in self.anchor_ids:
                        continue
                    replay=[]
                    for item,v in entries:
                        scores,match=self.enc.compare(self.anchors,v,item["end"]-item["start"])
                        replay.append(dict(item,version=1,scores=scores,match=match))
                    reason,_=decision(replay,n,1)
                    self.retrospective.append(dict(turn=old,review=reason))
                self.held.clear()
        if status in ("overlap","speaker_conflict") or any(p.get("overlap") for p in probes):
            self.risk=True
        elif status=="all_windows_match":
            self.risk=False
        return dict(status=status,accepted=status=="all_windows_match",turn=key,start=base,end=base+len(x),
                    version=version,anchors=list(self.anchor_ids) if version else [],trusted=trusted,
                    voiced_ms=voiced/16,coverage=coverage,probes=probes,decision_ms=round((CLOCK()-submitted)*1000,2),
                    decision_age_ms=probes[-1]["age_ms"] if probes else None,
                    overlap_pct=max((p.get("overlap_pct",0) for p in probes),default=None) if cache else None)


class Isolation:
    """Switch only at a natural boundary. Never discard a delayed tail."""
    def __init__(self,evidence):
        self.ev = evidence
        self.status = "off"
        self.stream = None
        self.count = 0
        self.reason = "off"
        self.pending = 0

    def feed(self,pcm,*,final,between_turns):
        ev = self.ev
        frames=[]
        if between_turns and pcm:
            want = getattr(self,"force",ev.opts["isolation"]=="on" or ev.risk)
            if not want and self.stream:
                frames.append(ev.profile.run("VoxLock",self.stream.flush))
                self.stream=None
            if want and ev.sample is not None and self.stream is None:
                if ev.vox is None:
                    from voxlock import VoxLock
                    ev.vox=ev.profile.run("Vox init",VoxLock,model_dir=DIR/"voxlock",threads=getattr(self,"threads",2),precision="int8")
                self.stream=ev.profile.run("Vox enrollment",ev.vox.stream,ev.sample)
                if getattr(self,"observe_stream",None):
                    self.stream=self.observe_stream(self.stream)
                self.count+=1
            self.reason = ("awaiting trusted 3 s" if ev.sample is None else
                           "prior conflict" if want and ev.opts["isolation"]=="conditional" else
                           "trusted sample" if want else "no preceding conflict")
            self.status="active" if self.stream else "standby"
        x=np.frombuffer(pcm,"<i2").astype("f")/32768
        if self.stream:
            if len(x):
                frames.append(ev.profile.run("VoxLock",self.stream.push,x))
            if final:
                frames.append(ev.profile.run("VoxLock",self.stream.flush))
        else:
            frames.append(x)
        y=np.concatenate(frames)
        self.pending+=len(x)-len(y)
        if not np.isfinite(y).all() or self.pending<0 or (final and self.pending):
            raise ValueError("Extraction clock mismatch")
        return np.clip(np.rint(y*32768),-32768,32767).astype("<i2").tobytes()


class AblationSession(lab.Session):
    def __init__(self,model,config,options,*,prior=None,offset=0):
        self.offset = offset
        self.profile = prior.profile if prior else Profile()
        local = instrument(model,self.profile)
        super().__init__(local,None,config)
        self.ev = prior or Evidence(local,options,self.profile)
        self.config = {**config,"ablation":options}
        self.inventory.update(verification=self.ev.enc.kind,
                              voxlock=lab.version("voxlock") if options["isolation"]!="off" else None)
        self.pipe = Isolation(self.ev)
        if options["isolation"]!="off":
            if not lab.isolation_available():
                raise lab.server.ClientError(409,"VoxLock missing")
            self.stream.caller_audio = self.pipe
        self.worker = ThreadPoolExecutor(max_workers=1,thread_name_prefix="ablation")
        self.pending = deque()
        self.history = bytearray()
        self.start_sample = 0
        self.latest = {}
        self.opening = deque(maxlen=6)
        self.elapsed_work = 0.
        self.closed = False

    def close(self):
        self.worker.shutdown(wait=False,cancel_futures=True)
        self.pending.clear()
        self.history.clear()
        self.opening.clear()
        self.closed = True

    def drain(self,final):
        updates = []
        deadline = CLOCK()+2 if final else CLOCK()
        while self.pending:
            card,future = self.pending[0]
            if not final and not future.done():
                break
            self.pending.popleft()
            try:
                evidence = future.result(timeout=max(0.,deadline-CLOCK()))
                if evidence["turn"]!=card["sample_start"]:
                    raise ValueError("Wrong turn")
            except TimeoutError:
                evidence = dict(status="timeout",accepted=False)
            except Exception:
                evidence = dict(status="analysis_error",accepted=False)
            self.latest = evidence
            card.update(speaker=evidence,held=not evidence["accepted"] or not card["text"])
            if card["held"] and card["text"]:
                self.opening.append((card["sample_start"],card["text"]))
            updates.append(dict(id=card["id"],held=card["held"],speaker=evidence))
        return updates

    def feed(self,data,final=False):
        if self.closed:
            raise ValueError("Closed session")
        begin = CLOCK()
        updates = self.drain(False)
        self.history.extend(data)
        cap = 2*RATE*32
        if len(self.history)>cap:
            del self.history[:-cap]
        result = super().feed(data,final)
        for card in sorted(result["cards"],key=lambda c:c["end"]):
            end = round(card["end"]*RATE)
            start = self.start_sample
            self.start_sample=end
            key = start+self.offset
            card.update(sample_start=key,sample_end=end+self.offset,
                        endpoint_ms=round(1000*(self.samples/RATE-card["last"]+CLOCK()-begin),1)
                        if card.get("last") is not None else None,
                        isolation=self.pipe.status,activation=self.pipe.reason,
                        held=True,speaker=dict(status="pending",accepted=False))
            left = self.samples-len(self.history)//2
            if start<left or end<=start or end>self.samples:
                card["speaker"]["status"]="incomplete_clock"
            elif len(self.pending)>=3:
                card["speaker"]["status"]="worker_busy"
            else:
                x=np.frombuffer(bytes(self.history[2*(start-left):2*(end-left)]),"<i2")
                job=self.worker.submit(self.profile.run,"speaker worker",self.ev.inspect,key,key,x,CLOCK())
                self.pending.append((card,job))
        updates.extend(self.drain(final))
        result["updates"]=updates
        ev=self.ev
        info=result["stats"]
        timing=self.profile.snapshot()
        info.update(profile=timing, activations=self.pipe.count,activation=self.pipe.reason,
                    isolation=self.pipe.status, encoder=ev.enc.kind,
                    enrolled=list(ev.anchor_ids), sample_id=ev.sample_id, retro=list(ev.retrospective),
                    probe=f"{len(self.pending)} pending", evidence=self.latest,
                    reference="two frozen" if ev.anchors else "operator sample" if ev.sample is not None
                    else f"{len(ev.candidates)} candidates",
                    available=ev.enc.limit is not None if ev.enc.kind in ("ecapa","wespeaker") else True)
        elapsed=CLOCK()-begin
        self.elapsed_work+=elapsed
        info["ms"]=round(1000*elapsed,2)
        info["rtf"]=round(self.elapsed_work*RATE/max(1,self.samples),3)
        info["cpu"]=round(100*(time.process_time()-self.cpu)/max(.001,CLOCK()-self.clock),1)
        info["ram"]=lab.memory()
        if final:
            self.close()
        return result
