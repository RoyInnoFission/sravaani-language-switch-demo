"""Standalone CPU speaker experiment. Outputs scalar scores locally, never embeddings."""
from collections import defaultdict
from dataclasses import dataclass, field
from hashlib import file_digest, sha256
from itertools import combinations
from pathlib import Path
import argparse
import json
import os
import threading
import time
import wave

import numpy as np
from scipy.signal import resample_poly

from benchmarks.phase01 import peak_mb, read_clip
from benchmarks.phase1b_review import development, load
from benchmarks.phase2b_review import LOCAL, reviews
from playback.speech_check import (speaker_encoder, single_thread_options, speaker_features,
                                   raw_speaker_embedding, MIN_BRIEF_PROBE)
from playback.voice_fusion import VoiceEncoder, combine, features
from playback.telephone_verifier import load_verifier

DURATIONS = (200,300,500,650,800,1000,1500,2000,3000)
DIR = Path("models/speech-selection")
ENROLL = 10400


def unit(a):
    norm = np.linalg.norm(a)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Invalid speaker vector")
    return a/norm


def verify_pins():
    from faster_whisper.vad import get_assets_path
    pins = json.loads(Path("benchmarks/phase01-models.json").read_text())
    files = [(p,p.as_posix()) for p in (DIR/"ecapa_tdnn.onnx",DIR/"voxceleb_resnet34_LM.onnx",
                                        DIR/"telephone_mean.npy",DIR/"telephone_verifier.npz")]
    files.append((Path(get_assets_path())/"silero_vad_v6.onnx","faster_whisper/assets/silero_vad_v6.onnx"))
    for p,key in files:
        with p.open("rb") as f:
            if file_digest(f,"sha256").hexdigest()!=pins[key]:
                raise ValueError("Model pin mismatch")


def voice_mask(pcm, vad):
    # Reuse only the pure frame decision function. Never instantiate the turn model.
    from playback.turn_routing import turn_speech_regions
    audio = pcm.astype("float32")/32768
    rms = float(np.sqrt(np.mean(audio**2)))
    gain = min(20.,.03/max(rms,1e-8))
    prob = vad(np.pad(np.clip(audio*gain,-1,1),(0,512-len(audio)%512)))
    mask = np.zeros(len(audio),bool)
    for r in turn_speech_regions(prob,len(audio)):
        mask[r["start"]:r["end"]] = True
    return mask


def bounds(mask, length):
    """Earliest maximum-support contiguous crop on the original source clock."""
    if length > len(mask) or length <= 0:
        raise ValueError("No padding permitted")
    counts = np.r_[0,np.cumsum(mask)]
    start = int(np.argmax(counts[length:]-counts[:-length]))
    return start,start+length


@dataclass(eq=False)
class View:
    key: str
    n: int
    voiced: int
    quality: float
    ecapa: np.ndarray = field(repr=False)
    wespeaker: np.ndarray = field(repr=False)
    fused: object = field(repr=False)
    audio: np.ndarray = field(repr=False)


class Encoders:
    def __init__(self):
        self.ec = speaker_encoder(DIR)
        self.we = VoiceEncoder(DIR,single_thread_options())
        self.center = np.load(DIR/"telephone_mean.npy",allow_pickle=False)
        self.latency = defaultdict(list)
        self.max_norm_error = 0.
        self.max_feature_mean = [0.,0.]
        self.max_resample_error = 0
        self.clipped = self.samples = 0
        self.sensitivity = []
        self.alternate = {}
        if self.center.shape!=(448,) or not np.isfinite(self.center).all():
            raise ValueError("Invalid telephone mean")

    def view(self,key,pcm,mask):
        audio = pcm.astype(np.float32)/32768
        t = time.perf_counter()
        a = unit(raw_speaker_embedding(self.ec,audio))
        mid = time.perf_counter()
        b = self.we(audio)
        end = time.perf_counter()
        self.latency["ECAPA"].append((mid-t)*1000)
        self.latency["WeSpeaker"].append((end-mid)*1000)
        if a.shape!=(192,) or b.shape!=(256,):
            raise ValueError("Unexpected output dimension")
        f = combine(a,b,self.center)
        for z in (a,b,f.joint):
            self.max_norm_error = max(self.max_norm_error,abs(float(np.linalg.norm(z))-1))
        for i,feats in enumerate((speaker_features(audio),features(audio))):
            if feats.shape[2]!=80 or not np.isfinite(feats).all():
                raise ValueError("Invalid filterbank")
            self.max_feature_mean[i] = max(self.max_feature_mean[i],float(abs(feats.mean(axis=1)).max()))
        quality = float(mask.mean()*(1-np.mean((pcm==-32768)|(pcm==32767))))
        return View(key,len(pcm),int(mask.sum()),quality,a,b,f,audio)

    def audit(self,path,pcm,view,left,right):
        with wave.open(str(path),"rb") as f:
            src = np.frombuffer(f.readframes(f.getnframes()),"<i2")
        if len(pcm)!=2*len(src):
            raise ValueError("Clock mismatch")
        raw = resample_poly(src.astype(np.float64),2,1)
        self.samples += len(raw)
        self.clipped += int(((np.rint(raw)<-32768)|(np.rint(raw)>32767)).sum())
        self.max_resample_error = max(self.max_resample_error,int(np.abs(
            pcm.astype(float)-np.clip(np.rint(raw),-32768,32767)).max()))
        # A paired sensitivity control, not a native wideband reference.
        alt = resample_poly(src.astype(np.float64),2,1,window=("kaiser",8.6))
        signal = np.clip(np.rint(alt[left:right]),-32768,32767).astype("float32")/32768
        a = unit(raw_speaker_embedding(self.ec,signal))
        b = self.we(signal)
        self.sensitivity.append([float(a@view.ecapa),float(b@view.wespeaker)])
        self.alternate[view.key] = View(view.key,view.n,view.voiced,view.quality,a,b,
                                        combine(a,b,self.center),signal)

    def feature_pool(self,refs):
        # Only for reviewed distinct same-patient sources. Separate CMN per reply.
        # The network sees an artificial feature boundary. No PCM is stitched.
        if len({r.key for r in refs})!=len(refs) or len({r.key.split("-")[0] for r in refs})!=1:
            raise ValueError("Unrelated or repeated references")
        def run(model,fn):
            x = np.concatenate([fn(r.audio) for r in refs],axis=1)
            return unit(model.run(None,{model.get_inputs()[0].name:x})[0].reshape(-1))
        return combine(run(self.ec,speaker_features),run(self.we.model,features),self.center)


def centroid(refs,weights):
    if min(weights)<=0:
        raise ValueError("Each reference needs speech support")
    mean = np.average([r.fused.joint for r in refs],axis=0,weights=weights)
    return np.r_[np.sqrt(.4)*unit(mean[:192]),np.sqrt(.6)*unit(mean[192:])]


def pair(a,b):
    if a.key==b.key:
        raise ValueError("Overlapping source")
    left,right = a.fused.joint,b.fused.joint
    return dict(A=float(a.ecapa@b.ecapa),B=float(a.wespeaker@b.wespeaker),
                C=float(left@right),ec_center=float(left[:192]@right[:192])/.4,
                we_center=float(left[192:]@right[192:])/.6)


def compare(refs,q,v):
    a,b = refs
    if a.key==b.key or a.key.split("-")[0]!=b.key.split("-")[0]:
        raise ValueError("Invalid reference pair")
    first,second = pair(a,q),pair(b,q)
    avg = {k:(first[k]+second[k])/2 for k in first}
    agreement = v.enrollment_score(a.fused,b.fused)
    eligible = min(a.voiced,b.voiced)>=ENROLL and q.voiced>=MIN_BRIEF_PROBE
    trained = v.score(a.fused,b.fused,q.fused,q.voiced)
    limit = float(v.brief_min if q.voiced<24000 else v.normal_min)
    return dict(**avg,D=trained,E=float(centroid(refs,[a.voiced,b.voiced])@q.fused.joint),
                F=min(first["C"],second["C"]),
                G=float(centroid(refs,[a.quality,b.quality])@q.fused.joint),
                enrollment_score=agreement,agreement=bool(float(a.ecapa@b.ecapa)>=.2 and
                                                         agreement>=v.enrollment_min),
                eligible=eligible,limit=limit,passed=bool(trained>=limit) if eligible else None)


def trial_keys(groups,labels):
    """Pin first two duration-eligible references without model-score selection downstream."""
    patients = {}
    for i,group in groups.items():
        patients[i] = [k for k in group if labels["clips"].get(k,{}).get("label")=="patient"]
    controls = []
    for key,answer in labels["comparisons"].items():
        if answer!="different":
            continue
        a,b,q = key.split("|")
        if not (any(a in ks and b in ks for ks in patients.values()) and
                any(q in ks and a not in ks for ks in patients.values()) and a!=b):
            raise ValueError("Invalid reviewed control")
        controls.append((a,b,q))
    return patients,controls


def describe(view):
    return dict(source=view.key,window_ms=view.n/16,voiced_ms=view.voiced/16)


def experiment(root,extended=False):
    from faster_whisper.vad import get_vad_model
    verify_pins()
    groups = development(root)
    labels = reviews(groups) if extended else load(groups)
    patients,controls = trial_keys(groups,labels)
    paths = {k:groups[i][k] for i,keys in patients.items() for k in keys}
    if not controls or not 3<=len(paths)<=46:
        raise ValueError("Need confirmed trials")
    vad = get_vad_model()
    v = load_verifier(DIR)
    enc = Encoders()
    seen,cache,source = set(),{},{}
    for key,path in paths.items():
        pcm = read_clip(path)
        fingerprint = sha256(pcm).digest()
        if fingerprint in seen:
            raise ValueError("Duplicated waveform")
        seen.add(fingerprint)
        source[key] = (pcm,voice_mask(pcm,vad))

    def get(k,ms=0):
        if (k,ms) not in cache:
            pcm,mask = source[k]
            n = ms*16 if ms else min(48000,len(pcm))
            left,right = bounds(mask,n)
            item = enc.view(k,pcm[left:right],mask[left:right])
            if not ms:
                enc.audit(paths[k],pcm,item,left,right)
            cache[k,ms] = item
        return cache[k,ms]

    natural = {k:get(k) for k in paths}
    def eligible(k):
        return natural[k].voiced>=ENROLL
    pairs,plans = [],[]
    for keys in patients.values():
        for a,b in combinations(keys,2):
            pairs.append(dict(kind="same",keys=[a,b],**pair(get(a),get(b))))
        refs = [k for k in keys if eligible(k)][:2]
        if len(refs)==2:
            plans.extend(("same",*refs,k) for k in keys if k not in refs)
    negative = set()
    for a,b,q in controls:
        for r in (a,b):
            key = tuple(sorted([r,q]))
            if key not in negative:
                pairs.append(dict(kind="different",keys=[r,q],**pair(get(r),get(q))))
                negative.add(key)
        if eligible(a) and eligible(b):
            plans.append(("different",a,b,q))
    trials,learning = [],[]
    stacked_cache = {}
    for kind,a,b,q in plans:
        refs = [get(a),get(b)]
        for ms in (0,)+DURATIONS:
            if ms and len(source[q][0])<=16*ms:
                continue
            query = get(q,ms)
            trial = dict(kind=kind,refs=[a,b],crop_ms=ms,original_ms=len(source[q][0])/16,**describe(query))
            trial.update(compare(refs,query,v))
            if not ms:
                alt = enc.alternate
                trial["resampled"] = compare([alt[a],alt[b]],alt[q],v)
            trials.append(trial)
        # Same probe and source-disjoint, matched short reference lengths across methods.
        for ms in (300,500,650,800):
            if any(len(source[k][0])<=16*ms for k in (a,b)):
                continue
            short = [get(a,ms),get(b,ms)]
            if not all(s.voiced for s in short):
                continue
            target = get(q)
            stats = compare(short,target,v)
            if (a,b,ms) not in stacked_cache:
                stacked_cache[a,b,ms] = enc.feature_pool(short)
            stacked = stacked_cache[a,b,ms]
            learning.append(dict(kind=kind,refs=[a,b],source=q,ms=ms,
                                 speech_ms=sum(s.voiced for s in short)/16,
                                 single=pair(short[0],target)["C"],centroid=stats["E"],
                                 independent=stats["F"],frame_pool=float(stacked.joint@target.fused.joint)))
    timings = {k:np.percentile(xs,[50,95]).round(3).tolist() for k,xs in enc.latency.items()}
    return dict(clips=len(paths),groups=sum(bool(x) for x in patients.values()),controls=len(controls),
                sources=[dict(**describe(item),original_ms=len(source[k][0])/16) for k,item in natural.items()],
                pairs=pairs,trials=trials,learning=learning,latency_ms=timings,
                measured_views=len(cache),max_feature_mean=enc.max_feature_mean,
                max_norm_error=enc.max_norm_error,conversion_error=enc.max_resample_error,
                clipped=enc.clipped,samples=enc.samples,
                alternative_resampler_min_median=np.percentile(enc.sensitivity,[0,50],axis=0).tolist(),
                enrollment_limit=float(v.enrollment_min))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--extended",action="store_true",help="Include independently reviewed additions")
    parser.add_argument("--repeat",action="store_true",help="Repeat expanded panel without overwriting its scores")
    args = parser.parse_args()
    if args.repeat:
        args.extended = True
    start,cpu = time.perf_counter(),time.process_time()
    timer = threading.Timer(240 if args.repeat else 645,lambda:os._exit(124))
    timer.daemon = True
    timer.start()
    result = experiment(args.root,args.extended)
    result.update(seconds=round(time.perf_counter()-start,2),cpu_seconds=round(time.process_time()-cpu,2),
                  peak_mib=round(peak_mb(),1))
    LOCAL.mkdir(parents=True,exist_ok=True)
    name = "extended" if args.extended else "scores"
    if args.repeat:
        previous = json.loads((LOCAL/"extended.json").read_text("utf8"))
        if previous["sources"]!=result["sources"]:
            raise ValueError("Panel changed")
        result["same_scores"] = all(result[k]==previous[k] for k in ("pairs","trials","learning"))
        name = "repeat"
    pending = LOCAL/(name+".tmp")
    pending.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    pending.replace(LOCAL/(name+".json"))
    print("Scored",result["clips"],"reviewed recordings in",result["seconds"],"seconds")
    timer.cancel()


if __name__=="__main__":
    main()
