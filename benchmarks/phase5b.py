"""Paced continuous synthetic timelines from the reviewed, development-only source panel."""
import argparse
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from uuid import uuid4

import numpy as np

from benchmarks.phase5a import scenarios, configure, pins
from playback import live_lab as lab
from playback.realtime import create, light_encoder
from playback.speech_check import SpeechChecks, speaker_encoder
from playback.turn_routing import TurnModel

clock=time.perf_counter
LOCAL=Path(".local-demo/phase5b")


def timeline(root):
    plans,n=scenarios(root)
    chunks=[]
    labels=[]
    # Explicit synthetic gaps for endpoint stress. Never infer original timing.
    for i,(name,x,ok) in enumerate(plans[0]):
        start=sum(map(len,chunks))
        chunks.extend([x,np.zeros(19200,"<i2")])
        labels.append((name,start,start+len(x),ok))
    return np.concatenate(chunks),labels,n


def summary(xs):
    return [round(float(n),2) for n in np.percentile(xs,[50,95,99])] if xs else []


def run(model,tuned,checks,audio,labels,arm,*,oracle=None):
    strict=arm=="R"
    opts=dict(mode="F" if strict else "C",speaker="strict" if strict else "off",
              isolate=strict,noise="off",context="faq",scenario=0,language=True,
              adaptive=True,smart=True,capture={},pair=str(uuid4()),replay=True,retain=True)
    trusted=[[(a-3200)/16000 if a else 0,(b+3200)/16000] for _,a,b,ok in labels if ok]
    s=create(model,checks,opts,arm,trusted,tuned=tuned)
    trace=s.audit5
    # Compare waveforms and texts in memory only. Never write fingerprints.
    wave=hashlib.sha256()
    stream=s.stream
    if oracle is not None:
        # Offline only. Two source-disjoint human-reviewed whole recordings, never query audio.
        ev=s.ev
        anchors=tuple(ev.enc.embed(x.astype("f")/32768) for x in oracle)
        if not ev.enc.consistent(*anchors):
            raise ValueError("Whole-file pair disagreement")
        ev.anchors,ev.anchor_ids=anchors,(-2,-1)
        ev.sample=sample(model,oracle[0])
        ev.sample_id=-2
    if stream.caller_audio:
        route=stream.caller_audio.feed
        def watch(*args,**kw):
            y=route(*args,**kw)
            wave.update(y)
            return y
        stream.caller_audio.feed=watch
    else:
        wave.update(audio.tobytes())
    begin=clock()
    cpu=time.process_time()
    work=0
    backlog,packet,partial,endpoint,auth,delay=[],[],[],[],[],[]
    text=""
    outcomes=[]
    traces=Counter()
    last=0
    for i in range(0,len(audio)+2560,2560):
        x=audio[i:i+2560]
        due=begin+min(len(audio),i+2560)/16000
        time.sleep(max(0,due-clock()))
        t=clock()
        backlog.append(1000*(t-due))
        out=s.feed(x.tobytes(),final=not len(x))
        now=clock()
        work+=now-t
        packet.append(1000*(now-t))
        for d in out["decodes"]:
            traces[d["kind"]]+=1
            sources={span["source"] for span in d["ranges"]}
            traces["input "+("+".join(sorted(sources)) or "padding")]+=1
            if d["fallback"]:
                traces["restored"]+=1
        if out["draft"] and out["draft"]!=text:
            partial.append(1000*(now-due))
        text=out["draft"]
        for c in sorted(out["cards"],key=lambda c:c["end"]):
            end=round(c["end"]*16000)
            kinds=[k for k,a,b,_ in labels if a<end and b>last]
            outcomes.append(("+".join(kinds),c))
            last=end
            if c.get("last") is not None:
                endpoint.append((now-begin-c["last"])*1000)
                if c["text"]:
                    delay.append(endpoint[-1])
        auth.extend(u["speaker"].get("decision_ms",0) for u in out.get("updates",[]))
    wall=clock()-begin
    stats=out["stats"]
    duration=len(audio)/16000
    def longest():
        longest=run=0
        for ms in backlog:
            run=run+1 if ms>160 else 0
            longest=max(longest,run)
        return longest*.16
    rows=[(k,bool(c["text"]),not c["held"] and bool(c["text"]),c["speaker"].get("status","baseline"))
          for k,c in outcomes]
    assert trace.sent==len(audio)
    result=dict(arm=arm,active=work/duration,sustained=wall/duration,cpu=(time.process_time()-cpu)*100/wall,
                ram=stats["ram"],peak=max(backlog),sustained_queue=longest(),drain=1000*(wall-duration),
                packet=summary(packet),partial=summary(partial),endpoint=summary(endpoint),text=summary(delay),
                worker=summary(auth),outputs=rows,trace=dict(traces),counts=dict(trace.count),
                reference=stats["reference"],profile=stats["timings"])
    if arm=="E":
        result["risk"]=dict(Counter(b["reason"] for b in s.pipe.blocks))
    return result,(wave.digest(),[c["text"] for _,c in outcomes])


def sample(model,x):
    start=next(r["start"] for r in model.speech_regions(x)
               if not r.get("tentative") and r["end"]-r["start"]>=48000)
    return x[start:start+48000].astype("f")/32768


def extra(root):
    """Control for scheduling differences and delayed enrollment on the same panel."""
    from voxlock import VoxLock
    from playback.ablation import DIR
    start=clock()
    configure()
    pins()
    from voicebot_worker import warm_final_models
    plans,_=scenarios(root)
    model=TurnModel()
    warm_final_models()
    tuned=light_encoder(model)
    checks=SpeechChecks(lab.ROOT/"models/speech-selection")
    refs=[r[1] for r in plans[0][:2]]
    chunks=[]
    labels=[]
    for name,x,_ in plans[0][2:]:
        a=sum(map(len,chunks))
        labels.append((name,a,a+len(x),False))
        chunks.extend([x,np.zeros(19200,"<i2")])
    audio=np.concatenate(chunks)
    outputs=[]
    times=[]
    for threads in (2,1):
        vl=VoxLock(model_dir=DIR/"voxlock",threads=threads,precision="int8")
        pipe=vl.stream(sample(model,refs[0]))
        t=clock()
        frames=[pipe.push(audio[i:i+2560].astype("f")/32768) for i in range(0,len(audio),2560)]
        y=np.concatenate([*frames,pipe.flush()])
        times.append(clock()-t)
        if len(y)!=len(audio) or not np.isfinite(y).all():
            raise ValueError("Bad extraction clock")
        outputs.append(y)
        del vl,pipe
    data=dict(seconds=len(audio)/16000,vox_seconds=times,max_abs=float(np.max(abs(outputs[0]-outputs[1]))),
              runs=[],short={})
    for arm in "ABDE":
        result,_=run(model,tuned,checks,audio,labels,arm,oracle=refs)
        data["runs"].append(result)
        print("oracle",arm,result["active"],result["counts"],flush=True)
        gc.collect()
    for arm in "SRABCDE":
        rows=[]
        for seq in plans:
            if seq[0][0]=="short":
                x=seq[0][1]
                r,_=run(model,tuned,checks,x,[("short",0,len(x),False)],arm)
                rows.extend(r["outputs"])
        data["short"][arm]=[len(rows),sum(r[1] for r in rows),sum(r[2] for r in rows)]
        gc.collect()
    data["elapsed"]=clock()-start
    LOCAL.mkdir(exist_ok=True,parents=True)
    (LOCAL/"extra.json").write_text(json.dumps(data,allow_nan=False),"utf8")
    print("elapsed",data["elapsed"])


def main(root):
    start=clock()
    configure()
    pins()
    from voicebot_worker import warm_final_models
    x,labels,n=timeline(root)
    model=TurnModel()
    warm_final_models()
    tuned=light_encoder(model)
    checks=SpeechChecks(lab.ROOT/"models/speech-selection")
    data=dict(seconds=len(x)/16000,loaded=n,runs=[])
    LOCAL.mkdir(exist_ok=True,parents=True)
    print("ready",data["seconds"],clock()-start,flush=True)
    for sequence in ("SRABCDE","EDCBARS"):
        compare={}
        for arm in sequence:
            if clock()-start>815:
                return
            gc.collect()
            result,compare[arm]=run(model,tuned,checks,x,labels,arm)
            if arm=="R":
                checks.models=None
                speaker_encoder.cache_clear()
                lab.isolation_model.cache_clear()
            data["runs"].append(result)
            if "A" in compare:
                for key in compare:
                    row=next(r for r in reversed(data["runs"]) if r["arm"]==key)
                    row["same_wave"],row["same_text"]=[a==b for a,b in zip(compare["A"],compare[key])]
            data["elapsed"]=clock()-start
            path=LOCAL/"paired.tmp"
            path.write_text(json.dumps(data,allow_nan=False),"utf8")
            path.replace(LOCAL/"paired.json")
            print(arm,round(result["active"],3),result["counts"],round(data["elapsed"],1),flush=True)
    checks.work.shutdown()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--extra",action="store_true")
    args=p.parse_args()
    watchdog=threading.Timer(240 if args.extra else 895,lambda:os._exit(124))
    watchdog.daemon=True
    watchdog.start()
    (extra if args.extra else main)(args.root)
    watchdog.cancel()
