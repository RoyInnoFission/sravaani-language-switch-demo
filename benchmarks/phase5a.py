"""Bounded paired development replay with a separate clock per source. Aggregate output only."""
import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import threading
import time
from uuid import uuid4

import numpy as np

from benchmarks.phase01 import read_clip, peak_mb
from benchmarks.phase2b import trial_keys
from benchmarks.phase2b_review import development, reviews
from benchmarks.phase3a import mixture, pcm16
from benchmarks.phase4a import configure, pins
from playback import live_lab as lab
from playback.ablation import AblationSession, PRESETS, Profile, instrument
from playback.speech_check import CallerIdentity, SpeechChecks
from playback.turn_routing import TurnModel

LOCAL=Path(".local-demo/phase5a")
clock=time.perf_counter


def scenarios(root):
    groups=development(root)
    patients,controls=trial_keys(groups,reviews(groups))
    # Require an explicitly reviewed disjoint control for both reference groups.
    plans=[]
    for call in (6,4):
        a,b,*tests=patients[call]
        qs=[q for x,y,q in controls if {x,y}=={a,b}]
        if not qs or not tests:
            raise ValueError("Reviewed panel changed")
        plans.append((a,b,tests,qs[-1]))
    short=[k for keys in patients.values() for k in keys
           if next(g[k] for g in groups.values() if k in g).stat().st_size<16044]
    keys=set(short)
    for a,b,tests,q in plans:
        keys.update([a,b,*tests,q])
    raw={k:read_clip(p) for g in groups.values() for k,p in g.items() if k in keys}
    if len(raw)>16 or not short:
        raise ValueError("Development selection changed")
    sessions=[]
    for a,b,tests,q in plans:
        seq=[("opening",raw[a],True),("second",raw[b],True)]
        seq.extend(("patient",raw[k],False) for k in tests)
        seq.append(("other",raw[q],False))
        k=tests[-1]
        if len(raw[q])>=len(raw[k]):
            mix,_=mixture(raw[k].astype("f")/32768,raw[q].astype("f")/32768,0)
            seq.append(("mix",pcm16(mix),False))
        sessions.append(seq)
    for k in short:
        sessions.append([("short",raw[k],False)])
    sessions.append([("other_first",raw[plans[0][-1]],False),("patient_after",raw[plans[0][0]],True)])
    sessions.append([("mixed_first",sessions[0][-1][1],False)])
    return sessions,len(raw)


def replay(session,x):
    begin=clock()
    work=0.
    delays=[]
    maximum=0.
    for i in range(0,len(x)+2560,2560):
        data=x[i:i+2560].tobytes()
        due=begin+min(len(x),i+2560)/16000
        time.sleep(max(0,due-clock()))
        t=clock()
        output=session.feed(data,final=not data)
        elapsed=clock()-t
        work+=elapsed
        maximum=max(maximum,t-due)
        for c in output["cards"]:
            if c.get("last") is not None:
                delays.append(round((clock()-begin-c["last"])*1000,2))
    cards=list(session.cards.values())
    stats=output["stats"]
    words=[c for c in cards if c["text"]]
    return dict(seconds=len(x)/16000,work=work,finish_ms=1000*(clock()-due),delays=delays,
                backlog_ms=1000*maximum,ram=stats["ram"],turns=len(cards),texts=len(words),
                final=sum(not c["held"] for c in words),active=stats["isolation"]=="active",
                reference=stats["reference"],calls=stats["calls"],
                reasons=[c["speaker"].get("status","empty") for c in cards],
                coverage=[c["speaker"]["coverage"] for c in cards if "coverage" in c["speaker"]],
                windows=sum(len(c["speaker"].get("probes",[])) for c in cards),
                conflicts=sum(c["speaker"].get("status")=="speaker_conflict" for c in cards))


def run(model,plans,arm):
    gc.collect()
    begin=clock()
    cpu=time.process_time()
    rows=[]
    totals=Counter()
    checks=None
    if arm=="R":
        checks=SpeechChecks(lab.ROOT/"models/speech-selection")
        checks.load_models()
    for seq in plans:
        offset=0
        ev=None
        identity=None
        profile=Profile()
        end=sum(len(x) for _,x,_ in seq)/16000
        trusted=[]
        for _,x,ok in seq:
            if ok:
                trusted.append([offset/16000,(offset+len(x))/16000])
            offset+=len(x)
        offset=0
        if checks:
            identity=CallerIdentity(isolate_caller=True)
        for name,x,ok in seq:
            opts=dict(mode="F" if checks else "C",speaker="strict" if checks else "off",
                      isolate=bool(checks),noise="off",context="faq",scenario=0,language=True,
                      adaptive=True,smart=True,capture={},pair=str(uuid4()),replay=False,retain=False)
            if checks:
                s=lab.Session(instrument(model,profile),checks,opts)
                s.guard=lab.DiagnosticGuard(checks,identity,require_match=True)
                s.stream=lab.LabTurns(instrument(model,profile),opts,s.guard)
            else:
                enc,iso=PRESETS[arm]
                s=AblationSession(model,opts,dict(encoder=enc,isolation=iso,trusted=trusted),
                                  prior=ev,offset=offset)
                ev=s.ev
                profile=s.profile
            row=replay(s,x)
            row["kind"]=name
            rows.append(row)
            offset+=len(x)
            del s
            if "analysis_error" in row["reasons"]:
                raise RuntimeError("Probe failure")
        for k,(n,w,c) in profile.snapshot().items():
            totals[k+" calls"]+=n
            totals[k+" ms"]+=w
            totals[k+" cpu"]+=c
        del ev
    if checks:
        checks.work.shutdown()
        lab.isolation_model.cache_clear()
        from playback.speech_check import speaker_encoder
        speaker_encoder.cache_clear()
    return dict(rows=rows,profile=dict(totals),cpu=time.process_time()-cpu,wall=clock()-begin)


def main(root):
    start=clock()
    timer=threading.Timer(865,lambda:os._exit(124))
    timer.daemon=True
    timer.start()
    configure()
    pins()
    from voicebot_worker import warm_final_models
    plans,n=scenarios(root)
    model=TurnModel()
    warm_final_models()
    LOCAL.mkdir(exist_ok=True,parents=True)
    data=dict(unique=n,seconds=sum(len(x)/16000 for seq in plans for _,x,_ in seq),arms={})
    print("Ready",n,data["seconds"],round(clock()-start,2),flush=True)
    for arm in "RABCDEF":
        data["arms"][arm]=run(model,plans,arm)
        data.update(elapsed=round(clock()-start,2),peak=peak_mb())
        tmp=LOCAL/"replay.tmp"
        tmp.write_text(json.dumps(data,allow_nan=False),"utf8")
        tmp.replace(LOCAL/"replay.json")
        print(arm,data["elapsed"],flush=True)
    timer.cancel()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    main(p.parse_args().root)
