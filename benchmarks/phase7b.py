"""Paired 7B development panels. No transcript, audio or embedding serialization."""
import argparse
import gc
import json
import os
from pathlib import Path
import time

import numpy as np

from benchmarks.phase7a import panel, run, configure, TurnModel, mixture, pcm16, RATE
from playback.preservation import ARMS, Protected

OUT=Path(".local-demo/phase7b/results.json")


def extend(tests):
    name,x,spans,refs=tests[0]
    def source(label):
        _,a,b,*_=next(r for r in spans if r[0]==label)
        return x[a:b].astype("f")/32768
    caller=source("clean")
    loud,y=mixture(caller,source("background"),-6)
    for label,audio,desired in (("quiet",caller*.1,caller*.1),("loud",loud,y)):
        a=len(x)
        b=a+len(audio)
        x=np.concatenate([x,pcm16(audio),np.zeros(64000,"<i2")])
        spans.append((label,a,b,b,len(x),desired,None))
    tests[0]=name,x,spans,refs
    return tests


def trial(model,arm,test,guided=True):
    session=[]
    def create(m,cfg):
        refs=cfg["integrated"][1]
        cfg["integrated"]=["H3",[] if arm=="I3" else refs]
        cfg["protected"]=[arm,"manual","","",guided]
        session.append(Protected(m,cfg))
        return session[0]
    def observe(s,row,cards):
        row.update(checks=[c.get("residual",{}) for c in cards])
    r=run(model,arm,test,create=create,observe=observe)
    s=session.pop()
    r.update(trims=len(s.trims),opening=s.auto.reason if s.auto else "manual",
             anchor_ids=list(s.ev.anchor_ids),guided=guided)
    s.discard_audio()
    return r


def main(root,resume=False):
    started=time.perf_counter()
    configure()
    os.environ.update(SRAVAANI_EN_FINAL="off",SRAVAANI_VERIFY_ENGLISH="0",
                      SRAVAANI_REQUIRE_CALLER_MATCH="off",SRAVAANI_CALLER_FUSION="off")
    tests,n=panel(root)
    tests=extend(tests)
    print("loaded",n,[round(len(x)/RATE,3) for _,x,_,_ in tests],flush=True)
    from playback.bengali_final import prepare
    model=TurnModel()
    prepare()
    data=json.loads(OUT.read_text("utf8")) if resume else dict(n=n,runs=[])
    if data["n"]!=n:
        raise ValueError("Input count changed")
    prior=data.get("elapsed",0)
    done={(r["name"],r["arm"]) for r in data["runs"]}
    OUT.parent.mkdir(parents=True,exist_ok=True)
    for i,test in enumerate(tests):
        for arm in (ARMS if i%2==0 else ARMS[::-1]):
            if (test[0],arm) in done:
                continue
            if time.perf_counter()-started>1000:
                return
            row=trial(model,arm,test)
            data["runs"].append(row)
            data["elapsed"]=round(prior+time.perf_counter()-started,2)
            tmp=OUT.with_suffix(".tmp")
            tmp.write_text(json.dumps(data,allow_nan=False),"utf8")
            tmp.replace(OUT)
            print(test[0],arm,row["anchors"],row["activation"],row["opening"],row["trims"],data["elapsed"],flush=True)
            gc.collect()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--resume",action="store_true",help="Complete missing pairs on the same unchanged panel")
    args=parser.parse_args()
    main(args.root,args.resume)
