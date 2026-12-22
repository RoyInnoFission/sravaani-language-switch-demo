"""Paired development-only endpoints. Designations describe timing, never clinical content."""
import argparse
import json
import os
from pathlib import Path
import threading
from time import perf_counter

import numpy as np

from benchmarks.phase6a import configure, panel, assemble, run, TurnModel

OUT=Path(".local-demo/phase6b/results.json")
ARMS="ACDEG"


def scenarios(tests):
    yield from tests
    # Same original source for each paired gap. All samples retained exactly once.
    x=tests[0][2]
    a,b,_=tests[0][3][2]
    source=x[a:b]
    for name,kind,gap in [
        ("name-short","doctor",850),("date-short","datetime",850),
        ("date-long","datetime",1150),("name-long","doctor",1150),
        ("number","phone",1400),("explanation","description",1750),
        ("hesitation","general",1150)]:
        split=len(source)//2
        joined=np.concatenate([source[:split],np.zeros(16*gap,dtype="<i2"),source[split:]])
        audio,spans=assemble([joined],[])
        yield name,kind,audio,spans,[(split,split+16*gap)]
    _,_,audio,spans,_=tests[2]
    yield "question-context","question",audio,spans,[]


def main(root):
    start=perf_counter()
    configure()
    os.environ.update(SRAVAANI_VERIFY_ENGLISH="0",SRAVAANI_EN_FINAL="off",
                      SRAVAANI_REQUIRE_CALLER_MATCH="off",SRAVAANI_CALLER_FUSION="off")
    from playback.bengali_final import prepare
    model=TurnModel()
    prepare()
    tests,n=panel(root)
    suite=list(scenarios(tests))
    data=dict(unique=n,seconds=sum(len(t[2])/16000 for t in suite),arms={k:[] for k in ARMS})
    OUT.parent.mkdir(exist_ok=True,parents=True)
    print("ready",n,data["seconds"],flush=True)
    for i,test in enumerate(suite):
        order=ARMS[i%5:]+ARMS[:i%5]
        for k in order if i%2==0 else order[::-1]:
            if perf_counter()-start>860:
                return
            row=run(model,k,test)
            data["arms"][k].append(row)
            data["elapsed"]=round(perf_counter()-start,2)
            tmp=OUT.with_suffix(".tmp")
            tmp.write_text(json.dumps(data,allow_nan=False),"utf8")
            tmp.replace(OUT)
            print(test[0],k,row["intact"],row["premature"],data["elapsed"],flush=True)


def automatic(row):
    return [e for e in row["events"] if e["type"]=="end" and not e["forced"]]


def intact_text(row):
    """Also require text inside the reply's own expected window."""
    cuts=automatic(row)
    count=0
    separated=True
    for a,b,c in row["spans"]:
        window=[e for e in cuts if b<=e["at"]<c]
        if (separated and any(not e["empty"] for e in window)
                and not any(a<=e["at"]<b for e in cuts)):
            count+=1
        separated=bool(window)
    return count


def report():
    data=json.loads(OUT.read_text("utf8"))
    size=min(map(len,data["arms"].values()))
    print("paired",size,"elapsed",data["elapsed"])
    print("arm expected intact matched missed merged premature fragmented text protected empty intact_text brief",
          "lag silence compute queue return packet finalize (times p50/p95 ms)")
    for start,end in [(0,min(6,size)),(6,size),(0,size)]:
        if start>=end:
            continue
        print("scenarios",start,end)
        for arm,rows in data["arms"].items():
            part=rows[start:end]
            cuts=[e for r in part for e in automatic(r)]
            def pct(values):
                return "/".join(str(round(float(x))) for x in np.percentile(values,[50,95])) if values else "-"
            print(arm,*(sum(r[k] for r in part) for k in ("expected","intact","correct","missed","merged",
                      "premature","fragmented","available","protected")),sum(e["empty"] for e in cuts),sum(map(intact_text,part)),
                  next((r["available"] for r in part if r["name"]=="brief"),"-"),
                  pct([x for r in part for x in r["error"]]),
                  *(pct([e[k] for e in cuts if e.get(k) is not None and (k!="return_ms" or not e["empty"])])
                    for k in ("silence","compute_ms","queue_ms","return_ms","packet_ms","finalize_ms")))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path,nargs="?")
    args=parser.parse_args()
    if args.root:
        timer=threading.Timer(895,lambda:os._exit(124))
        timer.daemon=True
        timer.start()
        main(args.root)
        timer.cancel()
    report()
