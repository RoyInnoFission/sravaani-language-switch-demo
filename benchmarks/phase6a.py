"""Endpoint-only development replay, 16 kHz integer clocks and no saved text."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import threading
from time import perf_counter as clock, sleep
from uuid import uuid4

import numpy as np

from benchmarks.phase01 import read_clip
from benchmarks.phase2b_review import development, reviews
from benchmarks.phase4a import configure
from playback.endpoint_lab import Session
from playback.turn_routing import TurnModel

OUT=Path(".local-demo/phase6a/results.json")


def assemble(parts,gaps):
    """Expected windows come from the construction plan before any model runs."""
    chunks=[]
    spans=[]
    cursor=0
    for i,x in enumerate(parts):
        end=cursor+len(x)
        stop=end+(gaps[i] if i<len(gaps) else 4500)*16
        spans.append((cursor,end,stop))
        chunks.extend((x,np.zeros(stop-end,dtype="<i2")))
        cursor=stop
    return np.concatenate(chunks),spans


def panel(root):
    groups=development(root)
    labels=reviews(groups)["clips"]
    eligible={i:[p for k,p in g.items() if labels.get(k,{}).get("label")=="patient"]
              for i,g in groups.items()}
    short=[p for ps in eligible.values() for p in ps if p.stat().st_size<16044]
    keys=set(eligible[6][:4]+eligible[4][:4]+short)
    if len(keys)>12 or len(short)!=3 or min(len(eligible[i]) for i in (6,4))<4:
        raise ValueError("Reviewed panel changed")
    raw={k:read_clip(k) for k in keys}
    tests=[]
    for name,kind,paths,gap in (("separate","general",eligible[6][:4],1200),
                                 ("brief","confirmation",short,800),
                                 ("entity-context","doctor",eligible[4][:4],1000)):
        x,spans=assemble([raw[p] for p in paths],[gap]*(len(paths)-1))
        tests.append((name,kind,x,spans,[]))
    for i,(kind,ms) in enumerate([("question",850),("description",1450),("general",1850)]):
        x=raw[eligible[6][i]]
        a=len(x)//2
        b=a+ms*16
        joined=np.concatenate((x[:a],np.zeros(ms*16,"<i2"),x[a:]))
        data,spans=assemble([joined],[])
        tests.append(("within-"+str(ms),kind,data,spans,[(a,b)]))
    return tests,len(raw)


def score(events,spans,protected):
    cuts=[e["at"] for e in events if e["type"]=="end" and not e["forced"]]
    matched=[next((t for t in cuts if b<=t<c),None) for _,b,c in spans]
    intact=sum(t is not None and (not i or matched[i-1] is not None)
               and not any(a<=cut<b for cut in cuts)
               for i,((a,b,_),t) in enumerate(zip(spans,matched)))
    return dict(expected=len(spans),intact=intact,correct=sum(t is not None for t in matched),
                missed=matched.count(None),merged=sum(t is None for t in matched[:-1]),
                premature=sum(any(a<=t<b for a,b,_ in spans) for t in cuts),
                fragmented=sum(any(a<=t<b for t in cuts) for a,b,_ in spans),
                protected=sum(not any(a<=t<b for t in cuts) for a,b in protected),
                error=[(t-b)/16 for t,(_,b,_) in zip(matched,spans) if t is not None])


def run(model,arm,test):
    name,kind,x,spans,protected=test
    cfg=dict(endpoint=[arm,kind],mode="C",speaker="off",isolate=False,noise="off",
             context="faq",scenario=0,language=True,adaptive=arm!="B",smart=arm!="B",
             capture={},pair=str(uuid4()),replay=True,retain=True)
    s=Session(model,cfg)
    events=[]
    cards=[]
    t=clock()
    for i in range(0,len(x)+2560,2560):
        data=x[i:i+2560].tobytes()
        due=t+min(i+2560,len(x))/16000
        sleep(max(0,due-clock()))
        start=clock()
        output=s.feed(data,final=not data)
        now=clock()
        for e in output["timeline"]["events"]:
            if e["type"]=="end":
                e["queue_ms"]=round((start-due)*1000,2)
                if e.get("offset") is not None:
                    e["return_ms"]=round((now-t-e["offset"]/16000)*1000,2)
            events.append(e)
        for c in output["cards"]:
            cards.append((round(c["end"]*16000),bool(c["text"])))
    # Count a reply as individually available only if its own expected gap received text.
    available=sum(any(b<=at<c and has for at,has in cards) for _,b,c in spans)
    return dict(name=name,spans=spans,events=events,available=available,texts=sum(v for _,v in cards),
                **score(events,spans,protected))


def main(root):
    start=clock()
    configure()
    os.environ.update(SRAVAANI_VERIFY_ENGLISH="0",SRAVAANI_EN_FINAL="off",
                      SRAVAANI_REQUIRE_CALLER_MATCH="off",SRAVAANI_CALLER_FUSION="off")
    from playback.bengali_final import prepare
    model=TurnModel()
    prepare()
    tests,n=panel(root)
    results=dict(unique=n,seconds=sum(len(t[2])/16000 for t in tests),arms={a:[] for a in "ABCDEF"})
    OUT.parent.mkdir(exist_ok=True,parents=True)
    print("ready",n,results["seconds"],flush=True)
    for i,test in enumerate(tests):
        for arm in ("ABCDEF" if i%2==0 else "FEDCBA"):
            if clock()-start>840:
                return
            row=run(model,arm,test)
            results["arms"][arm].append(row)
            results["elapsed"]=round(clock()-start,1)
            tmp=OUT.with_suffix(".tmp")
            tmp.write_text(json.dumps(results,allow_nan=False),"utf8")
            tmp.replace(OUT)
            print(test[0],arm,row["correct"],row["premature"],results["elapsed"],flush=True)


def report():
    data=json.loads(OUT.read_text("utf8"))
    print(data["unique"],data["seconds"],data["elapsed"])
    for arm,rows in data["arms"].items():
        end=[e for r in rows for e in r["events"] if e["type"]=="end" and not e["forced"]]
        smart=[e for r in rows for e in r["events"] if e["type"]=="smart"]
        def pct(values):
            return "/".join(str(round(x,2)) for x in np.percentile(values,[50,95])) if values else "-"
        print(arm,*(sum(r[k] for r in rows) for k in
              ("expected","correct","missed","merged","premature","fragmented","protected","available")),
              next((r["available"] for r in rows if r["name"]=="brief"),"-"),
              pct([x for r in rows for x in r["error"]]),
              *(pct([e[k] for e in end if e.get(k) is not None]) for k in
                ("silence","packet_ms","queue_ms","compute_ms","finalize_ms","return_ms")),
              len(smart),pct([e["score"] for e in smart if e["score"] is not None]),
              dict(Counter(e["reason"] for e in end)))
        print("Intact",sum(r["intact"] for r in rows) if all("intact" in r for r in rows) else "-",
              "nonempty text return p50/p95 ms",pct([e["return_ms"] for e in end
              if e["disposition"]=="unguarded" and "return_ms" in e]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path,nargs="?")
    args=p.parse_args()
    if args.root:
        timer=threading.Timer(895,lambda:os._exit(124))
        timer.daemon=True
        timer.start()
        main(args.root)
        timer.cancel()
    report()
