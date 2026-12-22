"""Offline Phase 7A development experiment. Never persist audio, words or vectors."""
import argparse
import json
import os
from pathlib import Path
import threading
import time
from uuid import uuid4

import numpy as np

from benchmarks.phase5a import scenarios
from benchmarks.phase3a import power, db, sisdr, mixture, pcm16
from benchmarks.phase4a import configure
from playback.integrated import Integrated, ARMS, RATE, regions, pcm
from playback.turn_routing import TurnModel

OUT=Path(".local-demo/phase7a/result.json")
clock=time.perf_counter


def panel(root):
    groups,n=scenarios(root)
    first,second=groups[:2]
    a,b,_,target,other=[r[1] for r in first[:5]]
    third=second[0][1]
    # Only use a third speaker if both cross-comparisons were reviewed.
    from benchmarks.phase2b import trial_keys
    from benchmarks.phase2b_review import development,reviews
    g=development(root)
    p,controls=trial_keys(g,reviews(g))
    qs={q for i,j,q in controls if {i,j}==set(p[4][:2])}
    if not {p[6][0],p[7][0]}<=qs or not np.array_equal(other,second[4][1]):
        raise ValueError("Check three-source controls")
    clean=target.astype("f")/32768
    bg=other.astype("f")/32768
    spans=[]
    parts=[]
    refs=[]
    def add(label,x,patient=None,last=None,protect=None):
        left=sum(map(len,parts))
        right=left+len(x)
        if label.startswith("ref"):
            refs.append([left/RATE,right/RATE])
        parts.extend([x,np.zeros(64000,"<i2")])
        spans.append((label,left,right,left+(last or len(x)),right+64000,patient,protect))
    add("ref1",a)
    add("ref2",b)
    add("clean",target,clean)
    add("background",other)
    mixed,y=mixture(clean,bg,0)
    add("mixture",pcm16(mixed),y)
    speech=np.zeros_like(bg)
    speech[:len(clean)]=clean
    x,y=mixture(speech,bg,0)
    add("continuing",pcm16(x),y,len(clean))
    pause=23200
    start=len(clean)+pause
    speech[start:start+len(clean)]=clean
    x,y=mixture(speech,bg,0)
    add("resumed",pcm16(x),y,start+len(clean),(len(clean),start))
    # Controlled truncation is a duration probe only.
    x,y=mixture(clean[6400:17920],bg,0)
    add("crop",pcm16(x),y)
    z=third.astype("f")/32768
    x,y=mixture(clean[:len(z)],bg[:len(z)]+z*np.sqrt(power(bg[:len(z)])/power(z)),0)
    add("three",pcm16(x),y)
    tests=[("paired",np.concatenate(parts),spans,refs)]
    for label,opening in [("background-first",other),("mixed-first",pcm16(mixed))]:
        spans,parts,refs=[],[],[]
        add(label,opening)
        add("later",target)
        tests.append((label,np.concatenate(parts),spans,refs))
    spans,parts,refs=[],[],[]
    for i,seq in enumerate(seq for seq in groups if seq[0][0]=="short"):
        add("short"+str(i),seq[0][1])
    tests.append(("brief",np.concatenate(parts),spans,refs))
    return tests,n


def config(arm,refs,kind="general"):
    return dict(integrated=[arm,refs if arm!="H0" else []],endpoint=["G",kind],mode="C",speaker="off",noise="off",
                context="faq",scenario=0,language=True,adaptive=True,smart=True,isolate=False,
                capture={},pair=str(uuid4()),replay=True,retain=True)


def run(model,arm,test,*,create=Integrated,observe=None):
    name,x,spans,refs=test
    s=create(model,config(arm,refs,"confirmation" if name=="brief" else "general"))
    start=clock()
    cpu=time.process_time()
    ends=[]
    delay=[]
    backlog=[]
    events=[]
    ram=[]
    for i in range(0,len(x)+2560,2560):
        data=x[i:i+2560].tobytes()
        due=start+min(len(x),i+2560)/RATE
        time.sleep(max(0,due-clock()))
        backlog.append(round(1000*(clock()-due)))
        output=s.feed(data,final=not data)
        now=clock()
        json.dumps(output,allow_nan=False)
        ram.append(output["stats"]["ram"])
        for e in output["timeline"]["events"]:
            if e["type"]=="end" and not e["forced"]:
                ends.append(e)
        for c in output["cards"]:
            b=c["boundary"]
            if c["text"] and b and b["offset"] is not None:
                delay.append(round(1000*(now-start)-b["offset"]/16))
        events.extend(output["timeline"]["frames"])
    elapsed=clock()-start
    used=time.process_time()-cpu
    duration=len(x)/RATE
    ref=s.ev
    rows=[]
    cards=list(s.cards.values())
    raw=regions(s.local,x,0)
    routed=pcm(s.routed)
    extracted=pcm(s.extracted)
    activation=s.activation
    def hit(ranges,left,right):
        return any(l<right and r>left for l,r in ranges)
    for label,a,b,last,stop,patient,protect in spans:
        chosen=[c for c in cards if a<c["sample_end"]<=stop]
        cuts=[e for e in ends if a<=e["at"]<stop]
        early=[e for e in cuts if e["at"]<last]
        matches=[e for e in cuts if e["at"]>=last]
        active=activation is not None and a>=activation
        out=dict(name=label,active=active,raw=hit(raw,a,last),
                 ext=hit(regions(s.local,extracted[a:b],a),a,last) if active else None,
                 vad=any(w["start"]<last and w["end"]>a for f in events for w in f["windows"]),
                 text=sum(bool(c["text"]) for c in chosen),
                 present=sum(bool(c["speaker"]["presence"]) for c in chosen),
                 final=sum(not c["held"] for c in chosen),reasons=[c["speaker"]["status"] for c in chosen],
                 sources=[c["recognition"] for c in chosen],
                 cuts=len(cuts),early=len(early),empty=sum(e["empty"] for e in cuts),
                 lag=(matches[0]["at"]-last)/16 if matches else None,
                 continuing=any(e["offset"]>last+3200 for e in cuts),
                 split=bool(protect and any(a+protect[0]<=e["at"]<a+protect[1] for e in cuts)),
                 intervals=[[e["offset"],e["at"],e["wait"],e["reason"]] for e in cuts],
                 gain=round(float(db(power(routed[a:b])/power(x[a:b]))),2))
        if patient is not None:
            after=sisdr(patient,routed[a:b])
            before=sisdr(patient,x[a:b])
            out.update(sisdr=after if label!="clean" or active else None,
                       improvement=after-before if label!="clean" and after is not None and before is not None else None)
        if observe:
            observe(s,out,chosen)
        rows.append(out)
    def calls(trace):
        return [dict(kind=e["kind"],ranges=e["ranges"]) for e in trace]
    return dict(name=name,arm=arm,rows=rows,seconds=duration,cpu=used,wall=elapsed,work=s.work7,
                ram=max(ram),delay=delay,queue=backlog,activation=activation,pending=s.max_pending,
                compute=[e["compute_ms"] for e in ends],finish=[e["finalize_ms"] for e in ends],
                anchors=bool(ref and ref.anchors),audit=ref.audit if ref else [],
                gate=[r["reason"] for r in s.blocks],calls=s.profile.snapshot(),
                trace=calls(s.trace7.events),reread=calls(s.shadow))


def main(root):
    t=clock()
    configure()
    os.environ.update(SRAVAANI_EN_FINAL="off",SRAVAANI_VERIFY_ENGLISH="0",
                      SRAVAANI_REQUIRE_CALLER_MATCH="off",SRAVAANI_CALLER_FUSION="off")
    tests,n=panel(root)
    print("sources",n,[round(len(x)/RATE,2) for _,x,_,_ in tests],flush=True)
    from playback.bengali_final import prepare
    model=TurnModel()
    prepare()
    data=dict(n=n,runs=[])
    OUT.parent.mkdir(parents=True,exist_ok=True)
    for j,test in enumerate(tests):
        for arm in (ARMS if j%2==0 else ARMS[::-1]):
            if clock()-t>855:
                return
            r=run(model,arm,test)
            data["runs"].append(r)
            data["elapsed"]=round(clock()-t,2)
            tmp=OUT.with_suffix(".tmp")
            tmp.write_text(json.dumps(data,allow_nan=False),"utf8")
            tmp.replace(OUT)
            print(test[0],arm,r["anchors"],r["activation"],round(r["wall"],1),data["elapsed"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    timer=threading.Timer(895,lambda:os._exit(124))
    timer.daemon=True
    timer.start()
    main(args.root)
    timer.cancel()
