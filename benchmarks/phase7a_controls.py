"""Offline, diagnostic sensitivity to reference quality and verification components."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from benchmarks.phase3a import mixture, run_stream, quality
from benchmarks.phase5a import scenarios
from benchmarks.phase7a import OUT, panel
from playback.ablation import Profile, negative_limit
from playback.caller_isolation import isolation_model
from playback.integrated import Bank
from playback.turn_routing import TurnModel


class Detector:
    speech_regions=TurnModel.speech_regions

    def __init__(self):
        from faster_whisper.vad import get_vad_model
        self.turn_vad=get_vad_model()


def main(root):
    start=time.perf_counter()
    model=Detector()
    groups,_=scenarios(root)
    a,b,second,patient,other=[row[1] for row in groups[0][:5]]
    bank=Bank(model,Profile())
    bank.observe_interval(a,0,True)
    bank.observe_interval(b,len(a),True)
    if not bank.anchors or bank.sample is None:
        raise ValueError("Missing independent reference")
    print("designated enrollment eligible",sum(e["eligible"] for e in bank.audit),"of",len(bank.audit))
    tests,_=panel(root)
    _,timeline,spans,_=tests[0]
    prior=json.loads(OUT.read_text("utf8"))
    paired=next(r for r in prior["runs"] if r["name"]=="paired" and r["arm"]=="H1")
    cursor=0
    for row in paired["rows"]:
        for _,end,_,_ in row["intervals"]:
            entry=bank.inspect(end,cursor,timeline[cursor:end],time.perf_counter())
            cursor=end
            if row["name"] in ("clean","background","crop","mixture"):
                print(row["name"],entry["coverage"],[(p["voiced_ms"],p.get("overlap_pct"),
                      p.get("clean"),p.get("match"),p.get("skip")) for p in entry["probes"]])
    pairs=json.loads(Path(".local-demo/phase2b/extended.json").read_text("utf8"))["pairs"]
    limits={name:negative_limit(pairs,name) for name in ("ecapa","wespeaker")}
    def verify(name,x):
        # Whole-probe presence diagnostics. Neither mode grants delivery.
        r=bank.enc.inspect_guard(x.tobytes())
        scores,match=bank.enc.compare(bank.anchors,r[0],len(x))
        v=bank.enc.embed(x.astype("f")/32768)
        _,plain=bank.enc.compare(bank.anchors,v,len(x))
        single={k:bool(min(scores[k])>limit) if limit is not None else None for k,limit in limits.items()}
        print(name,"dual",match,"no slot selection",plain,"overlap",round(100*r[1],1),single,
              "min cosines",*(round(min(scores[k]),3) for k in limits))
    for name,x in (("solo1",second),("solo2",patient),("other",other)):
        verify(name,x)
    bg=other.astype("f")/32768
    clean=patient.astype("f")/32768
    mixed,target=mixture(clean,bg,0)
    verify("mixture",np.rint(32768*mixed).astype("<i2"))
    # Use the *end* of the other source for contamination, disjoint from test noise.
    noise=bg[:len(clean)]
    ref=bank.sample
    bad,_=mixture(ref,bg[-len(ref):],0)
    vl=isolation_model()
    for label,anchor in [("clean",ref),("quiet",ref*.1),("contaminated",bad)]:
        for case,x,y in [("solo",clean,clean),("other",noise,None),("mixture",mixed,target)]:
            out,_=run_stream(vl.stream(anchor),x)
            metrics=quality(x,out,y,np.ones(len(x),bool))
            print(label,case,{k:round(v,2) for k,v in metrics.items() if v is not None})
    print("seconds",round(time.perf_counter()-start,2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root)
