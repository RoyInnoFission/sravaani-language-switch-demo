"""Context and role controls. Scripted evidence and real replay are separate."""
import argparse
import os
from pathlib import Path
import time

from benchmarks.phase6b_cues import waits
from benchmarks.phase7b import Protected, configure, panel, run, trial, TurnModel
from playback.preservation import context

QUESTIONS={
    "confirmation":"আপনি কি নিশ্চিত?",
    "datetime":"কোন তারিখে আসবেন?",
    "phone":"আপনার ফোন নম্বর বলবেন?",
    "doctor":"কোন ডাক্তার দেখাতে চান?",
    "description":"সমস্যা বিস্তারিত বলবেন?",
    "general":"আর কী জানতে চান?",
}
MODES=("explicit","inferred","incorrect","unknown")


def options(mode,kind):
    if mode=="explicit":
        return "manual",kind,"",""
    if mode=="inferred":
        return "auto","general",QUESTIONS[kind],""
    if mode=="incorrect":
        return "auto","general","","phone" if kind=="confirmation" else "confirmation"
    return "unknown","general","",""


def cases():
    for word in ("হ্যাঁ","না","ঠিক আছে","হবে","ধন্যবাদ","পারব"):
        yield "ack","confirmation",word,.10,0,800
    # Constraints on hypothetical G pause targets, not patient labels.
    yield "hesitation","general","আমি কালকে",.96,1800,3000
    yield "doctor","doctor","ডাক্তার ক",.96,850,1300
    yield "date","datetime","আগামীকাল",.96,850,1300
    yield "digits","phone","এক দুই তিন চার",.96,1500,3000
    yield "repair","phone","এক দুই তিন না চার",.96,1500,3000
    yield "symptoms","description","জ্বর হচ্ছে",.96,1600,3400
    yield "colloquial","confirmation","নাহ",.10,0,800
    yield "mixed","confirmation","জি thanks",.10,0,800
    yield "mixed-close","general","কাল appointment চাই",.96,0,1200


def exchanges(mode):
    # One incomplete answer, a correction cue, then a completed replacement.
    for kind,first,last in (("doctor","ডাক্তার ক","ডাক্তার খ"),
                            ("datetime","আজ","কাল বিকেল"),
                            ("datetime","সকাল দশটায়","সকাল এগারোটায়"),
                            ("phone","এক দুই তিন","০১২৩৪৫৬৭৮৯"),
                            ("description","জ্বর হচ্ছে","কাশিও আছে")):
        actual,_=context(*options(mode,kind))
        for cue in (("আর",) if kind=="description" else ("না","মানে","আসলে","সংশোধন")):
            middle=first+" "+cue
            a=waits(actual,first,.95)["G"]
            b=waits(actual,middle,.95,[850])["G"]
            c=waits(actual,middle+" "+last,.95,[850,1450])["G"]
            yield kind,(a>850 and b>1450 and c<=3000)


def scripted():
    for mode in MODES:
        records=[]
        for name,kind,text,score,gap,limit in cases():
            actual,_=context(*options(mode,kind))
            target=waits(actual,text,score)["G"]
            records.append((name,target,gap<target<=limit))
        print(mode,sum(r[2] for r in records),"/",len(records),records)
        paired=list(exchanges(mode))
        print(mode,"exchanges",sum(ok for _,ok in paired),"/",len(paired),
              [kind for kind,ok in paired if not ok])


def audio(root):
    t=time.perf_counter()
    configure()
    os.environ.update(SRAVAANI_EN_FINAL="off",SRAVAANI_VERIFY_ENGLISH="0",
                      SRAVAANI_REQUIRE_CALLER_MATCH="off",SRAVAANI_CALLER_FUSION="off")
    tests,_=panel(root)
    from playback.bengali_final import prepare
    model=TurnModel()
    prepare()
    for mode in MODES:
        def create(m,cfg):
            source,manual,q,slot=options(mode,"confirmation")
            cfg.update(endpoint=["G",manual],integrated=["H3",[]],
                       protected=["I4",source,q,slot,False])
            return Protected(m,cfg)
        row=run(model,"I4",tests[-1],create=create)
        print(mode,[(c["text"],c["empty"],c["lag"],[p[2] for p in c["intervals"]])
                    for c in row["rows"]],flush=True)
    name,x,spans,refs=tests[0]
    opening=(name,x[:spans[1][4]],spans[:2],refs)
    for guided in (False,True):
        row=trial(model,"I3",opening,guided)
        print("guided",guided,row["opening"],row["anchors"],row["activation"],flush=True)
    print("elapsed",round(time.perf_counter()-t,2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path,nargs="?")
    args=parser.parse_args()
    scripted()
    if args.root:
        audio(args.root)
