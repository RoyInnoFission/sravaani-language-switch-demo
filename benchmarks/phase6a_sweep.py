"""Development-only sensitivity checks. The six dashboard presets remain fixed."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

from benchmarks.phase6a import OUT, configure, panel, run, TurnModel
from playback.endpoint_lab import policy


def variation(threshold,confirmation):
    def choose(arm,kind,score,words,wpm,gap,weak=False):
        wait,cue,state=policy(arm,kind,score,words,wpm,gap,weak)
        if arm=="C" and score is not None and not weak:
            return ((500,"smart","complete") if score>=threshold else
                    (2000,"smart bound","incomplete"))
        if cue=="expected confirmation":
            return confirmation,cue,state
        return wait,cue,state
    return choose


def sweep(root):
    start=perf_counter()
    configure()
    os.environ.update(SRAVAANI_VERIFY_ENGLISH="0",SRAVAANI_EN_FINAL="off",
                      SRAVAANI_REQUIRE_CALLER_MATCH="off",SRAVAANI_CALLER_FUSION="off")
    from playback.bengali_final import prepare
    model=TurnModel()
    prepare()
    tests,_=panel(root)
    rows=[]
    for arm,values,index in [("E",[200,320,400,500],1),("C",[.4,.5,.8,.95],2),
                              ("C",[.95,.8,.5,.4],3)]:
        for value in values:
            if perf_counter()-start>190:
                return
            with patch("playback.endpoint_lab.policy",variation(value,value)):
                row=run(model,arm,tests[index])
            rows.append(dict(arm=arm,value=value,**{k:row[k] for k in
                        ("name","correct","available","premature","protected","missed")}))
            results=dict(rows=rows,elapsed=round(perf_counter()-start,1))
            OUT.parent.mkdir(exist_ok=True,parents=True)
            OUT.with_name("sweep.json").write_text(json.dumps(results),"utf8")
            print(*rows[-1].values(),results["elapsed"],flush=True)


if __name__=="__main__":
    sweep(Path(sys.argv[1]))
