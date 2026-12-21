"""Supplemental offline attribution. Profile wrappers only in this benchmark process."""
import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

from benchmarks.phase5a import LOCAL, configure, pins, scenarios, run, TurnModel
from playback import bengali_final, caller_isolation, final_reading, speech_check
from playback.ablation import Encoders, Measured, Profile


def oracle(plans):
    """Score separate reviewed sources before online coverage/quality gates. No ASR actions."""
    result={}
    for kind in ("dual","ecapa","wespeaker"):
        enc=Encoders(kind,Profile())
        rows=[]
        for seq in plans[:2]:
            def vector(x):
                return enc.embed(x.astype("f")/32768)
            pair=[vector(x) for _,x,_ in seq[:2]]
            for label,x,_ in seq[2:]:
                scores,match=enc.compare(pair,vector(x),len(x))
                rows.append(dict(kind=label,consistent=bool(enc.consistent(*pair)),match=match))
        result[kind]=rows
    return result


def main(root):
    start=time.perf_counter()
    configure()
    pins()
    plans,_=scenarios(root)
    model=TurnModel()
    from voicebot_worker import warm_final_models
    warm_final_models()
    result={"oracle":oracle(plans)}
    profile=Profile()
    precision=bengali_final.prepare()[0]
    def wrap(obj,name,label):
        setattr(obj,name,Measured(getattr(obj,name),profile,label))
    for attr in ("encoder","ctc"):
        wrap(precision,attr,"precision "+attr)
    wrap(final_reading,"verify_english","English check")
    wrap(final_reading,"english_reading","English reread")
    wrap(caller_isolation,"prepare_reference","legacy enrollment")
    wrap(speech_check,"raw_speaker_embedding","legacy ECAPA")
    original=speech_check.Models.__init__
    feed=caller_isolation.CallerIsolation.feed

    def attach(self,*args,**kw):
        original(self,*args,**kw)
        wrap(self,"secondary","legacy WeSpeaker")
        wrap(self,"segmentation","legacy pyannote")

    def isolate(self,*args,**kw):
        return profile.run("legacy isolation including bypass",feed,self,*args,**kw)

    with patch.object(speech_check.Models,"__init__",attach), patch.object(
            caller_isolation.CallerIsolation,"feed",isolate):
        run(model,plans,"R")
    result["strict"]=profile.snapshot()
    profile=Profile()
    for attr in ("encoder","ctc"):
        setattr(precision,attr,getattr(precision,attr).obj)
        wrap(precision,attr,"precision "+attr)
    for attr in ("verify_english","english_reading"):
        setattr(final_reading,attr,getattr(final_reading,attr).obj)
        wrap(final_reading,attr,attr)
    run(model,plans[:1],"A")
    result["first_series_A"]=profile.snapshot()
    result["elapsed"]=time.perf_counter()-start
    LOCAL.mkdir(exist_ok=True,parents=True)
    (LOCAL/"profile.json").write_text(json.dumps(result),"utf8")
    print("Supplement finished",round(result["elapsed"],2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root)
