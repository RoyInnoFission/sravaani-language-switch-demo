"""Script and stability counters only. No generated reference text."""
import re
import os
import sys
import unicodedata
from benchmarks.paired import setup,read,text,save,guard


def scripts(t):
    return [bool(re.search(r,t)) for r in ("[\u0980-\u09ff]","[a-zA-Z]","[\u0900-\u097f]")]


def experiment(m,tests):
    groups={}
    for _,x,spans,_ in (tests[0],tests[-1]):
        for label,a,b,_,end,*_ in spans:
            if not (label.startswith("short") or label in ("clean","mixture","background")):
                continue
            guard()
            audio=x[a:b].tobytes()
            os.environ["SRAVAANI_BENGALI_PRECISION"]="1"
            base=text(read(m,x[a:end]))
            os.environ["SRAVAANI_BENGALI_PRECISION"]="0"
            try:
                no=text(read(m,x[a:end]))
            finally:
                os.environ["SRAVAANI_BENGALI_PRECISION"]="1"
            inputs=[base,no,m.asr.transcribe(audio,"mixed"),m.asr.transcribe(audio,"bn"),
                    m.asr.transcribe(audio,"mixed",tail_context=x[b:b+4000].tobytes())]
            for key,t in zip(("G","no precision","mixed","bn","tail"),inputs):
                bn,en,hi=scripts(t)
                counters=groups.setdefault(key,[0]*7)
                for i,v in enumerate((bool(t),bn,en,hi,sum((bn,en,hi))>1,t==base,
                                      unicodedata.normalize("NFC",t)!=t)):
                    counters[i]+=int(v)
            save("8a",groups)
    print(groups, "spotter loaded",m.asr.word_spotter is not None)


if __name__=="__main__":
    experiment(*setup(sys.argv[1]))
