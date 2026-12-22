"""Private development fixtures. No waveform, text or vector export."""
import ctypes as c
import os
import sys
import time
import json
from pathlib import Path
import numpy as np
from benchmarks.phase7a import config, panel, configure, TurnModel, pcm
from playback.endpoint_lab import Session
from playback.preservation import Protected

LOCAL=Path(".local-demo/readiness")
LOCAL.mkdir(exist_ok=True,parents=True)


def available():
    if sys.platform!="win32":
        return None
    a=(c.c_ulonglong*8)(64)
    if not c.windll.kernel32.GlobalMemoryStatusEx(a):
        raise RuntimeError("memory counter")
    return min(a[2],a[4])>>20


def guard():
    if (available() or 4096)<700:
        time.sleep(3)
        if (available() or 4096)<700:
            raise MemoryError("low system headroom")


def save(key,obj):
    tmp=LOCAL/(key+".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False),"utf8")
    tmp.replace(LOCAL/(key+".json"))


def setup(root):
    configure()
    os.environ.update(SRAVAANI_EN_FINAL="off",SRAVAANI_VERIFY_ENGLISH="0",
                      SRAVAANI_REQUIRE_CALLER_MATCH="off",SRAVAANI_CALLER_FUSION="off")
    from playback.bengali_final import prepare
    tests,_=panel(Path(root))
    guard()
    m=TurnModel()
    prepare()
    return m,tests


def options(refs,arm="I0"):
    cfg=config("H3",refs)
    cfg["protected"]=[arm,"manual","","",False]
    return cfg


def send(s,x):
    for i in range(0,len(x),2560):
        if i%40960==0:
            guard()
        s.feed(x[i:i+2560].tobytes())
    s.feed(b"",True)
    return list(s.cards.values())


def read(m,x):
    cfg=config("H3",[])
    cfg.pop("integrated")
    return send(Session(m,cfg),x)


def text(cards):
    return " ".join(t["text"] for t in cards if t["text"]).strip()


def levels(y,ratio):
    return np.clip(np.rint(y.astype(float)*ratio),-32768,32767).astype("<i2")


def evidence(s,z):
    results=[]
    for size in (8000,16000,24000):
        hits=valid=n=0
        for i in range(0,len(z)-size+1,size):
            piece=z[i:i+size]
            r=s.ev.enc.inspect_guard(piece.tobytes())
            from playback.integrated import clean
            n+=1
            if clean(r,size):
                valid+=1
                hits+=int(s.ev.enc.compare(s.ev.anchors,r[0],size)[1])
        results.append([n,valid,hits])
    return results


def compare(m,tests):
    _,x,spans,refs=tests[0]
    s=Protected(m,options(refs))
    stop=spans[4][4]
    cards=send(s,x[:stop])
    assert s.ev.anchors and s.activation is not None
    y=pcm(s.extracted)
    assert len(y)==stop
    rows={}
    for label,a,b,_,end,*rest in spans[2:5]:
        z=y[a:end]
        # Fixed +3 dB and bounded peak normalization are separate arms.
        gain=min(2.,max(1.,16000/max(1,np.max(abs(z.astype(float))))))
        group=[t for t in cards if a<t["sample_end"]<=end]
        arms=[read(m,x[a:end]),read(m,z),read(m,levels(z,gain)),
              read(m,levels(z,1.413)),read(m,y[a:b]),group]
        rows[label]=dict(words=[len(text(t).split()) for t in arms],
                         cuts=[len(t) for t in arms],gain=round(float(gain),2),
                         same=[text(t)==text(group) for t in arms],
                         raw=evidence(s,x[a:b]),extracted=evidence(s,y[a:b]))
        print(label,rows[label],available(),flush=True)
        save("7c",rows)
    s.discard_audio()


if __name__=="__main__":
    compare(*setup(sys.argv[1]))
