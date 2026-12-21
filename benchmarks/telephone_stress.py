"""Narrowband device stress. Hardware microphone and provider routing remain separate."""
import sys
import gc
import numpy as np
from scipy.signal import resample_poly
from benchmarks.paired import setup,options,Protected,send,save,levels


def compand(x):
    nb=resample_poly(x.astype(float),1,2)
    y=np.clip(nb/32768,-1,1)
    # Analytic mu-law, 256 levels. Not bit-exact G.711 transport.
    quant=np.rint(np.sign(y)*np.log1p(255*abs(y))/np.log(256)*127.5+.5)-.5
    linear=np.sign(quant)*np.expm1(abs(quant)*np.log(256)/127.5)/255
    linear[y==0]=0
    return levels(resample_poly(linear,2,1)[:len(x)],32768)


def experiment(m,tests):
    _,x,spans,refs=tests[0]
    x=x[:spans[4][4]]
    results={}
    for label,z in (("original",x),("companded",compand(x)),("variable",x.copy())):
        if label=="variable":
            for i,(_,a,b,*_) in enumerate(spans[2:5]):
                z[a:b]=levels(x[a:b],[.1,1.4,.5][i])
        s=Protected(m,options(refs))
        cards=send(s,z)
        results[label]=dict(active=s.activation,anchors=len(s.ev.anchors),
             counts=[sum(bool(t["text"]) and a<t["sample_end"]<=stop for t in cards)
                     for _,a,_,_,stop,*_ in spans[:5]],
             cuts=[t["sample_end"] for t in cards],
             empty=sum(not t["text"] for t in cards),
             presence=sum(t["speaker"].get("presence",False) for t in cards))
        save("9a",results)
        print(label,results[label],flush=True)
        s.discard_audio()
        del s
        gc.collect()


if __name__=="__main__":
    experiment(*setup(sys.argv[1]))
