"""Independent fictional transport check. Only local generated audio, no live patients."""
from pathlib import Path
import wave
import numpy as np
from scipy.signal import resample_poly
from benchmarks.studio_transport import call,uuid4

BASE=Path(".local-demo/fictional")


def read(name):
    with wave.open(str(BASE/(name+".wav"))) as f:
        assert f.getnchannels()==1 and f.getsampwidth()==2
        y=np.frombuffer(f.readframes(f.getnframes()),"<i2").astype(float)
        return resample_poly(y,16000,f.getframerate())


def check():
    a,b,c,d,e=[read("test"+str(i)) for i in range(5)]
    other=read("other")
    n=0
    confirmed=False
    token=str(uuid4())
    call(token,0,"start")
    # Approximate equal RMS. Preserve the competing signal through the pause.
    bg=other*np.linalg.norm(c)/np.linalg.norm(other[:len(c)])
    simultaneous=c+bg[:len(c)]
    ongoing=bg.copy()
    ongoing[:len(c)]+=c
    resumed=ongoing.copy()
    p=len(c)+24000
    resumed[p:p+len(d)]+=d
    for label,x in [("first",a),("second",b),("solo",c),("other",other),("mix",simultaneous),
                    ("ongoing",ongoing),("resumed",resumed),("short",d),("repair",e)]:
        peak=max(abs(x))
        data=(x*min(1.,31000/peak)).astype("<i2").tobytes()+bytes(128000)
        found=[]
        for i in range(0,len(data),5120):
            out=call(token,n,"audio",data[i:i+5120])
            n+=1
            for card in out["cards"]:
                found.append((card["state"],len(card["text"].split())))
            if out["stage"]=="confirm" and not confirmed:
                call(token,n,"confirm")
                confirmed=True
        print(label,out["stage"],found,flush=True)
    print("tail",len(call(token,n,"finish")["cards"]))


if __name__=="__main__":
    check()
