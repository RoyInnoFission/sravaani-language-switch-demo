"""Fit on speaker-disjoint monolingual data; select the switch cost on prior development audio."""
import hashlib
import json
import sys
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from data import AUDIO, EXCLUDED, HERE, MIXED, OLD, read, save
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from acoustic_classifier import SraVaani, LANGS, RATE, acoustic_features, boundaries, decode_path, read_wav

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def features(model, path, train=False):
    cache=HERE/"features"
    cache.mkdir(exist_ok=True)
    dest=cache/(path.stem+("-train.npz" if train else "-full.npz"))
    if not dest.exists():
        result=acoustic_features(model,read_wav(path),max_active=8 if train else None)
        x,active=(result,np.ones(len(result),bool)) if train else result
        np.savez_compressed(dest,x=x,active=active)
    with np.load(dest) as f:return f["x"],f["active"]

def main():
    data=read("train.json")
    assert not {row["speaker"] for row in data}&EXCLUDED
    calibration=set()
    for lang in LANGS:
        speakers=sorted({r["speaker"] for r in data if r["lang"]==lang})
        calibration.update(speakers[-3:])
    train=[r for r in data if r["speaker"] not in calibration]
    mono_dev=[r for r in data if r["speaker"] in calibration]
    m=SraVaani(ROOT/"models/sravaani_onnx")
    x=[]; y=[]
    for i,r in enumerate(train):
        v,_=features(m,AUDIO/(r["id"]+".wav"),True)
        if len(v):
            x.append(v)
            y.extend([LANGS.index(r["lang"])]*len(v))
        if (i+1)%25==0:print("Encoded training recordings",i+1,"/",len(train),flush=True)
    x=np.concatenate(x)
    scale=StandardScaler().fit(x)
    with threadpool_limits(limits=1):
        fit=LogisticRegression(C=.02,class_weight="balanced",max_iter=1000).fit(scale.transform(x),y)
    coef=(fit.coef_[0]/scale.scale_).astype("float32")
    bias=float(fit.intercept_[0]-coef@scale.mean_)
    dev=[]
    for r in mono_dev:
        v,a=features(m,AUDIO/(r["id"]+".wav"))
        dev.append((v@coef+bias,a,r["lang"],[]))
    old=json.loads((OLD/"references.json").read_bytes())
    for r in old:
        v,a=features(m,OLD/(r["clip"]+".wav"))
        dev.append((v@coef+bias,a,r["initial"],r["references"]))
    grid=[]
    for cost in (2,3,4,5,6,8,10,12,16,20,28):
        tp=missed=extra=mono=0
        for scores,a,initial,refs in dev:
            pred=boundaries(decode_path(scores,a,initial,cost),initial)
            # Each old development clip has at most one reference in each direction.
            used=set()
            for r in refs:
                candidates=[(abs(s/RATE-r["clip_s"]),i) for i,(s,f,t) in enumerate(pred)
                            if i not in used and f==r["from"] and t==r["to"]]
                if candidates and min(candidates)[0]<=.5:
                    used.add(min(candidates)[1]);tp+=1
                else:missed+=1
            extra+=len(pred)-len(used)
            if not refs:mono+=len(pred)
        grid.append({"penalty":cost,"tp":tp,"fn":missed,"fp":extra,"mono_fp":mono,
                     "f1":2*tp/max(1,2*tp+missed+extra)})
    # Prefer costs causing zero control switches when available, then development
    # event F1. Tie-break on fewer false events and stronger evidence for a change.
    best=max(grid,key=lambda r:(-r["mono_fp"],r["f1"],-r["fp"],r["penalty"]))
    np.savez(HERE/"probe.npz",coef=coef,bias=bias,penalty=best["penalty"])
    save("fit.json",{"train_ids":[r["id"] for r in train],"train_speakers":sorted({r["speaker"] for r in train}),
          "calibration_ids":[r["id"] for r in mono_dev]+[r["clip"] for r in old],
          "calibration_speakers":sorted(calibration|{r["speaker"] for r in old}),
          "heldout_speakers":sorted({s.split("-")[1] for ids in MIXED.values() for s in ids}),
          "windows_by_language":dict(Counter(LANGS[v] for v in y)),"grid":grid,"selected":best,
          "probe_sha256":digest(HERE/"probe.npz"),"classifier_sha256":digest(ROOT/"acoustic_classifier.py")})
    print("Frozen",best,flush=True)

if __name__=="__main__":main()
