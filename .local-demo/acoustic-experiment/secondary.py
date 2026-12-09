"""Score a secondary operating point selected only by development F1."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from compare import AUDIO, HERE, ROOT, digest, evaluate, read, save, verify

def freeze():
    fit=read("fit.json")
    with np.load(HERE/"probe.npz") as model:
        chosen=max(fit["grid"],key=lambda r:(r["f1"],-r["fp"],r["penalty"]))
        np.savez(HERE/"probe-dev-f1.npz",coef=model["coef"],bias=model["bias"],penalty=chosen["penalty"])
    save("secondary-lock.json",{"selection":"maximum development switch F1, ties by fewer false events and higher cost","chosen":chosen,
         "weights_sha256":digest(HERE/"probe-dev-f1.npz"),"classifier_sha256":fit["classifier_sha256"]})
    print(chosen)

def main():
    if "--freeze" in sys.argv:
        freeze()
        return
    refs=verify()
    lock=read("secondary-lock.json")
    assert lock["weights_sha256"]==digest(HERE/"probe-dev-f1.npz")
    assert lock["classifier_sha256"]==digest(ROOT/"acoustic_classifier.py")
    inputs=[v for r in refs for v in ("--input",r["lang"],str((AUDIO/(r["id"]+".wav")).relative_to(ROOT)))]
    subprocess.run([sys.executable,"-X","utf8","acoustic_classifier.py","--probe",str(HERE/"probe-dev-f1.npz"),
                    *inputs,"--json",str(HERE/"secondary.json")],cwd=ROOT,check=True)
    score=evaluate(refs,read("secondary.json"))
    save("secondary-comparison.json",score)
    print(json.dumps(score["summary"]))
    verify()

if __name__=="__main__":main()
