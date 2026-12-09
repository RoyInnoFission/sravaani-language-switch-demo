"""Set up an isolated read-only benchmark of the current demo."""
from pathlib import Path
import hashlib, json, sys
import requests
HERE=Path(__file__).resolve().parent
PROJ=HERE.parents[1]
FILES=["demo.py","sravaani.py","detector.py","short_turns.py",
       "models/sravaani_onnx/tokenizer.model","models/sravaani_onnx/encoder-sravaani.onnx","models/sravaani_onnx/ctc-sravaani.onnx"]
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def snapshot():
    return {n:digest(PROJ/n) for n in FILES}
if __name__=="__main__":
    lock=HERE/"detector-lock.json"
    if not lock.exists(): lock.write_text(json.dumps(snapshot(),indent=2)+"\n")
    elif json.loads(lock.read_bytes())!=snapshot(): raise ValueError("Detector changed")
    url="https://openslr.org/resources/53/utt_spk_text.tsv"
    dest=HERE/"slr53.tsv"
    if not dest.exists():
        r=requests.get(url,timeout=60);r.raise_for_status()
        dest.write_bytes(r.content)
    print(dest.stat().st_size, dest.read_text(encoding="utf8").splitlines()[:2])
