"""Fetch a bounded FLEURS English pilot (CC BY 4.0), preserving official splits."""
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile
import sys
from urllib.request import urlopen

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
DEST = ROOT / ".local-demo/english"
BASE = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/en_us/"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, count in (("train", 75), ("dev", 12), ("test", 12)):
        manifest = DEST / (split + ".json")
        if manifest.exists() and "--refresh" not in sys.argv:
            saved = json.loads(manifest.read_text(encoding="utf8"))
            for row in saved:
                if hashlib.sha256((ROOT/row["path"]).read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError("Cached English audio changed; use --refresh to restore: " + row["id"])
            rows.extend(saved)
            continue
        with urlopen(BASE + split + ".tsv", timeout=90) as response:
            metadata = list(csv.reader(io.StringIO(response.read().decode()), delimiter="\t", quoting=csv.QUOTE_NONE))
        eligible = {r[1]: r for r in metadata if 3*16000 <= int(r[-2]) <= 12*16000}
        selected = []
        with urlopen(BASE + "audio/" + split + ".tar.gz", timeout=90) as response:
            with tarfile.open(fileobj=response, mode="r|gz") as archive:
                for entry in archive:
                    name = Path(entry.name).name
                    if not entry.isfile() or name not in eligible:
                        continue
                    raw = archive.extractfile(entry).read()
                    audio, rate = sf.read(io.BytesIO(raw), dtype="float32")
                    pcm = np.rint(np.clip(audio * 32768, -32768, 32767)).astype("<i2")
                    if rate != 16000 or pcm.ndim != 1:
                        raise ValueError("Unexpected FLEURS audio format")
                    if not np.any(pcm):
                        raise ValueError("English recording is silent after conversion")
                    file = DEST / (split + "-" + name)
                    sf.write(file, pcm, rate, subtype="PCM_16")
                    selected.append({"id": file.stem, "path": str(file.relative_to(ROOT)), "lang": "en",
                        "split": split, "text": eligible[name][3], "source_file": name,
                        "source": BASE + "audio/" + split + ".tar.gz", "license": "CC-BY-4.0",
                        "sha256": hashlib.sha256(file.read_bytes()).hexdigest()})
                    if len(selected) == count:
                        break
        if len(selected) != count:
            raise ValueError("Insufficient speech files")
        manifest.write_text(json.dumps(selected, indent=2), encoding="utf8")
        rows.extend(selected)
        print(split, len(selected), flush=True)
    if len({r["source_file"] for r in rows}) != len(rows):
        raise ValueError("Duplicate recording across English splits")
    (DEST / "manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
