"""Recreate the two FLEURS fixtures and three joined WAVs. Dataset: google/fleurs."""
import argparse
import csv
import io
from pathlib import Path
import tarfile
from urllib.request import urlopen

import numpy as np
import soundfile as sf


SOURCES = {"hi": "10003386135529782184.wav", "bn": "10040842285215808423.wav"}


def fetch(lang, name):
    base = f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/{lang}_in/"
    with urlopen(base + "dev.tsv", timeout=90) as response:
        entries = csv.reader(io.StringIO(response.read().decode()), delimiter="\t")
        reference = next(row[3] for row in entries if row[1] == name)
    with urlopen(base + "audio/dev.tar.gz", timeout=90) as response, tarfile.open(fileobj=response, mode="r|gz") as archive:
        for entry in archive:
            if entry.isfile() and Path(entry.name).name == name:
                with archive.extractfile(entry) as source:
                    audio, rate = sf.read(io.BytesIO(source.read()), dtype="float32")
                if rate != 16000 or audio.ndim != 1:
                    raise ValueError("Unexpected FLEURS audio format")
                return np.rint(np.clip(audio * 32768, -32768, 32767)).astype("<i2"), reference
    raise ValueError(f"Missing FLEURS recording {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".local-demo"))
    root = parser.parse_args().output
    root.mkdir(parents=True, exist_ok=True)
    audio = {}
    for lang, name in SOURCES.items():
        audio[lang], ref = fetch(lang, name)
        sf.write(root / f"{lang}-pcm.wav", audio[lang], 16000)
        (root / f"{lang}-reference.txt").write_text(ref, encoding="utf-8")
    for name in ("hi-bn", "bn-hi", "hi-bn-hi"):
        sf.write(root / (name + ".wav"), np.concatenate([audio[k] for k in name.split("-")]), 16000)


if __name__ == "__main__":
    main()
