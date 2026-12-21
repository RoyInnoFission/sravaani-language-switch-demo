"""Download the public cleaned VAANI subset into ignored local storage."""

from hashlib import file_digest
from pathlib import Path
import subprocess

ROOT = Path(".local-demo/malda")
REV = "135f3a112abfd5d0a0c26ed0cfc57e83471422d7"
SHARDS = [(384615705, "fc891cf18f0abf6792a0ccfe1ce8d2c9a63ef8a4e2826b2b49aa05ab06304e1f"),
          (541883989, "6f087a566fc51972c20e43ff39efdca94d888dffb501fc0846d5db4f77bd6425")]


def valid(path, index):
    if not path.exists() or path.stat().st_size != SHARDS[index][0]:
        return False
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest() == SHARDS[index][1]


def download(index):
    ROOT.mkdir(parents=True, exist_ok=True)
    size = SHARDS[index][0]
    url = (f"https://huggingface.co/datasets/abar-uwc/vaani-westbengal_malda-cleaned/resolve/{REV}"
           f"/data/train-0000{index}-of-00002.parquet?download=true")
    target = ROOT/f"{index}.parquet"
    if not valid(target, index):
        subprocess.run(["curl", "-fsSL", "--max-time", "900", "--retry", "2",
                        "-o", str(target), url], check=True)
    if not valid(target, index):
        raise ValueError("Unexpected checksum")
    print("verified", target, flush=True)


if __name__ == "__main__":
    for i in range(2):
        download(i)
