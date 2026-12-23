"""Provision the pinned local models. Only the explicit install command uses the network."""

from pathlib import Path
import hashlib, json, os, tempfile, shutil, urllib.request

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "assets/tdt15.json").read_text("utf8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ensure(name, install=False):
    spec = MANIFEST[name]
    for rel, expected in spec["files"].items():
        path = ROOT / "models" / name / rel
        if path.is_file() and digest(path) == expected:
            continue
        if not install:
            raise RuntimeError(
                f"Missing or altered {path}. Run python prepare_tdt15.py"
                + (" --research-reuse" if name == "realtime" else "")
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading", rel, flush=True)
        url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{rel}"
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            tmp = Path(out.name)
        try:
            with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
                shutil.copyfileobj(r, f)
            if digest(tmp) != expected:
                raise ValueError(f"Checksum mismatch for {rel}")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def use_tdt():
    version = os.getenv("SRAVAANI_VERSION", "auto")
    if version not in ("auto", "1.0", "1.5"):
        raise ValueError("Use SRAVAANI_VERSION=1.5 or 1.0")
    return version == "1.5" or (
        version == "auto" and (ROOT / "models/sravaani15").exists()
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--research-reuse",
        action="store_true",
        help="Also install NVIDIA Real-time RE-USE for noncommercial research only",
    )
    p.add_argument("--verify", action="store_true", help="Check files offline")
    args = p.parse_args()
    ensure("sravaani15", not args.verify)
    if args.research_reuse:
        ensure("realtime", not args.verify)
    print("Model files verified.")
