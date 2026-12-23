"""Check the exact offline microphone model set used for release testing."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def track_directory(root=ROOT):
    default = root / ".local-demo/sortformer-test"
    restored = root / ".local-demo/verified-sortformer"
    return restored if not default.is_dir() and restored.is_dir() else default


def verify(root=ROOT, *, tdt=False):
    manifest = json.loads((root / "assets/microphone-models.json").read_text("utf8"))
    if not manifest:
        return ["Empty microphone model manifest"]
    issues = []
    for name, digest in manifest.items():
        if tdt and (name.startswith("models/sravaani_onnx/") or name.startswith("models/whisper-base/")):
            continue
        try:
            path = root / name
            if name.startswith(".local-demo/sortformer-test/"):
                path = track_directory(root) / path.name
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    issues.append(f"Checksum mismatch: {name}")
        except OSError as exc:
            issues.append(f"{name}: {exc.strerror}")
    return issues


if __name__ == "__main__":
    errors = verify()
    if errors:
        raise SystemExit("\n".join(errors))
    print("Microphone model files verified.")
