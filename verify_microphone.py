"""Check the exact offline microphone model set used for release testing."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify(root=ROOT):
    manifest = json.loads((root / "assets/microphone-models.json").read_text("utf8"))
    if not manifest:
        return ["Empty microphone model manifest"]
    issues = []
    for name, digest in manifest.items():
        try:
            with (root / name).open("rb") as stream:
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
