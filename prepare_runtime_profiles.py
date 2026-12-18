"""Copy the published small runtime profiles beside separately provisioned encoders."""
from pathlib import Path
import shutil

root = Path(__file__).resolve().parent
source = root / "assets/runtime-profiles"
destination = root / "models/speech-selection"
destination.mkdir(parents=True, exist_ok=True)
for name in ("telephone_mean.npy", "telephone_verifier.npz", "vanpy_age_ann.npz"):
    path = source / name
    if not path.is_file():
        raise FileNotFoundError(path)
    shutil.copy2(path, destination / name)
    print("Prepared", name)
