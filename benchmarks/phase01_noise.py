"""Synthetic non-speech controls for the dev grid, independent of the phone panel."""
from collections import Counter
import json
import numpy as np
from faster_whisper.vad import get_vad_model
from benchmarks.phase01 import sweep


def main():
    rng = np.random.default_rng(101)
    t = np.arange(32000)/16000
    model = type("Vad", (), {"turn_vad": get_vad_model()})()
    totals = Counter()
    for gain in (0, 40, 400, 4000):
        for noise in (rng.normal(size=len(t)), np.sin(t*100*np.pi),
                      rng.normal(size=len(t))*np.sin(3*t)**6, (t%0.25 < .005).astype(float)):
            sweep(model, np.rint(gain*noise).astype("<i2"), totals)
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
