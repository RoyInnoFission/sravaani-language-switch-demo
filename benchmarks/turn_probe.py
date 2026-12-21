"""Local Smart Turn classification, separate from integrated endpoint timing."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import soundfile as sf

from playback.smart_turn import load


def main():
    root = Path(".local-demo/turn-eval")
    model = load()
    assert model is not None
    cases = json.loads((root/"panel.json").read_text())
    for lang in ("ben", "hin", "eng"):
        counts = Counter()
        times = []
        for c in cases:
            if c["language"] != lang:
                continue
            x, rate = sf.read(root/c["file"], dtype="int16")
            assert rate == 16000
            before = perf_counter()
            p = model(x)
            times.append(1000*(perf_counter()-before))
            assert p is not None
            counts["positive" if c["complete"] else "negative"] += 1
            counts["false_end" if not c["complete"] else "miss"] += int((p >= .5) != c["complete"])
            counts["synthetic"] += int(c["synthetic"])
        print(lang, dict(counts), np.percentile(times, [50, 95, 99]).round(1))


if __name__ == "__main__":
    main()
