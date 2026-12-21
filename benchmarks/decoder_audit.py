"""Compare masks and final rescoring against the same English gold words."""
import json
from pathlib import Path
import numpy as np
from benchmarks.target_panel import words, errors, read
from playback.turn_routing import TurnModel
from playback.final_reading import english_reading


def main():
    model = TurnModel()
    root = Path(".local-demo/gold-eval-2026-12-18")
    cases = json.loads((root/"cases-notsofar.json").read_text("utf8"))["cases"]
    totals = np.zeros(5, int)
    for c in cases:
        if c.get("kind") not in {"genuine", "brief"} or c["group"] not in {"MTG_32000", "MTG_32006"}:
            continue
        x = read(root/c["audio"])
        gold = words(c["reference"])
        mixed = model.asr.transcribe(x.tobytes(), "mixed")
        english = model.asr.transcribe(x.tobytes(), "en")
        final = english_reading(x, english) if english.strip() else english
        totals += [1, len(gold), *[errors(gold, words(h)) for h in (mixed, english, final)]]
    print("clips, words, mixed errors, English errors, rescored errors", totals.tolist())


if __name__ == "__main__":
    main()
