"""Controlled CTC comparison on the same scenes as caller_scene. Gold anchors only."""
from collections import defaultdict
from copy import copy
import os

import numpy as np
from benchmarks.caller_calibration import samples
from benchmarks.target_panel import errors, words
from playback.caller_isolation import prepare_reference
from playback.turn_routing import TurnModel


def main():
    os.environ["SRAVAANI_REQUIRE_CALLER_MATCH"] = "on"
    clips = samples("32005", {"Linda", "Sarah"})
    totals = defaultdict(lambda: np.zeros(4, int))
    model = TurnModel()
    for a, b in [("Linda", "Sarah"), ("Sarah", "Linda")]:
        template = prepare_reference([x for x, _ in clips[a][:3]])
        for ratio in (0, 1, 2):
            for (x, ref), (other, _) in zip(clips[a][3:6], clips[b][3:6]):
                y = np.resize(other.astype(float), len(x))
                y *= ratio*np.std(x)/max(1., np.std(y))
                mixed = ((x+y)/max(1., np.max(np.abs(x+y))/32000)).astype("<i2")
                stream = copy(template)
                extracted = np.concatenate((stream.push(mixed.astype(np.float32)/32768), stream.flush()))
                isolated = np.clip(extracted*32768, -32768, 32767).astype("<i2")
                assert len(isolated) == len(x)
                gold = words(ref)
                counts = [errors(gold, words(model.asr.transcribe(z.tobytes(), "mixed")))
                          for z in (mixed, isolated)]
                totals[ratio] += [1, len(gold), *counts]
            print(a, ratio, totals[ratio].tolist(), flush=True)


if __name__ == "__main__":
    main()
