"""Local three-way separation test. Reference audio is disjoint from mixture."""
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from benchmarks.side_by_side import room, mix
from playback.speech_check import SpeechChecks
from playback.separate import Separator, select


def sisdr(y, target):
    x = target.astype(float) - target.mean()
    y = y.astype(float) - y.mean()
    projection = x * ((x @ y) / max(1e-10, x @ x))
    return 10*np.log10(max(1e-10, projection @ projection) /
                       max(1e-10, (y-projection) @ (y-projection)))


def main():
    os.environ.update(SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION="wideband")
    checks = SpeechChecks(Path("models/speech-selection"))
    speakers = room()
    refs = [[checks.inspect_guard(mix(x[:24000]))[0] for x in (rows[0], rows[2])] for rows in speakers]
    for name in os.getenv("COMPARE", "wsj03mix libri3mix").split():
        if name == "tas":
            from benchmarks.tasnet import TasNet
            model = TasNet()
        else:
            model = Separator(name)
        if os.getenv("BANDLIMIT"):
            from scipy.signal import resample_poly
            refs = [[checks.inspect_guard(mix(resample_poly(resample_poly(x[:24000], 1, 2), 2, 1)))[0]
                     for x in (rows[0], rows[2])] for rows in speakers]
        results = []
        for omitted in (None, 0, 1, 2):
            sources = [rows[1] for i, rows in enumerate(speakers) if i != omitted]
            full = np.frombuffer(mix(*sources), "<i2")
            window = int(os.getenv("WINDOW", "24000"))
            for start in range(0, len(full)-15999, window):
                audio = full[start:start+window]
                t = perf_counter()
                parts = model.split(audio)
                cost = perf_counter()-t
                probes = [checks.inspect_guard(x.tobytes()) for x in parts]
                for i in (range(3) if omitted is None else [omitted]):
                    scores = np.array([[float(v.joint @ p[0].joint) for v in refs[i]] for p in probes])
                    best = scores.mean(axis=1).argmax()
                    delta = None
                    if omitted is None:
                        target = speakers[i][1][start:start+len(audio)]
                        delta = sisdr(parts[best], target)-sisdr(audio, target)
                        results.append(delta)
                    print("candidate" if select(scores) is not None else "hold", name, i, start, round(cost,2), scores[best].round(2),
                          round(np.sort(scores.mean(axis=1))[-2], 2), round(probes[best][1],2),
                          round(delta,2) if delta is not None else "absent", flush=True)
        print(name, "mean gain", np.mean(results), flush=True)


if __name__ == "__main__":
    main()
