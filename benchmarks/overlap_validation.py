"""Independent clips for profile and test, rotating the target and measuring leakage."""
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.side_by_side import room, mix
from benchmarks.separation_compare import sisdr
from playback.speech_check import SpeechChecks
from playback.separate import isolate


def main():
    os.environ.update(SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION="wideband")
    checks = SpeechChecks(Path("models/speech-selection"))
    speakers = room()
    durations = []
    recovered = wrong = positives = negatives = 0
    for role, rows in enumerate(speakers):
        anchors = [checks.inspect_guard(mix(x[:24000]))[0] for x in (rows[0], rows[2])]
        example = checks.inspect_guard(mix(rows[0][24000:48000]))[0]
        for present in (False, True):
            sources = [r[1] for i, r in enumerate(speakers) if i != role or present]
            audio = np.frombuffer(mix(*sources), "<i2")
            for start in range(0, len(audio)-15999, 24000):
                x = audio[start:start+24000]
                before = perf_counter()
                result = isolate(checks, x, anchors, [example])
                ms = round((perf_counter()-before)*1000)
                durations.append(ms)
                positives += int(present)
                negatives += int(not present)
                label = "held"
                if result is not None:
                    y = result[0]
                    scores = [sisdr(y, s[start:start+len(x)]) for s in sources]
                    label = "wrong voice"
                    if present and np.argmax(scores) == role:
                        recovered += 1
                        label = f"caller gain {scores[role]-sisdr(x, sources[role][start:start+len(x)]):.2f} dB"
                    else:
                        wrong += 1
                print(role, present, start, ms, label, flush=True)
    print("Caller recovered", recovered, "/", positives, "absent windows", negatives,
          "wrong outputs", wrong, "p50/p95 ms", np.percentile(durations, [50, 95]).round().tolist())
    if wrong:
        raise SystemExit("Wrong speaker selected")


if __name__ == "__main__":
    main()
