"""Compare paused same-voice and switched-voice openings on public probes."""
import os
from collections import Counter
from pathlib import Path
import numpy as np
from benchmarks.focus_panel import configure, panel, play
from playback.speaker_tracks import networks
from playback.speech_check import CallerIdentity, SpeakerGuard, SpeechChecks
from playback.turn_routing import TurnModel


def main():
    os.environ["SRAVAANI_CALLER_FOCUS"] = "on"
    configure()
    model = TurnModel()
    checks = SpeechChecks(Path("models/speech-selection"))
    networks()
    groups = panel()
    totals = Counter()
    for i, first in enumerate(groups):
        for j, second in enumerate(groups):
            gate = SpeakerGuard(checks, CallerIdentity(isolate_caller=False)).gate
            x = np.concatenate([first[0][0][:18000], np.zeros(12800, "<i2"),
                                second[0][0][18000:42000], np.zeros(12000, "<i2")])
            y = play(gate, model, x, 1)
            assert len(y) == len(x)
            label = "solo" if i == j else "switch"
            totals[label] += 1
            totals[label+"_first"] += int(np.any(y[:18000]))
            totals[label+"_second"] += int(np.any(y[30800:]))
            print(i, j, gate.last_failure, dict(totals), flush=True)
    checks.work.shutdown()


if __name__ == "__main__":
    main()
