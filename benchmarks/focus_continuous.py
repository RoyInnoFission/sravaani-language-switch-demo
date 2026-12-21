"""Mixed opening followed by an independent caller or absent third speaker."""
import os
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
    a, b, c = panel()
    mixture = ((a[0][0][:48000].astype(float)+b[0][0][:48000])/2).astype("<i2")
    for label, speaker in [("caller", a), ("other", c), ("also_present", b)]:
        gate = SpeakerGuard(checks, CallerIdentity(isolate_caller=False)).gate
        start = np.pad(mixture, (0, 48000))
        x = np.concatenate([start, speaker[0][0], np.zeros(32000, "<i2")])
        y = play(gate, model, x, 1)
        assert len(y) == len(x)
        print(label, "mixed", bool(y[:len(start)].any()), "later", bool(y[len(start):].any()),
              gate.last_failure, flush=True)
    checks.work.shutdown()


if __name__ == "__main__":
    main()
