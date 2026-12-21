"""Separate Kathbath stress check with the same acoustic conditions as side_by_side."""
from collections import Counter
from pathlib import Path
import numpy as np
from benchmarks.focus_panel import configure, play
from benchmarks.side_by_side import room, mix
from playback.speech_check import CallerIdentity, SpeakerGuard, SpeechChecks
from playback.turn_routing import TurnModel


def main():
    configure()
    checks = SpeechChecks(Path("models/speech-selection"))
    model = TurnModel()
    from playback.speaker_tracks import networks
    networks()  # Same warmup as run_live_test.py --checked
    speakers = room()
    totals = Counter()
    for i, caller in enumerate(speakers):
        b, c = speakers[(i+1)%3], speakers[(i+2)%3]
        for label, sources in [("solo", [caller[0]]), ("pair", [caller[0], b[0]]),
                               ("three", [caller[0], b[0], c[0]])]:
            guard = SpeakerGuard(checks, CallerIdentity(isolate_caller=False))
            gate = guard.gate
            x = np.frombuffer(mix(*sources), "<i2")[:48000]
            heard = play(gate, model, x, 1)
            assert len(heard) == len(x)
            if gate.focus_error:
                print("opening held", i, label, gate.focus_error, flush=True)
            totals[label+"_attempts"] += 1
            totals[label+"_passed"] += int(np.any(heard))
            if label != "solo" or guard.identity.reference is None:
                continue
            for name, signal in [("caller", caller[2]), ("other", b[2]), ("other", c[2])]:
                gate = SpeakerGuard(checks, guard.identity).gate
                probe = np.pad(np.frombuffer(mix(signal[:32000]), "<i2"), (0, 8000))
                out = play(gate, model, probe, 2)
                totals[name+"_trials"] += 1
                totals[name+"_passed"] += int(np.any(out))
        print(i, dict(totals), flush=True)
    checks.work.shutdown()


if __name__ == "__main__":
    main()
