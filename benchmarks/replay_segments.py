"""Run from repo root with python -m benchmarks.replay_segments DIR. No text output."""
import os
import time
import sys
from pathlib import Path
import numpy as np
import soundfile as sf

from playback.speech_check import CallerIdentity, SpeakerGuard, SpeechChecks, original
from playback.turn_routing import TurnStream, TurnModel


def main(directory):
    os.environ.update(SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION=os.getenv("SRAVAANI_CALLER_FUSION", "trained"),
                      SRAVAANI_CALLER_ISOLATION="off", SRAVAANI_HI_FINAL="precision",
                      SRAVAANI_EN_FINAL="whisper", SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on")
    def read(name):
        x, rate = sf.read(next(directory.glob(name + "-*.wav")), dtype="int16")
        assert rate == 16000 and x.ndim == 1
        return x[8000:]
    model = TurnModel()
    checks = SpeechChecks(Path("models/speech-selection"))
    def vector(x):
        return checks.inspect_guard(x.tobytes())[0]
    left, right = (vector(read(name)[:48000]) for name in ("844424930777901", "844424930907867"))
    a, b = read("844424930907820"), read("844424931278634")
    quiet = np.zeros(16000, dtype="int16")
    identity = CallerIdentity(isolate_caller=False)
    identity.reference, identity.confirmation = left, right
    guard = SpeakerGuard(checks, identity)
    for x in (a[:32000], b[:16000], np.r_[a[:32000], b[:8000]], b[:8000]):
        v = vector(x)
        print("ECAPA", round(float(original(left) @ original(v)), 3),
              "anchors", np.round(identity.anchor_scores(v), 3), "qualified", guard.qualified_probe(v, len(x)))
    for name, gap, mid in (("A", 0, a[32000:48000]), ("ABA", 350, b[:16000]),
                           ("pause", 350, quiet), ("AAA", 350, a[32000:48000]),
                           ("closed", 2000, b[:16000]), ("short", 0, a[:9600]),
                           ("B", 0, b[:32000]), ("no_gap", 0, b[:16000])):
        x = mid if name in ("B", "short") else np.r_[a[:32000], quiet.repeat(2)[:gap*16], mid,
                                                       quiet[:gap*16], a[48000:72000]]
        x = np.r_[x, quiet, quiet]
        identity = CallerIdentity(isolate_caller=False)
        identity.reference, identity.confirmation = left, right
        stream = TurnStream(model, speaker_guard=SpeakerGuard(checks, identity),
                            browser_preview=True, endpoint_context="faq")
        start, cpu = time.monotonic(), time.process_time()
        draft, finals, rejects = None, [], []
        for k in range(0, len(x), 3200):
            chunk = x[k:k+3200]
            time.sleep(max(0, start + (k+len(chunk))/16000 - time.monotonic()))
            r = stream.feed(chunk.tobytes(), final=k+len(chunk)==len(x))
            now = round(1000*(time.monotonic()-start))
            if (r.get("live_preview") or {}).get("text") and draft is None:
                draft = now
            finals.extend((now, round(t["endpoint_s"]*1000), len(t["transcript"].split())) for t in r["turns"])
            rejects.extend(t["speaker"]["status"] for t in r["rejected_turns"])
        print(name, draft, finals, rejects, "cpu_s", round(time.process_time()-cpu, 2),
              "rtf", round((time.monotonic()-start)*16000/len(x), 3), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
