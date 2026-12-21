"""Continuous guarded microphone replay. Every trial has a known target opener."""
from pathlib import Path
from time import perf_counter
from collections import Counter
import numpy as np
from benchmarks.focus_panel import configure, panel
from benchmarks.retry_replay import edits
from benchmarks.target_panel import words
from playback.speech_check import CallerIdentity, SpeakerGuard, SpeechChecks
from playback.turn_routing import TurnModel, TurnStream
from voicebot_worker import verified_output


def run(model, checks, playlist):
    guard = SpeakerGuard(checks, CallerIdentity(isolate_caller=False))
    stream = TurnStream(model, speaker_guard=guard, browser_preview=True, endpoint_context="faq")
    timings, turns, clips, verified = [], [], [], []
    start = 0
    for label, (audio, text) in playlist:
        clips.append((label, start/16000, (start+len(audio))/16000, words(text)))
        start += len(audio)+40000
    signal = np.concatenate([np.pad(x, (0, 40000)) for _, (x, _) in playlist])
    for offset in range(0, len(signal), 2560):
        begin = perf_counter()
        result = stream.feed(signal[offset:offset+2560].tobytes(), final=offset+2560 >= len(signal))
        timings.append((perf_counter()-begin)*1000)
        turns.extend(result["turns"])
        verified.extend(verified_output(result)["turns"])
    total = Counter()
    for label, lo, hi, ref in clips:
        def inside(turn):
            return lo <= turn["last_speech_s"] < hi+.5
        matched = [t for t in turns if inside(t)]
        hyp = words(" ".join(t["transcript"] for t in matched))
        permission = any(inside(t) for t in verified)
        if label == "other":
            total.update(others=1, leaked=int(bool(hyp)), authorized=int(permission))
        else:
            cost, deleted = edits(ref, hyp)
            total.update(words=len(ref), errors=cost, deleted=deleted,
                         first=int(bool(ref and hyp and ref[0] == hyp[0])),
                         lost=int(not hyp))
        print(label, round(lo, 2), len(ref), len(hyp), [t["speaker"]["status"] for t in matched], flush=True)
    print("packet p50/95/99", np.percentile(timings, [50, 95, 99]).round(), dict(total),
          guard.gate.timing(), flush=True)
    return total


def main():
    configure()
    model = TurnModel()
    checks = SpeechChecks(Path("models/speech-selection"))
    a, b, c = panel()
    run(model, checks, [("opening", a[0]), ("other", b[2]), ("caller", a[1]),
                        ("brief", a[2]), ("other", c[3]), ("return", a[6]), ("caller", a[8])])
    checks.work.shutdown()


if __name__ == "__main__":
    main()
