"""Measure microphone decisions after two clean enrollment clips."""
from collections import Counter
import os
from pathlib import Path
from time import perf_counter
from threadpoolctl import threadpool_limits
from benchmarks.caller_calibration import samples
from benchmarks.target_panel import read
from playback.speech_check import CallerIdentity, SpeakerGuard, SpeechChecks


def main():
    os.environ.update(SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION="wideband",
                      SRAVAANI_ADAPTIVE_CALLER="on", SRAVAANI_SEGMENT_GATE="on")
    threadpool_limits(limits=1, user_api="blas")
    checks = SpeechChecks(Path("models/speech-selection"))
    corpus = samples("32005", {"Linda", "Sarah"})
    for key in ("647", "384", "725", "834"):
        corpus[key] = [(read(p), "") for p in sorted(Path(".local-demo/multispeaker-holdout").glob(f"*-{key}-*.wav"))]
    gates = {}
    for who, rows in corpus.items():
        identity = CallerIdentity(isolate_caller=False)
        identity.reference, identity.confirmation = [checks.inspect_guard(x[:24000].tobytes())[0] for x, _ in rows[:2]]
        identity.anchor_lengths = tuple(min(len(x), 24000) for x, _ in rows[:2])
        gates[who] = SpeakerGuard(checks, identity).gate
    counts = Counter()
    elapsed = 0.
    for who, rows in corpus.items():
        for x, _ in rows[2:]:
            for i in range(0, len(x)-7999, 16000):
                audio = x[i:i+16000]
                v, overlap, voice, *details = checks.inspect_guard(audio.tobytes())
                for target, gate in gates.items():
                    gate.cursor += 32000
                    start = perf_counter()
                    ok, reason = gate.evaluate(v, len(audio), gate.clean(overlap, voice, details), voice)
                    elapsed += perf_counter()-start
                    if os.getenv("REPORT_SPANS") and (ok != (target == who) or reason == "pooled_match"):
                        identity = gate.guard.identity
                        print(who, target, reason, round(voice, 2),
                              [(round(float(a.original @ v.original), 2), round(float(a.joint @ v.joint), 2))
                               for a in (identity.reference, identity.confirmation)])
                    counts[("caller" if target == who else "other", reason)] += 1
    print(counts, "decision ms", round(1000*elapsed/sum(counts.values()), 3))


if __name__ == "__main__":
    main()
