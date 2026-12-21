"""Replay known single-speaker clips through a confirmed microphone gate."""
from collections import Counter
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.caller_calibration import samples
from benchmarks.target_panel import words, errors, read
from playback.speech_check import CallerIdentity, SpeakerGuard, SpeechChecks
from playback.turn_routing import TurnModel


def main():
    os.environ.update(SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION="wideband",
                      SRAVAANI_ADAPTIVE_CALLER="on", SRAVAANI_SEGMENT_GATE="on")
    threadpool_limits(limits=1, user_api="blas")
    model = TurnModel()
    checks = SpeechChecks(Path("models/speech-selection"))
    corpus = samples("32005", {"Linda", "Sarah"})
    for key in ("647", "384", "725", "834"):
        corpus[key] = [(read(p), "") for p in sorted(Path(".local-demo/multispeaker-holdout").glob(f"*-{key}-*.wav"))]
    for who, other in (("Linda", "Sarah"), ("Sarah", "Linda"), ("647", "834"), ("384", "725")):
        def anchor(x):
            return checks.inspect_guard(x[:24000].tobytes())[0]
        a, b = [anchor(x) for x, _ in corpus[who][:2]]
        stats = Counter()
        for speaker, rows in [(who, corpus[who][2:]), (other, corpus[other][:3])]:
            for x, ref in rows:
                identity = CallerIdentity(isolate_caller=False)
                identity.reference, identity.confirmation = a, b
                identity.anchor_lengths = tuple(min(len(u), 24000) for u, _ in corpus[who][:2])
                gate = SpeakerGuard(checks, identity).gate
                x = np.pad(x, (3200, 16000))
                chunks = []
                start = perf_counter()
                for offset in range(0, len(x), 2560):
                    chunks.append(gate.feed(x[offset:offset+2560].tobytes(), model.speech_regions, 1, False))
                chunks.append(gate.feed(b"", model.speech_regions, 1, True))
                if os.getenv("REPORT_SPANS"):
                    print(who, speaker, len(x)//16, [(b-a)//16 for a,b,*_ in gate.matches],
                          [((b-a)//16, why) for a,b,why in getattr(gate, "filtered", ())], flush=True)
                y = np.frombuffer(b"".join(chunks), "<i2")
                assert len(y) == len(x)
                if speaker != who:
                    stats["other"] += 1
                    stats["other_pass"] += int(np.any(y))
                    continue
                stats["ms"] += round((perf_counter()-start)*1000)
                stats["clips"] += 1
                stats["active_ms"] += int(np.count_nonzero(abs(x.astype(float))>100)//16)
                stats["kept_ms"] += int(np.count_nonzero(abs(y.astype(float))>100)//16)
                gold = words(ref)
                if gold:
                    hyp = words(model.asr.transcribe(y.tobytes(), "mixed")) if np.any(y) else []
                    stats["words"] += len(gold)
                    stats["errors"] += errors(gold, hyp)
        print(who, dict(stats), flush=True)


if __name__ == "__main__":
    main()
