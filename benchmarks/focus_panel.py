"""Time-aligned caller and distractor probes. Only print aggregate counts and timings."""
import os
from pathlib import Path
from collections import Counter
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from benchmarks.caller_calibration import samples
from benchmarks.target_panel import words
from benchmarks.retry_replay import edits
from playback.speech_check import CallerIdentity, SpeakerGuard, SpeechChecks
from playback.turn_routing import TurnModel


def panel():
    groups = samples("32005", {"Linda", "Sarah"})
    groups.update(samples("32183", {"John"}))
    return list(groups.values())


def configure():
    os.environ.update(SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION="wideband",
                      SRAVAANI_ADAPTIVE_CALLER="on", SRAVAANI_SEGMENT_GATE="on",
                      SRAVAANI_FIRST_REPLY="on", SRAVAANI_ATTRIBUTED_ASR="off")
    threadpool_limits(limits=1, user_api="blas")


def play(gate, model, x, turn, final=True):
    out = []
    for off in range(0, len(x), 2560):
        out.append(gate.feed(x[off:off+2560].tobytes(), model.speech_regions, turn, False))
    if final:
        out.append(gate.feed(b"", model.speech_regions, turn, True))
    return np.frombuffer(b"".join(out), "<i2")


def main():
    configure()
    model = TurnModel()
    checks = SpeechChecks(Path("models/speech-selection"))
    groups = panel()
    stats = Counter()
    for role, rows in enumerate(groups):
        identity = CallerIdentity(isolate_caller=False)
        anchors = [x[:24000] for x, _ in rows[:2]]
        identity.reference, identity.confirmation = [checks.inspect_guard(x.tobytes())[0] for x in anchors]
        identity.anchor_lengths = tuple(map(len, anchors))
        for i, probes in enumerate(groups):
            for x, gold in probes[2:]:
                guard = SpeakerGuard(checks, identity)
                guard.turn = 1
                gate = guard.gate
                padded = np.pad(x, (3200, 16000))
                start = perf_counter()
                y = play(gate, model, padded, 1)
                assert y.size == padded.size
                stats["gate_ms"] += round((perf_counter()-start)*1000)
                hits = [e for _, _, e, _ in gate.matches]
                result = gate.decision(hits, bool(np.any(y)))
                if role != i:
                    stats.update(others=1, other_pass=int(bool(np.any(y))),
                                 other_authorized=int(result["voice_match"]))
                    continue
                ref = words(gold)
                hyp = words(model.asr.transcribe(y.tobytes(), "mixed")) if np.any(y) and result["accepted"] else []
                cost, deleted = edits(ref, hyp)
                stats.update(target=1, words=len(ref), errors=cost, deleted=deleted,
                             first=int(bool(ref and hyp and ref[0]==hyp[0])), lexical=int(bool(ref)),
                             lost=int(bool(ref and not hyp)))
                if ref and not hyp:
                    print("dropped", role, len(x)//16, [s[2] for s in gate.filtered], flush=True)
        print(role, dict(stats), flush=True)
    checks.work.shutdown()


if __name__ == "__main__":
    main()
