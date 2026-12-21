"""Paired NOTSOFAR replay. One injected admission failure per clip in busy mode."""
from collections import Counter
import os
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
from threadpoolctl import threadpool_limits
from benchmarks.caller_calibration import samples
from benchmarks.target_panel import words, errors
from playback.speech_check import CallerIdentity, SpeakerGuard, SpeechChecks
from playback.turn_routing import TurnModel


def edits(ref, hyp):
    # Among minimum-cost alignments prefer fewer deletions.
    row = [(i, 0) for i in range(len(hyp)+1)]
    for i, x in enumerate(ref, 1):
        prev, row = row, [(i, i)]
        for j, y in enumerate(hyp, 1):
            a, b, c = prev[j-1], prev[j], row[-1]
            row.append(min((a[0]+(x != y), a[1]), (b[0]+1, b[1]+1), (c[0]+1, c[1])))
    return row[-1]


class Checks(SpeechChecks):
    busy = False

    def inspect_async(self, *args, **kwargs):
        if self.busy:
            self.busy = False
            return None
        return super().inspect_async(*args, **kwargs)


def main():
    os.environ.update(SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION="wideband",
                      SRAVAANI_ADAPTIVE_CALLER="on", SRAVAANI_SEGMENT_GATE="on")
    threadpool_limits(limits=1, user_api="blas")
    model = TurnModel()
    checks = Checks(Path("models/speech-selection"))
    corpus = samples("32005", {"Linda", "Sarah"})
    for mode in ("busy", "normal"):
        counts, timings = Counter(), []
        for who, rows in corpus.items():
            anchors = [x[:24000] for x, _ in rows[:2]]
            a, b = [checks.inspect_guard(x.tobytes())[0] for x in anchors]
            for speaker, clips in corpus.items():
                for audio, text in clips[2:]:
                    target = who == speaker
                    identity = CallerIdentity(isolate_caller=False)
                    identity.reference, identity.confirmation = a, b
                    identity.anchor_lengths = tuple(map(len, anchors))
                    gate = SpeakerGuard(checks, identity).gate
                    x = np.pad(audio, (3200, 16000))
                    checks.busy = mode == "busy"
                    start, cpu = perf_counter(), process_time()
                    packets = []
                    for i in range(0, len(x), 2560):
                        packets.append(gate.feed(x[i:i+2560].tobytes(), model.speech_regions, 1, False))
                    packets.append(gate.feed(b"", model.speech_regions, 1, True))
                    timings.append((perf_counter()-start)*1000)
                    counts["cpu_ms"] += round(1000*(process_time()-cpu))
                    counts["input_ms"] += len(x)//16
                    y = np.frombuffer(b"".join(packets), "<i2")
                    assert len(y) == len(x)
                    counts["timeouts"] += sum(r == "timeout" for _, _, r in gate.filtered)
                    counts["targets" if target else "others"] += 1
                    if not target:
                        counts["other_pass"] += int(np.any(y))
                        continue
                    counts["missed"] += int(not np.any(y))
                    gold = words(text)
                    hyp = words(model.asr.transcribe(y.tobytes(), "mixed")) if np.any(y) else []
                    cost, deleted = edits(gold, hyp)
                    counts.update(words=len(gold), errors=cost, deleted=deleted,
                                  chars=len("".join(gold)), char_errors=errors("".join(gold), "".join(hyp)))
                    if len(gold) in (1, 2):
                        counts.update(short=1, exact=int(gold == hyp))
        print(mode, dict(counts), "gate_ms", np.percentile(timings, [50, 95, 99]).round(),
              "gate_rtf", round(sum(timings)/counts["input_ms"], 3), flush=True)


if __name__ == "__main__":
    main()
