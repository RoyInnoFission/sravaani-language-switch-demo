"""Compare single-sample and pooled provisional decisions on disjoint phrases."""
import os
from pathlib import Path
from concurrent.futures import Future

from benchmarks.side_by_side import room, mix
from playback.speech_check import SpeechChecks, CallerIdentity, SpeakerGuard


def main():
    os.environ.update(SRAVAANI_ADAPTIVE_CALLER="on", SRAVAANI_SEGMENT_GATE="on",
                      SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION="wideband")
    checks = SpeechChecks(Path("models/speech-selection"))
    clips = {}
    for role, rows in enumerate(room()):
        for phrase, audio in enumerate(rows[:3]):
            spans = clips[role, phrase] = []
            for start in range(0, len(audio)-7999, 24000):
                x = audio[start:start+24000]
                spans.append((checks.inspect_guard(mix(x), enrolling=True), len(x)))
    counts = {True: [0, 0, 0], False: [0, 0, 0]}
    for (role, phrase), spans in clips.items():
        guard = SpeakerGuard(checks, CallerIdentity(isolate_caller=False))
        gate = guard.gate
        guard.turn = 2
        first = None
        for probe, size in spans:
            v, o, speech, *details = probe
            if first is None:
                if not gate.clean(o, speech, details) or speech < .6:
                    continue
                first = guard.identity.provisional = v
                guard.identity.anchor_lengths = (size, size)
            elif len(gate.opening_examples) < 3:
                job = Future()
                job.set_result(probe)
                gate.extra_job = (job, first, size)
                gate.collect_extra()
        if first is None:
            continue
        for (who, index), windows in clips.items():
            if index == phrase:
                continue
            for (v, o, speech, *details), size in windows:
                if not gate.clean(o, speech, details):
                    continue
                row = counts[who == role]
                row[0] += 1
                row[1] += int(gate.supports(first, v, min(size, guard.identity.anchor_lengths[0])))
                row[2] += int(gate.provisional_support(v, size))
    print("Eligible / single / pooled", counts)
    if counts[False][2] > counts[False][1]:
        raise SystemExit("Additional bystander accepted")


if __name__ == "__main__":
    main()
