"""Synthetic time-aligned NOTSOFAR scenario checks. No text or voiceprints logged."""
from pathlib import Path
import os
from time import perf_counter
import numpy as np
from scipy.signal import resample_poly
from benchmarks.caller_calibration import samples
from benchmarks.retry_replay import edits
from benchmarks.target_panel import words
from playback.speech_check import CallerIdentity, SpeakerGuard, SpeechChecks
from playback.turn_routing import TurnStream, TurnModel
from voicebot_worker import verified_output


def mix(*signals):
    result = np.zeros(max(map(len, signals)))
    for signal in signals:
        result[:len(signal)] += signal
    return np.clip(result, -32768, 32767).astype("<i2")


def cases(a, b, c):
    x, gold = a[2]
    y, z = b[4][0], c[4][0]
    yield "solo", x, gold
    yield "brief", *a[8]
    yield "long", *a[3]
    yield "quiet", mix(.2*x), gold
    yield "loud", mix(2*x), gold
    yield "fast", mix(resample_poly(x.astype(float), 4, 5)), gold
    yield "room", mix(x, np.pad(.35*x, (1000, 0)), np.pad(.2*x, (1700, 0))), gold
    yield "noise", mix(x, np.random.default_rng(8).normal(0, 150, len(x))), gold
    yield "echo", mix(x, np.pad(.45*x, (3200, 0))), gold
    yield "other1", y, ""
    yield "other2", z, ""
    yield "return", *a[6]
    yield "overlap2", mix(x, y), gold
    yield "overlap3", mix(x, y, z), gold
    yield "louder_other", mix(x, 2*y), gold
    yield "background_first", y, ""
    yield "cold_overlap", mix(x, y, z), gold


def main():
    os.environ.update(SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION="wideband",
                      SRAVAANI_ADAPTIVE_CALLER="on", SRAVAANI_SEGMENT_GATE="on",
                      SRAVAANI_FIRST_REPLY="on", SRAVAANI_CALLER_ISOLATION="off",
                      SRAVAANI_SEPFORMER="on", SRAVAANI_EN_FINAL="whisper",
                      SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on")
    corpus = samples("32005", {"Linda", "Sarah"})
    corpus.update(samples("32183", {"John"}))
    a, b, c = [corpus[name] for name in ("Linda", "Sarah", "John")]
    checks = SpeechChecks(Path("models/speech-selection"))
    model = TurnModel()
    anchors = [checks.inspect_guard(x[:24000].tobytes())[0] for x, _ in a[:2]]
    print("case ms words errors deletions visible preview verified early drain_ms gate_ms", flush=True)
    for label, audio, gold in cases(a, b, c):
        if os.getenv("CASE") and label not in os.environ["CASE"].split(","):
            continue
        who = CallerIdentity(isolate_caller=False)
        if label not in {"background_first", "cold_overlap"}:
            who.reference, who.confirmation = anchors
            who.anchor_lengths = tuple(min(len(x), 24000) for x, _ in a[:2])
        guard = SpeakerGuard(checks, who)
        admitted = []
        consume = guard.gate.consume

        def measure(length, output, keep=False):
            if keep:
                admitted.append((guard.gate.cursor, guard.gate.cursor+length))
            consume(length, output, keep)

        guard.gate.consume = measure
        stream = TurnStream(model, speaker_guard=guard, browser_preview=True)
        visible, verified, preview, early = [], [], False, False
        after_end = None
        signal = np.pad(audio, (0, 24000))
        for offset in range(0, len(signal), 2560):
            if after_end is None and offset+2560 >= len(audio):
                after_end = perf_counter()
            result = stream.feed(signal[offset:offset+2560].tobytes(), final=offset+2560 >= len(signal))
            preview |= bool((result.get("live_preview") or {}).get("text"))
            visible.extend(t["transcript"] for t in result["turns"])
            verified.extend(t["transcript"] for t in verified_output(result)["turns"])
            early |= any(t["endpoint_s"] < len(audio)/16000-.15 for t in result["turns"])
        ref, hyp = words(gold), words(" ".join(visible))
        # Count VAD/gate acceptance over annotated clip support, not waveform energy.
        passed = sum(max(0, min(right, len(audio))-left)
                     for left, right in admitted) if label not in {"background_first", "cold_overlap"} else -16
        print(label, len(audio)//16, len(ref), *edits(ref, hyp), int(bool(hyp)), int(preview),
              int(bool(words(" ".join(verified)))), int(early),
              round((perf_counter()-after_end)*1000), passed//16, flush=True)
        if os.getenv("DETAIL"):
            print("gate", list(guard.gate.filtered), guard.gate.latest_comparison, flush=True)
    checks.work.shutdown()


if __name__ == "__main__":
    main()
