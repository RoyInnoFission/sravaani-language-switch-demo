"""VAANI Malda Bengali validation, aggregate scores only. No speaker labels inferred."""
from collections import Counter
from io import BytesIO
from pathlib import Path
from time import perf_counter, process_time
import argparse
import json
import os
import unicodedata as ud
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly
from benchmarks.malda_download import ROOT, valid
from benchmarks.retry_replay import edits
from benchmarks.target_panel import errors
from playback.speech_check import CallerIdentity, SpeakerGuard, SpeechChecks
from playback.turn_routing import TurnModel, TurnStream


def tokens(text):
    return "".join(c if ud.category(c)[0] in "LMN" else " "
                   for c in ud.normalize("NFC", text.casefold())).split()


def rows(stride):
    low, high, count = 1e9, 0, 0
    for i in range(2):
        path = ROOT/f"{i}.parquet"
        if not valid(path, i):
            raise ValueError("Run python -m benchmarks.malda_download first")
        source = pq.ParquetFile(path)
        for batch in source.iter_batches(32, columns=["audio", "transcript", "language", "district"]):
            for row in batch.to_pylist():
                assert row["district"].lower() == "malda"
                if row["language"] != "Bengali":
                    continue
                stream = BytesIO(row["audio"]["bytes"])
                info = sf.info(stream)
                low, high = min(low, info.duration), max(high, info.duration)
                count += 1
                if (count-1) % stride:
                    continue
                stream.seek(0)
                audio, rate = sf.read(stream, dtype="float32", always_2d=True)
                audio = audio.mean(axis=1)
                if rate != 16000:
                    audio = resample_poly(audio, 16000, rate)
                gold = tokens(row["transcript"])
                if not gold:
                    raise ValueError(f"Empty reference at {count}")
                yield np.clip(np.rint(audio*32768), -32768, 32767).astype("<i2"), gold
    print("catalog", count, low, high, flush=True)


def hindi_rows(stride):
    root = Path(".local-demo/gold-eval-2026-12-18")
    cases = json.loads((root/"cases-slr104.json").read_text("utf8"))["cases"]
    for case in [row for row in cases if row["language"] == "hi"][::stride]:
        audio, rate = sf.read(root/case["audio"], dtype="int16")
        assert rate == 16000 and audio.ndim == 1
        yield audio, tokens(case["reference"])


def decode_stream(model, checks, audio, timings):
    guard = SpeakerGuard(checks, CallerIdentity(isolate_caller=False))
    stream = TurnStream(model, speaker_guard=guard, browser_preview=True)
    turns = []
    for start in range(0, len(audio), 2560):
        before = perf_counter()
        result = stream.feed(audio[start:start+2560].tobytes(), final=start+2560 >= len(audio))
        timings.append(1000*(perf_counter()-before))
        turns.extend(result["turns"])
    if os.getenv("REPORT_CASES") and getattr(guard.gate, "focus_error", None):
        print("opening held", guard.gate.focus_error, flush=True)
    return " ".join(t["transcript"] for t in turns)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stride", type=int, default=100)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--hindi", action="store_true", help="Separate SLR104 Hindi control")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("stride must be positive")
    os.environ.update(SRAVAANI_ADAPTIVE_CALLER="on", SRAVAANI_SEGMENT_GATE="on",
                      SRAVAANI_FIRST_REPLY="on", SRAVAANI_REQUIRE_CALLER_MATCH="on",
                      SRAVAANI_CALLER_FUSION="wideband", SRAVAANI_ATTRIBUTED_ASR="off",
                      SRAVAANI_CALLER_ISOLATION="off", SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on",
                      SRAVAANI_HI_FINAL="precision", SRAVAANI_EN_FINAL="whisper")
    if os.getenv("SRAVAANI_CALLER_FOCUS") == "on":
        from playback.speaker_tracks import networks
        networks()
    model = TurnModel()
    if args.stream and model.completion_model is None and os.getenv("SRAVAANI_SMART_TURN") != "off":
        raise RuntimeError("Missing Smart Turn checkpoint in streaming comparison")
    checks = SpeechChecks(Path("models/speech-selection"))
    total, times, packets = Counter(), [], []
    for audio, gold in (hindi_rows if args.hindi else rows)(args.stride):
        begin, cpu = perf_counter(), process_time()
        if args.stream:
            hyp = tokens(decode_stream(model, checks, audio, packets))
        else:
            hyp = tokens(model.asr.transcribe(audio.tobytes(), "hi" if args.hindi else "bn"))
        times.append(1000*(perf_counter()-begin))
        total["cpu_ms"] += round(1000*(process_time()-cpu))
        cost, deleted = edits(gold, hyp)
        if os.getenv("REPORT_CASES"):
            print("case", total["clips"], len(audio)//16, len(gold), cost, deleted, flush=True)
        total.update(clips=1, ms=len(audio)//16, words=len(gold), errors=cost, deleted=deleted,
                     chars=len("".join(gold)), char_errors=errors("".join(gold), "".join(hyp)),
                     blank=int(not hyp))
        if total["clips"] % 10 == 0:
            print("scored", total["clips"], flush=True)
    checks.work.shutdown()
    print(json.dumps(dict(total, rtf=sum(times)/total["ms"],
                          clip_ms=np.percentile(times, [50, 95, 99]).round().tolist(),
                          packet_ms=np.percentile(packets, [50, 95, 99]).round().tolist() if packets else [])))


if __name__ == "__main__":
    main()
