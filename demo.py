"""Transcribe 16 kHz mono WAV recordings with mid-call Hindi/Bengali switching."""
import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from detector import Change, RATE, WhisperLanguageID, route


def read_pcm(audio, frames):
    samples = audio.read(frames, dtype="float32")
    return np.rint(np.clip(samples * 32768, -32768, 32767)).astype("<i2").tobytes()


def collect(path, language, lid):
    events = []
    with sf.SoundFile(path) as audio:
        if audio.samplerate != RATE or audio.channels != 1:
            raise ValueError(f"{path} must be 16 kHz mono WAV")
        def chunks():
            while block := read_pcm(audio, 16000):
                yield block
        for event in route(chunks(), lid, language):
            if isinstance(event, Change):
                events.append({"type": "switch", "from": event.previous, "to": event.language,
                               "boundary_s": event.boundary / RATE, "confirmed_at_s": event.confirmed_at / RATE})
            else:
                events.append({"type": "span", "language": event.language, "start_s": event.start / RATE,
                               "end_s": event.end / RATE, "unconfirmed_change": event.unconfirmed})
    return events


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", nargs=2, action="append", metavar=("START_LANGUAGE", "WAV"), required=True)
    cli.add_argument("--lid-model", type=Path, help="Optional comparison with a local multilingual Whisper detector")
    cli.add_argument("--asr-model", default=Path("models/sravaani_onnx"), type=Path)
    cli.add_argument("--json", type=Path, help="Save full timestamped results")
    args = cli.parse_args()
    if any(lang not in {"hi", "bn"} for lang, _ in args.input):
        cli.error("Starting language must be hi or bn")
    if args.lid_model and not args.lid_model.is_dir():
        cli.error("Supply a local multilingual language identification model directory")
    required = ("tokenizer.model", "encoder-sravaani.onnx", "ctc-sravaani.onnx")
    if any(not (args.asr_model / name).is_file() for name in required):
        cli.error("The SraVaani ONNX export directory must contain " + ", ".join(required))
    from sravaani import SraVaani, SraVaaniLanguageID
    asr = None
    if args.lid_model:
        lid = WhisperLanguageID(str(args.lid_model))
    else:
        print("Loading SraVaani 1.0 ONNX on CPU", file=sys.stderr, flush=True)
        asr = SraVaani(args.asr_model)
        lid = SraVaaniLanguageID(asr)
    results = []
    for lang, name in args.input:
        print(f"Detecting languages in {name}", file=sys.stderr, flush=True)
        info = sf.info(name)
        results.append({"file": name, "initial_language": lang, "duration_s": info.frames / info.samplerate,
                        "events": collect(name, lang, lid)})
    del lid
    gc.collect()
    if asr is None:
        asr = SraVaani(args.asr_model)
    for case in results:
        print(f"\n{case['file']}", flush=True)
        with sf.SoundFile(case["file"]) as audio:
            for event in case["events"]:
                if event["type"] == "switch":
                    print(f"  switch {event['from']} -> {event['to']} at {event['boundary_s']:.3f}s"
                          f" (confirmed at {event['confirmed_at_s']:.3f}s)", flush=True)
                    continue
                start, end = (round(event[k] * RATE) for k in ("start_s", "end_s"))
                audio.seek(start)
                pcm = read_pcm(audio, end - start)
                lang = event["language"]
                event["text"] = asr.transcribe(pcm, lang) if lang in {"hi", "bn"} else None
                warning = " [possible unconfirmed switch]" if event["unconfirmed_change"] else ""
                print(f"  {start/RATE:.3f}–{end/RATE:.3f}s {lang}{warning}  "
                      f"{event['text'] or '[no transcript]'}", flush=True)
    if args.json:
        backend = "Whisper language ID" if args.lid_model else "SraVaani native CTC script vote"
        args.json.write_text(json.dumps({"asr": "SraVaani 1.0 ONNX CTC", "detector": backend, "recordings": results},
                                        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
