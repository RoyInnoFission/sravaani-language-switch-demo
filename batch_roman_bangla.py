"""Resume Bengali-only transcription of numbered caller clips without language detection."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from sravaani import SraVaani
from playback.roman_bangla import roman_bangla
from playback.doctor_names import doctor_text


def select_clips(source, limit=1000, seed=20261011):
    folders = sorted(p for p in source.iterdir() if p.is_dir())
    random.Random(seed).shuffle(folders)
    selected = []
    eligible = 0
    for folder_number, folder in enumerate(folders, 1):
        parts = {}
        for path in sorted(folder.iterdir()):
            match = re.search(r"__clip_0*([23])\.wav$", path.name, re.I)
            if path.is_file() and match:
                part = int(match[1])
                if part in parts:
                    raise ValueError(f"Multiple files for part {part} in {folder}")
                parts[part] = path
        eligible += len(parts)
        # Keep available second/third parts together, even if that exceeds the cap by one.
        if limit and len(selected) >= limit:
            continue
        call = f"call-{folder_number:04d}"
        for part, path in sorted(parts.items()):
            selected.append(dict(id=f"{call}-part-{part:02d}", call=call, part=part,
                                 source=str(path.resolve())))
    return selected, dict(folders=len(folders), eligible_clips=eligible)


def transcribe_clip(model, path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Empty or nonfinite audio")
    duration = len(audio) / rate
    divisor = math.gcd(rate, 16000)
    mono = resample_poly(audio.mean(axis=1), 16000 // divisor, rate // divisor)
    pcm = np.clip(np.rint(mono * 32768), -32768, 32767).astype("<i2")
    texts = []
    start = 0
    while start < len(pcm):
        end = min(start + 20 * 16000, len(pcm))
        if end < len(pcm):
            # End long chunks at the quietest 100 ms in their last two seconds.
            candidates = range(end - 32000, end, 1600)
            end = min(candidates, key=lambda i: np.mean(pcm[i:i+1600].astype(float) ** 2)) + 800
        texts.append(model.transcribe(pcm[start:end].tobytes(), "bn"))
        start = end
    text = " ".join(t.strip() for t in texts if t.strip())
    names = doctor_text(text)
    text = names["text"]
    return dict(duration_s=round(duration, 3), bangla=text, raw_bangla=names["raw_text"],
                doctor_matches=names["doctor_matches"], name_corrections=names["name_corrections"],
                roman_bangla=roman_bangla(text) or "", status="ok" if text else "empty",
                chunks=len(texts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=1000, help="0 selects all eligible parts")
    parser.add_argument("--seed", type=int, default=20261011)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).parent / "models/sravaani_onnx")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.limit < 0 or args.threads < 1:
        parser.error("Limit must be nonnegative and threads must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    config = dict(source=str(args.source.resolve()), limit=args.limit, seed=args.seed,
                  model_dir=str(args.model_dir.resolve()), threads=args.threads,
                  mode="bengali-only-roman-v2")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf8"))
        if manifest["config"] != config:
            raise ValueError("Existing output has different settings. Use another output folder.")
    else:
        clips, counts = select_clips(args.source, args.limit, args.seed)
        for clip in clips:
            clip["sha256"] = hashlib.sha256(Path(clip["source"]).read_bytes()).hexdigest()
        manifest = dict(config=config, clips=clips, **counts)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("clips", "config")}))
    print(f"Selected {len(manifest['clips'])} clips", flush=True)
    if args.plan_only:
        return
    # Exclusive lock prevents two processes from appending competing results.
    lock = args.output / "running.lock"
    with lock.open("x") as handle:
        handle.write(str(os.getpid()))
    try:
        results = args.output / "results.jsonl"
        # Discard only an interrupted final write, keeping every complete checkpoint.
        if results.exists():
            data = results.read_bytes()
            if data and not data.endswith(b"\n"):
                results.write_bytes(data[:data.rfind(b"\n") + 1])
        done = {json.loads(line)["id"] for line in results.read_text(encoding="utf8").splitlines()} if results.exists() else set()
        pending = [c for c in manifest["clips"] if c["id"] not in done]
        if not pending:
            print("All selected clips already completed.")
            return
        print("Loading Bengali ASR. Language classification is disabled.", flush=True)
        model = SraVaani(args.model_dir, threads=args.threads, streaming=True)
        audio_dir = args.output / "audio"
        audio_dir.mkdir(exist_ok=True)
        with results.open("a", encoding="utf8") as handle:
            for number, clip in enumerate(pending, len(done) + 1):
                started = time.perf_counter()
                row = {k: clip[k] for k in ("id", "call", "part", "sha256")}
                try:
                    path = Path(clip["source"])
                    if hashlib.sha256(path.read_bytes()).hexdigest() != clip["sha256"]:
                        raise ValueError("Source changed since selection")
                    dest = audio_dir / (clip["id"] + ".wav")
                    shutil.copyfile(path, dest)
                    row["audio"] = "audio/" + dest.name
                    row.update(transcribe_clip(model, path))
                except Exception as error:
                    row.update(status="error", error=str(error), bangla="", roman_bangla="")
                row["processing_s"] = round(time.perf_counter() - started, 3)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                print(f"[{number}/{len(manifest['clips'])}] {row['id']} {row['status']} {row['processing_s']}s", flush=True)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
