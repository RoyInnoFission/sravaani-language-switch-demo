"""Replay local isolated-number WAVs through the 1.0 worker's transcribe function."""
import argparse
from collections import Counter
import json
from pathlib import Path
import wave

import numpy as np
from faster_whisper.vad import get_vad_model

from sravaani import SraVaani
from voicebot_worker import TurnModel, transcribe


def read(path):
    with wave.open(str(path)) as f:
        if (f.getframerate(), f.getsampwidth(), f.getnchannels()) != (16000, 2, 1):
            raise ValueError(f"Expected 16 kHz mono PCM16 in {path}")
        return f.readframes(f.getnframes())


def change_boundaries(pcm):
    """Match the 1.5 stress test's energy trim and 240/350 ms padding."""
    audio = np.frombuffer(pcm, "<i2")
    x = audio.astype("float32") / 32768
    frames = x[:len(x) // 160 * 160].reshape(-1, 160)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    active = np.flatnonzero(rms > max(.0015, rms.max() * .085))
    if len(active) < 2:
        return pcm
    start = max(0, active[0] * 160 - 1280)
    end = (active[-1] + 1) * 160 + 1280
    return np.pad(audio[start:end], (240 * 16, 350 * 16)).tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing 001.wav through 100.wav")
    parser.add_argument("--model", type=Path, default=Path("models/sravaani_onnx"))
    parser.add_argument("--language", choices=("bn", "hi", "en"), default="bn")
    parser.add_argument("--boundaries", action="store_true")
    parser.add_argument("--controls", type=Path, help="Directory of non-number WAVs, 0.1 to 3 seconds")
    args = parser.parse_args()

    # Only the speech detector and CTC model are needed for isolated numbers.
    class Replay:
        languages = ("bn", "hi", "en")
        speech_regions = TurnModel.speech_regions
        turn_vad = staticmethod(get_vad_model())
        asr = SraVaani(args.model)

    model = Replay()
    stats = Counter(correct=0, repeat=0, wrong=0)
    for expected in range(1, 101):
        pcm = read(args.folder / f"{expected:03}.wav")
        if args.boundaries:
            pcm = change_boundaries(pcm)
        value = transcribe(model, pcm, args.language, "number")["value"]
        stats["repeat" if value is None else "correct" if value == expected else "wrong"] += 1
        if value != expected:
            print(json.dumps(dict(expected=expected, value=value)), flush=True)
    if args.controls:
        for path in sorted(args.controls.glob("*.wav")):
            value = transcribe(model, read(path), args.language, "number")["value"]
            stats["controls"] += 1
            stats["false_accepts"] += int(value is not None)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
