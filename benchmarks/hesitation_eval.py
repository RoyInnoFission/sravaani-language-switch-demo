"""Replay annotated NOTSOFAR speech from the local evaluation folder. No downloads."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from playback.turn_routing import RATE, TurnModel, TurnStream

DATA = ROOT / ".local-demo/gold-eval-2026-12-18/notsofar"
SOUNDS = {"uh", "um", "ah", "hmm", "mmm"}
GAPS_MS = (2200, 2600, 3000)


def clip(path, row, start, end):
    pcm, rate = sf.read(path.parent / row["ct_wav_file_name"], start=int(start*RATE),
                        stop=int(end*RATE), dtype="int16")
    if rate != RATE or pcm.ndim != 1:
        raise ValueError("Expected a 16 kHz mono close-talk channel")
    return pcm


def cases(path):
    segments = json.loads(path.read_bytes())
    # Preserve the original timing between adjacent segments from the
    # same speaker. Exclude standalone backchannels like "mm-hmm".
    ordered = sorted(segments, key=lambda s: s["start_time"])
    for left, right in zip(ordered, ordered[1:]):
        a, b = left["word_timing"], right["word_timing"]
        if not a or not b or left["ct_wav_file_name"] != right["ct_wav_file_name"]:
            continue
        if a[-1][0] not in {"uh", "um"} or not .4 < b[0][1] - a[-1][2] < 4:
            continue
        start = a[-5:][0][1]
        audio = clip(path, left, start, b[:5][-1][2])
        yield "natural", audio, int(b[0][1]*RATE) - int(start*RATE)

    counts = Counter()
    for row in segments:
        words = row["word_timing"]
        for i, (word, start, end) in enumerate(words):
            if (len(words) == 1 and word in {"yes", "yeah", "no", "ok", "right", "sure"}
                    and .18 <= end-start < 1.2 and counts["reply"] < 8):
                counts["reply"] += 1
                yield "reply", clip(path, row, start, end), None
            if word not in SOUNDS or end-start < .22 or i+2 >= len(words):
                continue
            after = words[i+1:i+6]
            if after[0][1]-end > .6 or after[-1][2]-end > 3:
                continue
            tail = clip(path, row, after[0][1], after[-1][2])
            if len(tail) < 4*RATE//5:
                continue
            for kind in ("short", "phrase"):
                if counts[kind] == len(GAPS_MS) or (kind == "phrase" and i < 2):
                    continue
                first = start if kind == "short" else words[max(0, i-4)][1]
                prefix = clip(path, row, first, end)
                gap = np.zeros(GAPS_MS[counts[kind]] * RATE // 1000, dtype=np.int16)
                counts[kind] += 1
                yield kind, np.concatenate((prefix, gap, tail)), len(prefix)+len(gap)


def replay(model, audio, resume):
    stream = TurnStream(model, endpoint_context="faq")
    pcm = np.pad(audio, (2400, 72000))
    turns = []
    for start in range(0, len(pcm), 2560):
        packet = pcm[start:start+2560]
        result = stream.feed(packet.tobytes(), final=start+len(packet) == len(pcm))
        turns.extend(result["turns"])
        if start >= len(pcm)-72000 and not stream.open_turn:
            break
    if resume is None:
        if len(turns) != 1 or not turns[0].get("pause_policy"):
            return "unscored"
        return "over_3s" if turns[0]["pause_policy"]["wait_ms"] > 3000 else "within_3s"
    if len(turns) != 1:
        return "split" if turns else "missing"
    return "one_turn" if turns[0]["endpoint_s"]*RATE > resume+2400 else "early"


def evaluate(model, directory=DATA):
    results = defaultdict(Counter)
    for path in sorted(directory.glob("*/gt_transcription.json")):
        for kind, audio, resume in cases(path):
            results[kind][replay(model, audio, resume)] += 1
    if not results:
        raise FileNotFoundError(f"No local meeting transcripts in {directory}")
    return results


if __name__ == "__main__":
    os.environ.update(SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on", SRAVAANI_BENGALI_PRECISION="0",
                      SRAVAANI_VERIFY_ENGLISH="0", SRAVAANI_EN_FINAL="off", SRAVAANI_HI_FINAL="off")
    print(json.dumps(evaluate(TurnModel()), indent=2))
