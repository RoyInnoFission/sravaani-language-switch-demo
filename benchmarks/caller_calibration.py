"""Small disjoint-speaker score audit using public NOTSOFAR close-talk audio."""
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf
from playback.speech_check import Models
from playback.voice_fusion import combine


ROOT = Path(".local-demo/gold-eval-2026-12-18/notsofar")


def samples(meeting, people, limit=12):
    base = ROOT / ("MTG_" + meeting)
    rows = json.loads((base / "gt_transcription.json").read_text("utf8"))
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["start_time"]):
        who = row["speaker_id"]
        a, b = row["start_time"], row["end_time"]
        if who not in people or b-a < .45 or len(groups[who]) >= limit:
            continue
        if any(r["speaker_id"] != who and r["start_time"] < b and r["end_time"] > a for r in rows):
            continue
        audio, rate = sf.read(base / row["ct_wav_file_name"], start=int(a*16000),
                              stop=int(b*16000), dtype="int16")
        assert rate == 16000 and audio.ndim == 1
        groups[who].append((audio, row["text"]))
    return groups


def pairs(model, groups, phone):
    bank = {}
    for person, clips in groups.items():
        bank[person] = []
        for x, _ in clips:
            audio = x[:24000].astype(np.float32)/32768
            if phone:
                audio = sosfilt(butter(5, [300, 3400], fs=16000, btype="bandpass", output="sos"), audio).astype(np.float32)
            bank[person].append(combine(model.embed(audio, None), model.secondary(audio), model.center))
    for person, vectors in bank.items():
        for v in vectors[2:]:
            for other, anchors in bank.items():
                for a in anchors[:2]:
                    yield (person == other, float(a.original @ v.original),
                           float(a.joint[192:] @ v.joint[192:])/.6, float(a.joint @ v.joint))


def main():
    train = samples("32003", {"Rachel", "Ron"})
    test = samples("32005", {"Linda", "Sarah"})
    test.update(samples("32183", {"John"}))
    assert not set(train).intersection(test)
    print("clips", [list(map(len, g.values())) for g in [train, test]])
    for profile in ("wideband", "trained"):
        os.environ.update(SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION=profile)
        model = Models(Path("models/speech-selection"))
        dev, held = [np.array(list(pairs(model, g, profile == "trained"))) for g in [train, test]]
        for idx, label in enumerate(["raw", "secondary", "fusion"], 1):
            # Pick the lowest grid point with <= 1% development impostor matches.
            threshold = next(t/100 for t in range(101) if np.mean(dev[dev[:,0]==0,idx] >= t/100) <= .01)
            print(profile, label, threshold, flush=True)
            for data in (dev, held):
                for same in (1, 0):
                    scores = data[data[:,0]==same,idx]
                    print("genuine" if same else "other", int((scores>=threshold).sum()), len(scores))


if __name__ == "__main__":
    main()
