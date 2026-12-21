"""Compare two-fragment enrollment against a separate public opening clip."""
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

from playback.segment_gate import SegmentGate
from playback.speech_check import raw_speaker_embedding, single_thread_options, speaker_encoder
from playback.voice_fusion import VoiceEncoder, combine


def main(directory):
    root = Path("models/speech-selection")
    primary = speaker_encoder(root)
    secondary = VoiceEncoder(root, single_thread_options())

    def encode(x):
        raw = raw_speaker_embedding(primary, x)
        return combine(raw / np.linalg.norm(raw), secondary(x), None)

    clips = []
    for path in sorted(directory.glob("*-*-f.wav")):
        x, rate = sf.read(path, dtype="float32")
        assert rate == 16000 and x.ndim == 1
        x = x[8000:]
        if len(x) >= 45056:
            clips.append((path.stem.split("-")[1], encode(x[:16000]),
                          [(encode(x[:25600]), 25600), (encode(x[25600:45056]), 19456)]))
    rows = []
    for i, (speaker, anchor, _) in enumerate(clips):
        for j, (other, _, probes) in enumerate(clips):
            if i == j:
                continue
            old = all(SegmentGate.agrees(anchor, p, min(16000, n)) for p, n in probes)
            scores = [float(anchor.joint @ p.joint) for p, n in probes]
            new = SegmentGate.consensus(anchor, 16000, probes)
            rows.append((speaker == other, old, new, min(scores), np.mean(scores)))
    rows = np.array(rows)
    for same in (True, False):
        sample = rows[rows[:, 0] == same]
        print("same" if same else "different", len(sample), "old/new", sample[:, 1:3].sum(0),
              "joint min/mean percentiles", np.round(np.percentile(sample[:, 3:], [10, 50, 90, 100], axis=0), 3))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
