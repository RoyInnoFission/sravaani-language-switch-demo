"""Compare speaker pairs on short crops of public Kathbath clips. No voice data exported."""
from itertools import combinations
from pathlib import Path
import sys

import soundfile as sf
import numpy as np
from playback.speech_check import speaker_encoder, raw_speaker_embedding, single_thread_options
from playback.voice_fusion import VoiceEncoder, combine
from playback.segment_gate import SegmentGate


def main(directory, offset=16000):
    models = Path("models/speech-selection")
    ecapa = speaker_encoder(models)
    second = VoiceEncoder(models, single_thread_options())
    clips = []
    for path in sorted(directory.glob("*-*-f.wav")):
        samples, rate = sf.read(path, dtype="float32")
        assert rate == 16000 and samples.ndim == 1
        clips.append((path.stem.split("-")[1], samples[offset:]))
    for ms in (350, 450, 600, 800, 1000, 1500):
        probes = []
        for speaker, samples in clips:
            audio = samples[:16*ms]
            raw = raw_speaker_embedding(ecapa, audio)
            probes.append((speaker, combine(raw/np.linalg.norm(raw), second(audio), None)))
        pairs = np.array([(a == b, x.original @ y.original, x.joint @ y.joint, SegmentGate.agrees(x, y, ms*16))
                          for (a, x), (b, y) in combinations(probes, 2)])
        same, raw, joint, candidate = pairs.T
        print(ms, "ms", flush=True)
        for group in (1, 0):
            mask = same == group
            print("same" if group else "different", sum(mask),
                  "raw >= .20 / .10, joint >= .43, combined .20 / .10, candidate",
                  [int(sum(mask & rule)) for rule in (raw >= .20, raw >= .10, joint >= .43,
                                                      (joint >= .43) & (raw >= .20),
                                                      (joint >= .43) & (raw >= .10), candidate > 0)])


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 16000)
