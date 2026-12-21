"""Pinned SpeechBrain three-speaker ONNX exports, mono 16 kHz in and out."""
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly


DIGESTS = {
    "wsj03mix": "e1429a49fa117c86519f36834d4fded26e09b79c3a9ec9f33802da83b884e10f",
    "libri3mix": "65b7690b243b66c8b60bde174f6f821c7008fec41570d2287e1fe2b43a16975e",
}


class Separator:
    def __init__(self, name):
        path = Path(__file__).resolve().parents[1]/".local-demo"/(name+".onnx")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != DIGESTS[name]:
                raise ValueError("Invalid separation graph")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.net = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def split(self, audio):
        x = resample_poly(audio.astype(np.float32)/32768, 1, 2)
        x = np.pad(x, (0, (-len(x)) % 8))
        out = self.net.run(None, {self.net.get_inputs()[0].name: x[None]})[0][0]
        if out.shape == (len(x), 3):
            out = out.T
        if out.shape != (3, len(x)) or not np.isfinite(out).all():
            raise ValueError(f"Invalid separator result {out.shape}")
        y = resample_poly(out, 2, 1, axis=1)[:, :len(audio)]
        # These exports have arbitrary gain. Preserve waveform shape and
        # relative energy between outputs without clipping or boosting quiet input.
        gain = min(1., .9/max(1e-8, float(np.max(np.abs(y)))),
                   float(np.std(audio))/32768/max(1e-8, float(np.std(y))))
        return np.clip(y*(32768*gain), -32768, 32767).astype("<i2")


@lru_cache(maxsize=1)
def separator():
    return Separator("libri3mix")


def select(scores):
    """Require support from each caller anchor and a clear runner-up gap."""
    scores = np.asarray(scores)
    if scores.shape != (3, 2) or not np.isfinite(scores).all():
        return None
    means = scores.mean(axis=1)
    runner, best = np.argsort(means)[-2:]
    if min(scores[best]) < .23 or means[best] < .30 or means[best]-means[runner] < .06:
        return None
    return int(best)


def isolate(checks, audio, anchors):
    from playback.target_speaker import clean
    parts = separator().split(audio)
    # A single speaker often produces one dominant source plus two faint
    # artifacts. This fallback is only for a plausible three-way mixture.
    levels = np.std(parts.astype(np.float32), axis=1)
    if min(levels) < max(30., .20*max(levels)):
        return None
    probes = [checks.inspect_guard(part.tobytes()) for part in parts]
    winner = select([[float(a.joint @ p[0].joint) for a in anchors] for p in probes])
    if winner is None or not clean(probes[winner]):
        return None
    return parts[winner], probes[winner]
