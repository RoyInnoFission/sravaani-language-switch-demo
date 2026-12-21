"""Pinned SpeechBrain three-speaker ONNX exports, mono 16 kHz in and out."""
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor, wait
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly


PROBES = ThreadPoolExecutor(max_workers=3, thread_name_prefix="separated-voice")
DIGESTS = {
    "libri3mix-int8": "71925740d9088a00b6be729ca8c2d84a02f4e5eeef3975d6f7c39a02fb4407fb",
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
        options.intra_op_num_threads = min(4, os.cpu_count() or 1) if name.endswith('-int8') else 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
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
    fast = Path(__file__).resolve().parents[1]/".local-demo/libri3mix-int8.onnx"
    return Separator("libri3mix-int8" if fast.is_file() else "libri3mix")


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


def corroborated(scores, extra):
    # The same output must win independently against both sets of evidence.
    scores, extra = np.asarray(scores), np.asarray(extra)
    if (scores.shape != (3, 2) or extra.ndim != 2 or extra.shape[0] != 3 or not extra.size
            or not np.isfinite(scores).all() or not np.isfinite(extra).all()):
        return None
    means = np.mean(scores, axis=1)
    trusted = np.mean(extra, axis=1)
    runner, best = np.argsort(means)[-2:]
    if (min(scores[best]) >= .14 and means[best] >= .22 and means[best]-means[runner] >= .05
            and trusted[best] >= .32 and trusted[best] - max(np.delete(trusted, best)) >= .08):
        return int(best)
    return None


def isolate(checks, audio, anchors, examples=()):
    from playback.target_speaker import clean
    parts = separator().split(audio)
    # A single speaker often produces one dominant source plus two faint
    # artifacts. This fallback is only for a plausible three-way mixture.
    levels = np.std(parts.astype(np.float32), axis=1)
    if min(levels) < max(30., .20*max(levels)):
        return None
    # All three probes must finish before the bounded worker can be reused.
    futures = [PROBES.submit(checks.inspect_guard, part.tobytes()) for part in parts]
    wait(futures)
    probes = [f.result() for f in futures]
    scores = [[float(a.joint @ p[0].joint) for a in anchors] for p in probes]
    winner = select(scores)
    if winner is None and examples:
        extra = [[float(a.joint @ p[0].joint) for a in examples] for p in probes]
        winner = corroborated(scores, extra)
    if winner is None or not clean(probes[winner]):
        return None
    return parts[winner], probes[winner]
