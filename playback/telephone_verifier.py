"""Telephone-specific enrollment and short-probe scoring on frozen voice embeddings."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


def _unit(x):
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))


def _dot(x, y):
    return np.einsum('...i,...i->...', x, y)


@dataclass(frozen=True)
class Profile:
    vectors: tuple
    quality: np.ndarray

    def take(self, index):
        return Profile(tuple(v[index] for v in self.vectors), self.quality[index])


def profile(original, joint, weights):
    """Batch or single. All normalization statistics come from training calls."""
    x = joint - weights["center"]
    z = _unit(np.einsum('...i,ij->...j', x, weights["projection"]))
    spread = _dot(z, np.einsum('...i,ij->...j', z, weights["covariance"]))
    quality = np.stack([np.linalg.norm(x, axis=-1), np.sqrt(np.maximum(spread, 0.))], axis=-1)
    return Profile((original, joint[..., :192] / np.sqrt(.4), joint[..., 192:] / np.sqrt(.6),
                    z, _unit(z[..., :192]), _unit(z[..., 192:])), quality)


def pair(a, b):
    scores = np.stack([_dot(x, y) for x, y in zip(a.vectors, b.vectors, strict=True)], axis=-1)
    return np.concatenate([scores, (a.quality + b.quality) / 2, np.abs(a.quality - b.quality)], axis=-1)


def reply(left, right, probe, samples):
    a, b = pair(left, probe), pair(right, probe)
    anchors = pair(left, right)
    average = (a + b) / 2
    duration = np.expand_dims(np.log(np.clip(np.asarray(samples) / 16000., .44, 3.)), -1)
    # Account for correlated references and the larger variance of very short replies.
    consensus = average[..., :6] / np.sqrt(np.maximum(.5, 1. + anchors[..., :6]))
    return np.concatenate([average, np.abs(a[..., :6] - b[..., :6]), consensus,
                           anchors[..., :6], probe.quality, duration,
                           duration * average[..., :6]], axis=-1)


class TelephoneVerifier:
    def __init__(self, weights):
        for key, shape in {"center": (448,), "projection": (448, 448), "covariance": (448, 448),
                           "enroll": (11,), "reply": (38,), "limits": (3,)}.items():
            if weights[key].shape != shape or not np.isfinite(weights[key]).all():
                raise ValueError("Invalid telephone verifier parameter " + key)
        self.weights = weights
        self.enrollment_min, self.normal_min, self.brief_min = weights["limits"]

    def describe(self, v):
        if not getattr(v, "telephone", False):
            raise ValueError("Telephone verification requires both encoders")
        return profile(v.original, v.joint, self.weights)

    def enrollment_score(self, left, right):
        x = pair(self.describe(left), self.describe(right))
        w = self.weights["enroll"]
        return float(x @ w[:-1] + w[-1])

    def score(self, left, right, probe, samples):
        x = reply(self.describe(left), self.describe(right), self.describe(probe), samples)
        w = self.weights["reply"]
        return float(x @ w[:-1] + w[-1])

    def accepts(self, left, right, probe, samples):
        limit = self.brief_min if samples < 24000 else self.normal_min
        return self.score(left, right, probe, samples) >= limit


@lru_cache(maxsize=1)
def load_verifier(directory):
    with np.load(directory / "telephone_verifier.npz", allow_pickle=False) as archive:
        return TelephoneVerifier(dict(archive))
