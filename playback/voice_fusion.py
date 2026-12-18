"""Optional second, independent speaker encoder for strict caller filtering.

WeSpeaker ResNet34-LM, CC BY 4.0, Wang et al.
https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM
"""
from dataclasses import dataclass
import numpy as np
import onnxruntime as ort


def _filters():
    # Kaldi mel triangles, excluding Nyquist.
    mel = 1127 * np.log1p(np.arange(256) * (16000 / 512 / 700))
    edges = np.linspace(1127 * np.log1p(20 / 700), 1127 * np.log1p(8000 / 700), 82)
    return np.maximum(0, 1 - np.abs(mel[:, None] - edges[1:-1]) / (edges[1] - edges[0]))


_FILTERS = _filters()
_WINDOW = np.hamming(400)


def features(audio):
    """16 kHz normalized input. 25 ms frames, no dither, utterance mean subtraction."""
    frames = np.lib.stride_tricks.sliding_window_view(audio, 400)[::160] * 32768.
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= .97 * frames[:, :-1]
    frames[:, 0] *= .03
    power = np.abs(np.fft.rfft(frames * _WINDOW, n=512)[:, :-1]) ** 2
    banks = np.einsum('tf,fm->tm', power, _FILTERS)
    log = np.log(np.maximum(banks, np.finfo(np.float32).eps))
    return (log - log.mean(axis=0)).astype(np.float32)[None]


class VoiceEncoder:
    def __init__(self, directory, options):
        self.model = ort.InferenceSession(str(directory / 'voxceleb_resnet34_LM.onnx'),
                                          options, providers=['CPUExecutionProvider'])

    def __call__(self, audio):
        vector = self.model.run(None, {'feats': features(audio)})[0].reshape(-1)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm <= 0 or vector.size != 256:
            raise ValueError('Invalid WeSpeaker embedding')
        return vector / norm


@dataclass(frozen=True, eq=False)
class VoicePrint:
    original: np.ndarray
    joint: np.ndarray
    telephone: bool


def original(vector):
    return vector.original if isinstance(vector, VoicePrint) else vector


def combine(ecapa, secondary, center):
    """Remove the shared telephone offset before cosine scoring each model."""
    a, b = ecapa, secondary
    if center is not None:
        a, b = a - center[:192], b - center[192:]
    norms = np.linalg.norm(a), np.linalg.norm(b)
    if not all(np.isfinite(n) and n > 0 for n in norms):
        raise ValueError("Invalid centered embedding")
    return VoicePrint(ecapa, np.concatenate((a * (np.sqrt(.4) / norms[0]),
                                             b * (np.sqrt(.6) / norms[1]))), center is not None)


def anchor_similarity(a, b):
    if not isinstance(a, VoicePrint) or not isinstance(b, VoicePrint) or a.telephone != b.telephone:
        return float(original(a) @ original(b))
    # Map independent calibration points to the existing strict decision
    # scale. Only the confirmed reference uses this scale, never enrollment.
    score = float(a.joint @ b.joint)
    threshold = .26 if a.telephone else .43
    return min(1., score + (.48 - threshold))
