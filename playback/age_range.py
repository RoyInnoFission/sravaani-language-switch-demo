"""Estimate a broad apparent-age range from a local SpeechBrain embedding."""
from functools import lru_cache
import logging
import math
from pathlib import Path

import numpy as np

from detector import RATE
from playback.speech_check import raw_speaker_embedding, speaker_encoder

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "speech-selection"
MODEL_NAME = "vanpy_ecapa_ann_timit"
MAX_AGE_SAMPLES = 6 * RATE


class AgeRegressor:
    def __init__(self, weights):
        with np.load(weights, allow_pickle=False) as data:
            self.support = data["support"]
            self.weights = data["weights"]
            self.intercept = float(data["intercept"])
            self.gamma = float(data["gamma"])
            self.mean = data["mean"]
            self.scale = data["scale"]

    def predict(self, embedding):
        # The published regressor uses raw ECAPA embeddings, before the L2
        # normalization needed for the speaker identity comparison.
        difference = self.support - (embedding - self.mean) / self.scale
        distance = np.einsum("ij,ij->i", difference, difference)
        return self.intercept + float(np.sum(self.weights * np.exp(-self.gamma * distance)))


class AgeNetwork:
    """Published VANPY TIMIT regressor, five Dense layers with ReLU."""
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.mean, self.scale = data["mean"], data["scale"]
            self.layers = [(data["kernel"+str(i)], data["bias"+str(i)]) for i in range(5)]
        if self.mean.shape != (192,) or np.any(self.scale <= 0):
            raise ValueError("Invalid age normalization")
        for i,(w,b) in enumerate(self.layers):
            if w.ndim != 2 or b.shape != (w.shape[1],) or not np.isfinite(w).all() or not np.isfinite(b).all():
                raise ValueError("Invalid age layer")

    def predict(self, embedding):
        x = (embedding - self.mean) / self.scale
        for i,(kernel,bias) in enumerate(self.layers):
            x = x @ kernel + bias
            if i < len(self.layers)-1:
                x = np.maximum(0,x)
        return float(x[0])


@lru_cache(maxsize=1)
def age_model(directory):
    weights = directory / "vanpy_age_ann.npz"
    if not weights.is_file() or not (directory / "ecapa_tdnn.onnx").is_file():
        return None
    return speaker_encoder(directory), AgeNetwork(weights)


def apparent_age_range(years):
    if not math.isfinite(years) or not 0 <= years <= 120:
        return None
    # This is a display band, not a calibrated prediction interval. Round
    # outward to avoid implying the age can be estimated to the year.
    return {"min_years": max(0, 5 * math.floor((years - 15) / 5)),
            "max_years": min(120, 5 * math.ceil((years + 15) / 5)),
            "source": "voice_estimate", "model": MODEL_NAME,
            "confidence": "uncalibrated", "range_kind": "display_band"}


def age_speech(audio):
    """Select actual voiced input before the age encoder sees a capped clip."""
    from faster_whisper.vad import get_speech_timestamps, VadOptions
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or len(audio) < RATE * 1.5 or not np.isfinite(audio).all():
        return None
    if np.mean(np.abs(audio) >= .999) > .01:
        return None
    regions = get_speech_timestamps(audio, VadOptions(
        min_speech_duration_ms=300, min_silence_duration_ms=200, speech_pad_ms=80))
    if not regions:
        return None
    speech = np.concatenate([audio[r["start"]:r["end"]] for r in regions])[:MAX_AGE_SAMPLES]
    if len(speech) < RATE * 1.5:
        return None
    return speech


def estimate_age_range(audio):
    try:
        speech = age_speech(audio)
        if speech is None:
            return None
        loaded = age_model(MODEL_DIR)
        if loaded is None:
            return None
        encoder, model = loaded
        embedding = raw_speaker_embedding(encoder, speech)
        return apparent_age_range(model.predict(embedding))
    except Exception:
        logging.getLogger(__name__).exception("Local voice age estimate failed")
        return None
