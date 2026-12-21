"""CPU Sortformer adapter with immutable caller memory and bounded recent context."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

DIGESTS = {
    "mel": "a0c233da80fcc5b7ca8b10f852f9809754e1f97d96e23fe75448adddf0980b14",
    "step": "e7240ce92b02cbd48063b7c15145cc1a44c7c7310b09950d303dba4245276d69",
}
EMPTY = np.empty((1, 0, 512), np.float32)


@lru_cache(maxsize=1)
def networks():
    directory = Path(os.getenv("SRAVAANI_SORTFORMER_DIR", ".local-demo/sortformer-test"))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    models = []
    for name, expected in DIGESTS.items():
        path = directory / (name + ".onnx")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("Unexpected speaker tracking model")
        models.append(ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"]))
    return models


def step(audio, anchors=EMPTY, fifo=EMPTY):
    mel, model = networks()
    features, lengths = mel.run(None, {"audio": audio.astype(np.float32)[None]/32768})
    probs, embeddings, n = model.run(None, dict(chunk=features.transpose(0, 2, 1),
                                               chunk_lengths=lengths, spkcache=anchors, fifo=fifo))
    count = int(n[0])
    if not 0 < count <= embeddings.shape[1] or not np.isfinite(probs).all() or not np.isfinite(embeddings).all():
        raise ValueError("Invalid diarization output")
    return probs[0], embeddings[:, :count]


def enroll_track(solo):
    probabilities, anchors = step(solo)
    activity = probabilities.mean(axis=0)
    if activity.max() < .60 or np.sort(activity)[-2] > .08:
        raise ValueError("A single caller could not be established. Repeat voice setup.")
    return anchors


def track(audio, anchors, fifo):
    probabilities, embeddings = step(audio, anchors, fifo)
    # Re-identify the caller from the immutable enrollment frames on every
    # invocation. Never equate the loudest current speaker with the caller.
    target = probabilities[:anchors.shape[1]].mean(axis=0)
    if target.max() < .55 or np.sort(target)[-2] >= .25:
        raise ValueError("Unstable speaker memory")
    offset = anchors.shape[1] + fifo.shape[1]
    recent = probabilities[offset:offset+embeddings.shape[1]]
    if len(recent) != embeddings.shape[1] or abs(1280*len(recent)-len(audio)) > 1280:
        raise ValueError("Misaligned speaker activity")
    caller = int(target.argmax())
    primary = recent[:, caller] >= .5
    others = np.delete(recent, caller, axis=1).max(axis=1) >= .5
    history = np.concatenate((fifo, embeddings), axis=1)[:, -40:].copy()
    # The encoder emits an 80 ms activity grid.
    mask = np.repeat(primary, 1280)
    if len(mask) < len(audio):
        mask = np.pad(mask, (0, len(audio)-len(mask)), constant_values=False)
    return mask[:len(audio)], bool(np.any(primary & others)), history
