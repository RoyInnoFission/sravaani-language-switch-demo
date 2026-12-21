"""Call-scoped target-speaker extraction ahead of speech recognition."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from functools import lru_cache
import logging

import numpy as np
from acoustic_classifier import ROOT


RATE = 16000
REFERENCE_SAMPLES = 3 * RATE
MODEL_DIR = ROOT / "models" / "speech-selection" / "voxlock"
ENROLLMENT = ThreadPoolExecutor(max_workers=1, thread_name_prefix="caller-enrollment")
LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def isolation_available():
    return all((MODEL_DIR / name).is_file() for name in ("enroll.onnx", "chunk_int8.onnx"))


@lru_cache(maxsize=1)
def isolation_model():
    from voxlock import VoxLock

    return VoxLock(model_dir=MODEL_DIR, threads=2, precision="int8")


@lru_cache(maxsize=1)
def warm_isolation():
    return ENROLLMENT.submit(isolation_model)


def prepare_reference(clips):
    audio = np.concatenate(clips)[:REFERENCE_SAMPLES]
    if len(audio) < REFERENCE_SAMPLES:
        # VoxLock takes exactly three seconds. Repeat only corroborated voice
        # when the opening replies together contain less than three seconds.
        audio = np.resize(audio, REFERENCE_SAMPLES)
    return isolation_model().stream(audio.astype(np.float32) / 32768)


class CallerReference:
    """Retain samples only for the ECAPA candidates used in enrollment."""

    def __init__(self):
        self.samples = {}
        self.prepared = None
        warm_isolation()

    def note_probe(self, vector, pcm, *, isolated, activity):
        if self.prepared is not None or not pcm:
            return
        audio = np.frombuffer(pcm, dtype="<i2")
        if isolated and activity and activity.solo:
            audio = np.concatenate([audio[left:right] for left, right in activity.solo])
        self.samples[id(vector)] = audio

    def update(self, identity):
        if self.prepared is not None:
            return
        banks = identity.confirmed_banks or (identity.provisional_bank, identity.alternate_bank)
        self.samples = {id(vector): self.samples[id(vector)] for bank in banks for vector in bank
                        if id(vector) in self.samples}
        if not identity.confirmed_banks:
            return
        # Use one matching clip from each turn, avoiding repeated rolling
        # windows from the same utterance as a source of extra evidence.
        clips = [max((self.samples[id(vector)] for vector in bank if id(vector) in self.samples),
                     key=len, default=None) for bank in banks]
        self.samples.clear()
        if all(clip is not None for clip in clips) and sum(map(len, clips)) >= RATE * 8 // 5:
            self.prepared = ENROLLMENT.submit(prepare_reference, clips)


class CallerIsolation:
    """Produce an aligned waveform while VoxLock retains its 24 ms context."""

    def __init__(self, reference):
        self.reference = reference
        self.stream = None
        self.pending = b""
        self.status = "learning_voice"

    def feed(self, pcm, *, final, between_turns):
        reference = self.reference.prepared
        if (self.stream is None and self.status != "unavailable"
                and between_turns and pcm and reference is not None and reference.done()):
            try:
                # The enrollment template has never received audio. VoxLock
                # replaces its recurrent state and buffers on the first push.
                self.stream = copy(reference.result())
                if getattr(self,"observe_stream",None):
                    self.stream = self.observe_stream(self.stream)
                self.status = "active"
            except Exception:
                self.status = "unavailable"
                LOGGER.exception("Could not start caller voice isolation")
        if self.stream is None:
            return pcm
        self.pending += pcm
        try:
            source = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            output = self.stream.push(source) if len(source) else np.empty(0, dtype=np.float32)
            if final:
                output = np.concatenate((output, self.stream.flush()))
            if not np.isfinite(output).all() or output.size * 2 > len(self.pending):
                raise ValueError("Invalid isolated audio")
            data = np.clip(output * 32768, -32768, 32767).astype("<i2").tobytes()
        except Exception:
            self.stream = None
            self.status = "unavailable"
            LOGGER.exception("Caller voice isolation stopped")
            data = self.pending
        self.pending = self.pending[len(data):]
        if final and self.pending:
            data += self.pending
            self.pending = b""
        return data
