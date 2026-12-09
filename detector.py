"""Route a single caller's PCM stream into time-aligned language spans."""
from dataclasses import dataclass

import numpy as np

RATE = 16_000
HOP = RATE
WINDOW = 3 * RATE
MAX_BUFFER = 16 * RATE
LANGUAGES = ("hi", "bn")


@dataclass(frozen=True)
class Observation:
    speech: bool
    language: str | None = None
    score: float = 0.0
    margin: float = 0.0


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    language: str
    pcm: bytes
    unconfirmed: bool = False


@dataclass(frozen=True)
class Change:
    previous: str
    language: str
    boundary: int
    confirmed_at: int


class WhisperLanguageID:
    def __init__(self, model_path, device="cpu"):
        from faster_whisper import WhisperModel
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        self.model = WhisperModel(model_path, device=device, cpu_threads=4,
                                  compute_type="int8" if device == "cpu" else "float16")
        if not self.model.model.is_multilingual:
            raise ValueError("Language detection requires a multilingual Whisper checkpoint")
        self.vad = get_speech_timestamps
        self.options = VadOptions(min_speech_duration_ms=64, min_silence_duration_ms=128,
                                  speech_pad_ms=0)

    def __call__(self, pcm, fresh_frames):
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        speech = self.vad(audio, self.options)
        fresh_start = len(audio) - fresh_frames
        fresh_speech = sum(max(0, s["end"] - max(fresh_start, s["start"])) for s in speech)
        if not fresh_speech:
            return Observation(False)
        voiced = sum(s["end"] - s["start"] for s in speech)
        if fresh_speech < RATE // 4 or voiced < RATE * 0.8:
            return Observation(True)
        _, _, scores = self.model.detect_language(audio=audio)
        (language, best), (_, second) = scores[:2]
        return Observation(True, language, best, best - second)


def fixed_hops(chunks):
    """Accept sample-aligned 16 kHz mono s16le packets of any length."""
    pending = bytearray()
    for packet in chunks:
        if len(packet) % 2:
            raise ValueError("PCM packet ends inside a 16-bit sample")
        data = memoryview(packet)
        while data:
            size = min(2 * HOP - len(pending), len(data))
            pending.extend(data[:size])
            data = data[size:]
            if len(pending) == 2 * HOP:
                yield bytes(pending)
                pending.clear()
    if pending:
        yield bytes(pending)


def quiet_cut(pcm, center):
    """Search ±450 ms for a quiet 40 ms interval near the estimated boundary."""
    audio = np.frombuffer(pcm, dtype="<i2")
    half = RATE // 50
    lo = max(half, center - int(RATE * 0.45))
    hi = min(len(audio) - half, center + int(RATE * 0.45))
    if lo >= hi:
        return center
    # Prefer the center when several frames are comparably quiet.
    points = range(lo, hi + 1, RATE // 100)
    energies = [(float(np.mean(audio[p-half:p+half].astype(np.float32) ** 2)), p) for p in points]
    floor = min(v for v, _ in energies)
    return min((p for v, p in energies if v <= max(1, floor * 1.5)), key=lambda p: abs(p-center))


def language_cut(pcm, center):
    """Locate a sustained pause within the uncertainty of one voting window."""
    data = np.frombuffer(pcm, dtype="<i2")
    frame = RATE // 100
    lo, hi = max(0, center - WINDOW // 2), min(len(data), center + WINDOW // 2)
    count = (hi - lo) // frame
    if count < 15:
        return quiet_cut(pcm, center)
    samples = data[lo:lo + count * frame].astype(np.float32).reshape(count, frame)
    rms = np.sqrt(np.mean(samples ** 2, axis=1))
    threshold = max(1.0, float(np.percentile(rms, 90)) * 0.20)
    if np.all(rms <= threshold):
        return center
    edges = np.diff(np.r_[False, rms <= threshold, False].astype(np.int8))
    pauses = []
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
        if end - start >= 15:
            middle = lo + int((start + end) * frame // 2)
            weight = (end - start) / (1 + abs(middle - center) / RATE)
            pauses.append((weight, middle))
    return max(pauses)[1] if pauses else quiet_cut(pcm, center)


def route(chunks, observe, initial_language=None, *, min_score=0.65, min_margin=0.20):
    """Yield Change and Span events in call time. All offsets are sample indexes."""
    if initial_language is not None and initial_language not in LANGUAGES:
        raise ValueError("Initial language must be hi, bn, or unspecified")
    if not (0 <= min_score <= 1 and 0 <= min_margin <= 1):
        raise ValueError("Thresholds must be between zero and one")
    active = initial_language or "und"
    history = b""
    buffered = bytearray()
    start = end = 0
    candidate = None
    boundary = 0
    heard_active = False

    for hop in fixed_hops(chunks):
        hop_start = end
        end += len(hop) // 2
        history = (history + hop)[-2 * WINDOW:]
        vote = observe(history, end - hop_start)
        if not vote.speech:
            if buffered:
                yield Span(start, hop_start, active, bytes(buffered), candidate is not None)
            buffered.clear()
            history = b""
            start = end
            candidate = None
            heard_active = False
            continue

        buffered.extend(hop)
        label = None
        if vote.language and vote.score >= min_score and vote.margin >= min_margin:
            label = vote.language if vote.language in LANGUAGES else "und"
        if label is None or label == active:
            candidate = None
            if label == active:
                heard_active = True
        elif label == candidate:
            if boundary > start:
                cut = 2 * (boundary - start)
                yield Span(start, boundary, active, bytes(buffered[:cut]))
                del buffered[:cut]
            yield Change(active, label, boundary, end)
            start, active = boundary, label
            candidate = None
            heard_active = True
        else:
            candidate = label
            window_start = end - len(history) // 2
            if not heard_active and window_start <= start:
                boundary = start
            else:
                center = max(start, (window_start + end) // 2)
                boundary = start + language_cut(buffered, center - start)

        if len(buffered) >= 2 * MAX_BUFFER:
            # Keep the entire decision window plus one confirmation hop revisable.
            cut = quiet_cut(buffered, len(buffered) // 2 - WINDOW - HOP - RATE)
            yield Span(start, start + cut, active, bytes(buffered[:2*cut]))
            del buffered[:2*cut]
            start += cut

    if buffered:
        yield Span(start, end, active, bytes(buffered), candidate is not None)
