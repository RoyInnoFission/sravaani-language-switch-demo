"""Route a single caller's PCM stream into time-aligned language spans."""
from dataclasses import dataclass

import numpy as np

RATE = 16_000
HOP = RATE
WINDOW = 3 * RATE
MAX_BUFFER = 16 * RATE
LANGUAGES = ("hi", "bn", "en")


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


def local_transition(pcm, vote_end, previous, incoming, observe, width, *, confirmed=False):
    """Bracket a change by the centers of confident outgoing and incoming windows."""
    if observe is None or previous not in LANGUAGES or incoming not in LANGUAGES:
        return None
    step = HOP // 2
    oldest = max(width, vote_end - 2 * WINDOW)
    first_incoming = None
    incoming_count = 0
    skipped = False
    min_score = 0.65 if confirmed else 0.8
    for right in range(vote_end, oldest - 1, -step):
        left = right - width
        vote = observe(pcm[2*left:2*right])
        center = (left + right) // 2
        if not vote.speech or vote.score < min_score or vote.margin < 0.5:
            # For an already confirmed change one ambiguous half-step may
            # separate consistent observations. Never use it as a language vote.
            if confirmed and not skipped:
                skipped = True
                continue
            return None
        if vote.language == incoming:
            first_incoming = center
            incoming_count += 1
        elif vote.language == previous and incoming_count >= 2:
            return (center + first_incoming) // 2
        else:
            return None
    return None


def speech_pause(pcm, center, speech_regions, first_vote_end, *, enclosing=False):
    """Return a gap between voiced regions that precedes the first incoming vote."""
    if speech_regions is None:
        return None
    lo = max(0, center - 2 * WINDOW)
    hi = min(len(pcm) // 2, center + WINDOW)
    regions = speech_regions(pcm[2*lo:2*hi])
    pauses = []
    for previous, following in zip(regions, regions[1:]):
        left, right = lo + previous["end"], lo + following["start"]
        duration = (right - left) / RATE
        if duration < 0.32 or right >= first_vote_end:
            continue
        if enclosing and not left <= center <= right:
            continue
        middle = (left + right) // 2
        distance = abs(middle - center) / RATE
        pauses.append((min(duration, 2.0) / (1.0 + distance), middle))
    return max(pauses)[1] if pauses else None


def language_cut(pcm, center, speech_regions=None, *, first_vote_end=None, continuous_cut=None):
    """Place a confirmed transition in a nearby pause, in sample coordinates."""
    if first_vote_end is None:
        first_vote_end = len(pcm) // 2
    pause = speech_pause(pcm, center, speech_regions, first_vote_end)
    if pause is not None:
        return pause
    if continuous_cut is not None:
        point = continuous_cut()
        if point is not None:
            return point
    pcm = memoryview(pcm)[:2 * first_vote_end]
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


def route(chunks, observe, initial_language=None, *, min_score=0.65, min_margin=0.20,
          speech_regions=None, local_observe=None):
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
    center = vote_start = last_speech_end = 0
    heard_active = False
    speech_before_pause = False
    unresolved_ends = []
    probe_candidate = False
    last_short_boundary = None

    def take_span(stop):
        nonlocal start
        size = 2 * (stop - start)
        ambiguous = any(point <= stop for point in unresolved_ends)
        span = Span(start, stop, active, bytes(buffered[:size]), ambiguous)
        unresolved_ends[:] = [point for point in unresolved_ends if point > stop]
        del buffered[:size]
        start = stop
        return span

    def switch_to(language, boundary):
        nonlocal active, vote_start, candidate, heard_active
        if boundary > start:
            yield take_span(boundary)
        yield Change(active, language, boundary, end)
        active = language
        vote_start = boundary
        candidate = None
        heard_active = True

    for hop in fixed_hops(chunks):
        hop_start = end
        end += len(hop) // 2
        history = (history + hop)[-2 * WINDOW:]
        vote = observe(history, end - hop_start)
        buffered.extend(hop)
        if not vote.speech:
            # Keep both sides of a turn-taking pause until the caller's next
            # language is known. Discard sustained silence with bounded pre-roll.
            if candidate is not None:
                unresolved_ends.append(hop_start)
            if last_speech_end == 0:
                # Leading silence has no outgoing utterance to align.
                buffered.clear()
                start = end
            elif end - last_speech_end >= WINDOW:
                if last_speech_end > start:
                    yield take_span(last_speech_end)
                del buffered[:-2 * HOP]
                start = end - len(buffered) // 2
            history = b""
            vote_start = end
            speech_before_pause = last_speech_end > start
            candidate = None
            heard_active = False
            continue

        last_speech_end = end
        label = None
        if vote.language and vote.score >= min_score and vote.margin >= min_margin:
            label = vote.language if vote.language in LANGUAGES else "und"
        # Recheck a strong, isolated vote before throwing it away. Only accept
        # it if shorter windows witnessed an outgoing -> incoming transition.
        if candidate is not None and label != candidate and probe_candidate:
            point = local_transition(buffered, hop_start-start, active, candidate,
                                     local_observe, WINDOW//2)
            if point is not None:
                # Short crops can agree on the wrong script in continuous
                # speech. Require the bracket itself to fall inside a VAD gap.
                point = speech_pause(buffered, point, speech_regions, hop_start-start, enclosing=True)
            if point is not None:
                last_short_boundary = start + point
                yield from switch_to(candidate, last_short_boundary)
        if label is None or label == active:
            candidate = None
            if label == active:
                heard_active = True
        elif label == candidate:
            location = max(0, center - start)
            first_end = hop_start - start
            if location == 0:
                boundary = start
            else:
                # The first word after a short insertion may precede the next
                # sizeable pause. Try speech evidence first for this return.
                point = None
                if last_short_boundary is not None and hop_start-last_short_boundary <= 2*WINDOW:
                    point = local_transition(buffered, first_end, active, label, local_observe,
                                             WINDOW//2, confirmed=True)
                if point is None:
                    point = language_cut(buffered, location, speech_regions, first_vote_end=first_end,
                                         continuous_cut=lambda: local_transition(
                                             buffered, first_end, active, label, local_observe,
                                             2*HOP, confirmed=True))
                boundary = start + point
            yield from switch_to(label, boundary)
            last_short_boundary = None
        else:
            candidate = label
            probe_candidate = (local_observe is not None and heard_active and len(history) == 2*WINDOW
                               and vote.score >= 0.8 and vote.margin >= 0.5)
            window_start = end - len(history) // 2
            if not heard_active and window_start <= vote_start:
                center = max(start, vote_start) if speech_before_pause else start
            else:
                center = max(start, (window_start + end) // 2)

        if len(buffered) >= 2 * MAX_BUFFER:
            # Keep old speech, the transition and the confirming vote revisable.
            cut = quiet_cut(buffered, len(buffered) // 2 - 2 * WINDOW - 2 * HOP)
            yield take_span(start + cut)

    if last_speech_end > start:
        if candidate is not None:
            unresolved_ends.append(last_speech_end)
        yield take_span(last_speech_end)
