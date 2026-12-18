"""Acoustic senior-voice heuristic adapted from sayantanIFAI/voicebot.

Source: agent/senior_voice.py and its audio helpers at
140aee2825463e736c842e1611c704ee5f4ab3d4.
Scores were tuned on synthetic voices and are not calibrated probabilities
or estimates of chronological age. Only acoustic evidence is used here.
"""
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import logging
import sys
from threading import BoundedSemaphore

import numpy as np

from detector import RATE

FRAME_S = 0.040
HOP_S = 0.010
F0_MIN_HZ, F0_MAX_HZ = 70.0, 400.0
VOICED_HARMONICITY = 0.45
MAX_SECONDS = 6


def _prioritize_transcription():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentThread.restype = wintypes.HANDLE
        kernel.SetThreadPriority.argtypes = (wintypes.HANDLE, ctypes.c_int)
        kernel.SetThreadPriority.restype = wintypes.BOOL
        kernel.SetThreadPriority(kernel.GetCurrentThread(), -1)  # THREAD_PRIORITY_BELOW_NORMAL


_WORK = ThreadPoolExecutor(max_workers=1, thread_name_prefix="senior-voice",
                           initializer=_prioritize_transcription)
_SLOTS = BoundedSemaphore(4)


def _frames(samples, sr):
    size, hop = int(FRAME_S * sr), int(HOP_S * sr)
    if len(samples) < size:
        return np.empty((0, size), dtype=np.float32)
    return np.lib.stride_tricks.sliding_window_view(samples, size)[::hop]


def _db(power):
    return 10.0 * np.log10(np.maximum(power, 1e-12))


def _autocorr(frames):
    size = frames.shape[1]
    spectrum = np.fft.rfft(frames, n=2 * size, axis=1)
    corr = np.fft.irfft(spectrum * np.conj(spectrum), axis=1)[:, :size]
    return corr / np.maximum(corr[:, :1], 1e-12)


def _pitch_lag(corr, sr):
    low = int(sr / F0_MAX_HZ)
    high = min(int(sr / F0_MIN_HZ), corr.shape[1] - 1)
    band = corr[:, low:high + 1]
    best = band.max(axis=1)
    padded = np.pad(band, ((0, 0), (1, 1)), constant_values=-1)
    # Pick the first local peak within 15% of the strongest one.
    peaks = (band >= 0.85 * best[:, None]) & (band >= padded[:, :-2]) & (band >= padded[:, 2:])
    lag = np.where(peaks.any(axis=1), peaks.argmax(axis=1), band.argmax(axis=1))
    return low + lag, best


def _refine_lag(r: np.ndarray, lag: int) -> float:
    """Sub-sample period by parabolic interpolation of the autocorrelation
    peak. An integer lag leaves the dominant voice's HIGH harmonics out of
    phase (at 120 Hz / 16 kHz the period is 133.33 samples; rounding to 133
    misaligns harmonic 25 by ~0.4 rad), so its cancellation is imperfect and
    the leftover masquerades as -- or drowns -- a second talker."""
    if lag <= 0 or lag + 1 >= r.size:
        return float(lag)
    a, b, c = r[lag - 1], r[lag], r[lag + 1]
    denom = a - 2.0 * b + c
    return float(lag) + (0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0)


MIN_VOICED_SECONDS = 2.0  # below this there is not enough to judge
TREMOR_BAND_HZ = (4.0, 12.0)
MAX_GAP_S = 0.25  # unvoiced gap the pitch track is bridged across
MIN_TREMOR_SPAN_S = 1.0  # continuous stretch needed to resolve a 4-12 Hz modulation
PAUSE_MIN_S = 0.20  # a silence shorter than this is a syllable dip, not a pause
FRAME_RATE_HZ = 1.0 / HOP_S

# (feature, direction, low, high, weight): each feature is mapped to a
# 0..1 "looks older" score by a linear ramp between `low` (0.0) and `high`
# (1.0). REASONED starting points, see module docstring.
_FEATURES = (
    ("syllable_rate", "lower", 2.0, 4.0, 0.30),  # syll/s: <=2.0 slow, >=4.0 brisk
    ("pause_ratio", "higher", 0.15, 0.40, 0.15),
    ("f0_instability", "higher", 0.30, 0.90, 0.20),  # semitones
    ("tremor_st", "higher", 0.05, 0.30, 0.20),  # RMS semitones in the 4-12 Hz band
    ("harmonicity", "lower", 0.60, 0.85, 0.15),
)

# A clip must exceed the contribution of every individual feature.
SENIOR_SCORE = 0.40
DECISION_CLIPS = 2  # clips with enough speech that must agree
EVIDENCE_DECAY = 0.6  # weight of history vs the newest clip


@dataclasses.dataclass
class SeniorEstimate:
    sufficient: bool  # enough voiced speech to judge at all
    score: float  # 0..1, how much this clip sounds older
    features: dict
    contributions: dict
    age_range: dict | None = None
    diagnostics: dict | None = None

    @property
    def votes_senior(self) -> bool:
        return self.sufficient and self.score >= SENIOR_SCORE


def _ramp(value: float, low: float, high: float, direction: str) -> float:
    t = (value - low) / (high - low)
    t = min(max(t, 0.0), 1.0)
    return 1.0 - t if direction == "lower" else t


def _longest_true_run(mask: np.ndarray) -> tuple[int, int]:
    best = (0, 0)
    start = None
    for i, v in enumerate(np.append(mask, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def speech_frames(samples, sr):
    """Share frame energy and pitch measurements across background checks."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=-1)
    frames = _frames(x - (float(x.mean()) if x.size else 0.0), sr)
    if len(frames) == 0:
        empty = np.empty(0)
        return frames, empty, empty.astype(bool), None, None, empty, empty.astype(bool)
    energy = _db(np.mean(frames**2, axis=1))
    floor, top = float(np.percentile(energy, 10)), float(np.percentile(energy, 90))
    active = energy >= max(floor + 0.35 * (top - floor), top - 25.0)
    acf = _autocorr(frames)
    lags, harm = _pitch_lag(acf, sr)
    voiced = active & (harm >= VOICED_HARMONICITY)
    return frames, energy, active, acf, lags, harm, voiced


def extract_features(samples: np.ndarray, sr: int = 16000, *, frame_data=None) -> dict | None:
    """The five measurements, or None if there is too little voiced speech."""
    frames, energy, active, acf, lags, harm, voiced = speech_frames(samples, sr) if frame_data is None else frame_data
    if len(frames) < 50 or voiced.sum() * HOP_S < MIN_VOICED_SECONDS:
        return None
    f0 = np.full(frames.shape[0], np.nan)
    for i in np.where(voiced)[0]:
        f0[i] = sr / _refine_lag(acf[i], int(lags[i]))
    f0[(f0 < F0_MIN_HZ) | (f0 > F0_MAX_HZ)] = np.nan
    semitones = 12.0 * np.log2(f0)

    # ---- f0 instability + tremor. Voiced runs in syllable-paced speech are
    # only ~100-300 ms, far too short to resolve a 4-12 Hz modulation, so
    # the pitch track is interpolated across unvoiced gaps of up to
    # MAX_GAP_S (a tremor does not stop for a consonant) and analysed over
    # the longest stretch that stays continuous that way. Instability is
    # measured on the voiced frames only, so interpolated values never
    # count as evidence.
    valid = ~np.isnan(semitones)
    if np.count_nonzero(valid) * HOP_S < MIN_VOICED_SECONDS:
        return None
    idx = np.arange(semitones.size)
    filled = np.interp(idx, idx[valid], semitones[valid])
    gap_ok = np.ones(semitones.size, dtype=bool)
    run_start = None
    for i, v in enumerate(np.append(valid, True)):
        if not v and run_start is None:
            run_start = i
        elif v and run_start is not None:
            if (i - run_start) * HOP_S > MAX_GAP_S:
                gap_ok[run_start:i] = False
            run_start = None
    gap_ok &= (idx >= idx[valid][0]) & (idx <= idx[valid][-1])
    a, b = _longest_true_run(gap_ok)
    instability = tremor = 0.0
    if (b - a) * HOP_S >= MIN_TREMOR_SPAN_S:
        seg = filled[a:b]
        k = 31
        trend = np.convolve(np.pad(seg, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
        resid = seg - trend
        instability = float(np.std(resid[valid[a:b]])) if valid[a:b].any() else 0.0
        # RMS, in semitones, of the pitch variation that lies in the tremor
        # band. An AMPLITUDE, not a share of the total: a steady young voice
        # has almost no variation at all, so "what fraction of almost
        # nothing is in the band" is large and meaningless -- the first
        # version of this feature read 0.4-0.8 on the steadiest synthetic
        # voices for exactly that reason.
        spec = np.fft.rfft(resid)
        freqs = np.fft.rfftfreq(resid.size, 1.0 / FRAME_RATE_HZ)
        spec[(freqs < TREMOR_BAND_HZ[0]) | (freqs > TREMOR_BAND_HZ[1])] = 0.0
        tremor = float(np.std(np.fft.irfft(spec, n=resid.size)))

    # ---- rate and pauses from the energy envelope
    env = np.convolve(np.pad(10 ** (energy / 20.0), (2, 2), mode="edge"), np.ones(5) / 5, mode="valid")
    span = np.where(active)[0]
    lo, hi = span[0], span[-1] + 1
    seg_env = env[lo:hi]
    peaks = (
        (seg_env[1:-1] > seg_env[:-2]) & (seg_env[1:-1] >= seg_env[2:]) & (seg_env[1:-1] > 0.5 * float(np.max(seg_env)))
    )
    peak_idx = np.where(peaks)[0]
    # peaks closer than 100 ms are one syllable
    kept = [p for j, p in enumerate(peak_idx) if j == 0 or (p - peak_idx[j - 1]) * HOP_S >= 0.10]
    duration_s = max((hi - lo) * HOP_S, 1e-3)
    syllable_rate = len(kept) / duration_s
    # Only silences of PAUSE_MIN_S or more are pauses: the dip between two
    # syllables is silence too, and counting it would rate brisk speech as
    # hesitant.
    pause_frames, run = 0, 0
    for v in np.append(~active[lo:hi], False):
        if v:
            run += 1
        else:
            if run * HOP_S >= PAUSE_MIN_S:
                pause_frames += run
            run = 0
    pause_ratio = pause_frames / float(max(hi - lo, 1))

    return {
        "syllable_rate": float(syllable_rate),
        "pause_ratio": pause_ratio,
        "f0_instability": instability,
        "tremor_st": tremor,
        "harmonicity": float(np.mean(harm[voiced])),
        "voiced_seconds": float(voiced.sum() * HOP_S),
    }


def estimate(samples: np.ndarray, sr: int = 16000, *, frame_data=None) -> SeniorEstimate:
    feats = extract_features(samples, sr, frame_data=frame_data)
    if feats is None:
        return SeniorEstimate(False, 0.0, {}, {})
    contributions = {}
    score = 0.0
    for name, direction, low, high, weight in _FEATURES:
        c = weight * _ramp(feats[name], low, high, direction)
        contributions[name] = round(c, 3)
        score += c
    return SeniorEstimate(True, float(score), {k: round(v, 3) for k, v in feats.items()}, contributions)


# ------------------------------------------------------ evidence over a call


class SeniorEvidence:
    """Require agreeing voice clips before reporting a senior hint for a stream."""

    def __init__(self):
        self.senior = False
        self._ema = 0.0
        self._clips = 0
        self._agree = 0

    def add(self, est: SeniorEstimate) -> bool:
        """Fold in one clip. Returns True exactly when this clip flipped the
        call into senior mode."""
        if self.senior or not est.sufficient:
            return False
        self._clips += 1
        self._ema = est.score if self._clips == 1 else EVIDENCE_DECAY * self._ema + (1 - EVIDENCE_DECAY) * est.score
        self._agree += 1 if est.votes_senior else 0
        if self._agree >= DECISION_CLIPS and self._ema >= SENIOR_SCORE:
            self.senior = True
            return True
        return False


def _estimate_pcm(audio, context=None):
    samples = np.empty(0, np.float32) if isinstance(audio, str) else audio.astype(np.float32) / 32768.0
    frames = speech_frames(samples, RATE)
    result = estimate(samples, RATE, frame_data=frames)
    if result.sufficient:
        from playback.age_range import estimate_age_range
        result.age_range = estimate_age_range(samples)
    if context is not None:
        try:
            from playback.turn_diagnostics import acoustic_quality, doctor_candidates, echo_evidence, transcript_evidence

            text, raw_text, speech_ms, field, first_sample, reference = context
            result.diagnostics = {
                "input_quality": acoustic_quality(samples, frames),
                "transcript_quality": transcript_evidence(text, raw_text, speech_ms, field),
                "doctor_candidates": doctor_candidates(text, field),
                "playback_echo": echo_evidence(samples, first_sample, reference),
            }
        except Exception:
            logging.getLogger(__name__).exception("Optional ASR diagnostics failed")
    return result


def capture_estimate_clip(audio, *, shorter=False):
    """Keep only a bounded, independent copy of the voiced turn."""
    if len(audio) < RATE * (.08 if shorter else MIN_VOICED_SECONDS):
        return "insufficient_speech"
    return audio[:MAX_SECONDS * RATE].copy()


def start_estimate(audio, context=None):
    """Schedule a captured clip without waiting for a worker."""
    if not _SLOTS.acquire(blocking=False):
        return "busy"
    try:
        future = _WORK.submit(_estimate_pcm, audio, context)
    except RuntimeError:
        _SLOTS.release()
        return "unavailable"
    future.add_done_callback(lambda _: _SLOTS.release())
    return future
