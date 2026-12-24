"""Local, nonblocking speaker diagnostics for the microphone player."""
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from threading import BoundedSemaphore, RLock
import os
import logging
import time

import numpy as np
import onnxruntime as ort

from playback.caller_isolation import CallerIsolation, CallerReference, isolation_available
from playback.voice_fusion import VoiceEncoder, VoicePrint, anchor_similarity, combine, original
from playback.telephone_verifier import load_verifier
from playback.speaking_pace import SpeakingPace

RATE = 16000
MIN_PROBE = 3 * RATE // 5
MIN_BRIEF_PROBE = 11 * RATE // 25
PROBE_SIZE = 3 * RATE
MATCH_SCORE = 0.40
OTHER_SPEAKER_SCORE = 0.30
ENROLLMENT_SCORE = 0.35
STRICT_MATCH = 0.48
STRICT_ANCHOR = 0.34
CONFIRMED_OVERLAP_RATIO = 0.45


def interference_reason(pcm, *, enrolling=False):
    """Inspect the VAD span only. Do not let endpoint padding dilute the noise floor."""
    from playback.senior_voice import speech_frames
    from playback.turn_diagnostics import acoustic_quality

    if len(pcm) < RATE:
        # A click can leave a long VAD tail. Require very concentrated energy
        # before vetoing a short answer, independent of microphone gain.
        frames = pcm[:len(pcm) // 320 * 320].astype(np.float32).reshape(-1, 320)
        power = np.sum(frames * frames, axis=1)
        if len(power) >= 4 and power.max() > .94 * power.sum():
            return "non_speech"
        return None
    samples = pcm[-3 * RATE:].astype(np.float32) / 32768
    if enrolling:
        # Phase advances consistently for a steady tone, but wanders with
        # natural pitch changes. Require several strong, coherent bins over
        # successive 100 ms windows before holding an enrollment sample.
        blocks = samples[:len(samples) // 1600 * 1600].reshape(-1, 1600)
        spectrum = np.fft.rfft(blocks * np.hanning(1600))[:, 10:350]
        phase_step = spectrum[1:] * spectrum[:-1].conj()
        coherence = np.abs(np.mean(phase_step / (np.abs(phase_step) + 1e-9), axis=0))
        power = np.abs(spectrum) ** 2
        share = np.mean(power / np.maximum(power.sum(axis=1, keepdims=True), 1e-10), axis=0)
        persistent = (coherence > .70) & (share > .01)
        if persistent.sum() >= 4 and share[persistent].sum() >= .20:
            return "background_noise"
    quality = acoustic_quality(samples, speech_frames(samples, RATE))
    if "noisy" in quality["issues"] and "weak_voicing" in quality["issues"]:
        return "background_noise" if quality["voiced_frame_pct"] >= 5 else "non_speech"
    return None


FFT_SIZE = 400
WINDOW = np.hamming(FFT_SIZE + 1)[:-1]
MEL_EDGES = 700 * (10 ** np.linspace(0, np.log10(1 + 8000 / 700), 82) - 1)
MEL_FILTERS = np.maximum(0, 1 - np.abs(np.fft.rfftfreq(FFT_SIZE, 1 / RATE)[:, None]
                                      - MEL_EDGES[1:-1]) / np.diff(MEL_EDGES)[:-1])


@dataclass(frozen=True)
class ProbeActivity:
    solo: tuple = ()
    overlap: tuple = ()


def voiced_runs(mask, centers, frame_shift, samples, minimum):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return tuple((max(0, round(centers[a] - frame_shift / 2)),
                  min(samples, round(centers[b - 1] + frame_shift / 2)))
                 for a, b in zip(edges[::2], edges[1::2], strict=True)
                 if (b - a) * frame_shift >= minimum)


def covered_samples(windows):
    total = end = 0
    for left, right in sorted(windows):
        total += max(0, right - max(left, end))
        end = max(end, right)
    return total


def speaker_features(audio):
    """Reproduce the checkpoint's SpeechBrain Fbank and sentence mean normalization."""
    padded = np.pad(audio, FFT_SIZE // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT_SIZE)[::160]
    power = np.abs(np.fft.rfft(frames * WINDOW)) ** 2
    mel = np.einsum("tf,fm->tm", power, MEL_FILTERS)
    log_mel = 10 * np.log10(np.maximum(mel, 1e-10))
    log_mel = np.maximum(log_mel, log_mel.max() - 80)
    return (log_mel - log_mel.mean(axis=0)).astype(np.float32)[None]


def single_thread_options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return options


@lru_cache(maxsize=1)
def speaker_encoder(directory):
    return ort.InferenceSession(str(directory / "ecapa_tdnn.onnx"), single_thread_options(),
                                providers=["CPUExecutionProvider"])


def raw_speaker_embedding(encoder, audio):
    model_input = encoder.get_inputs()[0]
    return encoder.run(None, {model_input.name: speaker_features(audio)})[0].reshape(-1)


class Models:
    def __init__(self, directory):
        self.embedding = speaker_encoder(directory)
        self.secondary = self.center = None
        mode = os.getenv("SRAVAANI_CALLER_FUSION", "off")
        if mode in ("telephone", "trained", "wideband") and os.getenv("SRAVAANI_REQUIRE_CALLER_MATCH") == "on":
            if mode == "trained":
                load_verifier(directory)
            self.secondary = VoiceEncoder(directory, single_thread_options())
            if mode != "wideband":
                self.center = np.load(directory / "telephone_mean.npy", allow_pickle=False)
                if self.center.shape != (448,) or not np.isfinite(self.center).all():
                    raise ValueError("Invalid telephone calibration")
        path = directory / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
        self.segmentation = (ort.InferenceSession(str(path), single_thread_options(), providers=["CPUExecutionProvider"])
                             if path.is_file() else None)
        self.segmentation_meta = self.segmentation.get_modelmeta().custom_metadata_map if self.segmentation else {}

    def inspect(self, pcm):
        vector, overlap, *_ = self.inspect_guard(pcm)
        return original(vector), overlap

    def voice_transition(self, samples, gap_samples):
        """Compare local speaker slots in a single shared segmentation window."""
        if self.segmentation is None:
            return False
        meta = self.segmentation_meta
        length = int(meta["window_size"])
        pad = (length - len(samples)) // 2
        if pad < 0:
            return False
        audio = np.pad(samples.astype(np.float32) / 32768, (pad, length - len(samples) - pad))
        name = self.segmentation.get_inputs()[0].name
        scores = self.segmentation.run(None, {name: audio[None, None]})[0][0]
        shift = int(meta["receptive_field_shift"])
        mid = (int(meta["receptive_field_size"]) - 1) / 2
        centers = mid + shift * np.arange(len(scores)) - pad
        start = len(samples) - CHANGE_RIGHT
        end = start - gap_samples
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        prob = weights / weights.sum(axis=1, keepdims=True)
        left = prob[(centers >= end - 19200) & (centers < end)]
        right = prob[(centers >= start) & (centers < len(samples))]
        if not len(left) or not len(right):
            return False
        return changed_floor(left.mean(0), right.mean(0))

    def embed(self, audio, publish):
        vector = raw_speaker_embedding(self.embedding, audio)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid speaker embedding")
        vector = vector / norm
        if publish is not None:
            publish(vector)
        return vector

    def inspect_guard(self, pcm, *, on_embedding=None, enrolling=False):
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        overlap = None
        voice = None
        confirmed_overlap = None
        isolated = None
        activity = None
        if self.segmentation:
            model_input = self.segmentation.get_inputs()[0]
            length = int(self.segmentation_meta["window_size"])
            # Center speech to keep it away from the model's window edges.
            left = (length - len(audio)) // 2
            window = np.pad(audio, (left, length - len(audio) - left))
            scores = self.segmentation.run(None, {model_input.name: window[None, None]})[0][0]
            shift = int(self.segmentation_meta["receptive_field_shift"])
            center = (int(self.segmentation_meta["receptive_field_size"]) - 1) / 2
            frame_centers = center + np.arange(len(scores)) * shift
            inside = (frame_centers >= left) & (frame_centers < left + len(audio))
            active = scores[inside]
            # The last three of seven powerset classes represent speaker pairs.
            classes = active.argmax(axis=-1)
            overlap = float(np.mean(classes >= 4))
            voice = float(np.mean(classes > 0))
            if len(active):
                weights = np.exp(active - active.max(axis=-1, keepdims=True))
                probability = weights / weights.sum(axis=-1, keepdims=True)
                centers = frame_centers[inside] - left
                solo = probability[:, 1:4] >= 0.60
                counts = solo.sum(axis=0)
                slot = int(counts.argmax())
                runs = voiced_runs(solo[:, slot], centers, shift, len(audio), RATE * .09)
                pairs = voiced_runs(probability[:, 4:].sum(axis=-1) >= .75,
                                    centers, shift, len(audio), RATE * .19)
                confirmed_overlap = covered_samples(pairs) / len(audio)
                dominant = counts[slot] >= .72 * counts.sum()
                multiple = counts.sum() - counts[slot] >= RATE * .14 / shift
                minimum = RATE * (.75 if enrolling else .65)
                if dominant and (overlap >= .12 or multiple) and covered_samples(runs) >= minimum:
                    isolated = np.concatenate([audio[start:end] for start, end in runs])
                # A mixed embedding cannot identify an individual speaker slot.
                if isolated is None and (not dominant or multiple or overlap >= .18):
                    runs = ()
                activity = ProbeActivity(runs, pairs)
        # Both encoders must hear exactly the same speaker slot.
        clean = audio if isolated is None else isolated
        vector = self.embed(clean, on_embedding)
        if self.secondary is not None:
            vector = combine(vector, self.secondary(clean), self.center)
        return vector, overlap, voice, confirmed_overlap, isolated is not None, activity


CHANGE_RIGHT = RATE * 9 // 10


def changed_floor(left, right):
    """Slots 1–3 represent one speaker. Slots 4–6 represent speaker pairs."""
    a, b = left[1:4], right[1:4]
    if left[4:].sum() >= .6 and b.max() >= .8:
        return True
    if a.max() < .70:
        return False
    other = b.argmax() != a.argmax() and b.max() >= .6 and b[a.argmax()] <= .2
    overlap = right[4:].sum() >= .65 and b[a.argmax()] < .16
    return bool(other or overlap)


class SpeakerGuard:
    """Check speech while audio is still arriving, with no endpoint wait."""

    def __init__(self, checks, identity, *, during_playback=False, require_match=None):
        self.checks = checks
        self.identity = identity
        self.during_playback = during_playback
        self.detect_changes = os.getenv("SRAVAANI_SPEAKER_CHANGES") == "on" and not during_playback
        self.examined = {}
        self.require_match = (os.getenv("SRAVAANI_REQUIRE_CALLER_MATCH") == "on"
                              if require_match is None else require_match)
        if self.require_match:
            # Do not trust a weak agreement during enrollment and then use it
            # as the only reference for the rest of a call.
            identity.enrollment_minimum = STRICT_MATCH
            if os.getenv("SRAVAANI_CALLER_FUSION") == "trained" and identity.verifier is None:
                identity.verifier = load_verifier(checks.directory)
        self.turn = None
        self.probe_end = None
        self.probe_size = 0
        self.probe_start = 0
        self.future = None
        self.probe_pcm = None
        self.evidence = []
        self.activity = []
        self.status = "short"
        self.caller_audio = CallerIsolation(identity.audio_reference) if identity.audio_reference else None
        self.gate = None
        self.enrollment_only = False
        if self.require_match and not self.caller_audio and os.getenv("SRAVAANI_SEGMENT_GATE") == "on":
            from playback.segment_gate import SegmentGate
            if os.getenv("SRAVAANI_ADAPTIVE_CALLER") == "on":
                if os.getenv("SRAVAANI_CALLER_FOCUS") == "on" and os.getenv("SRAVAANI_CALLER_FUSION") == "wideband":
                    from playback.focus import FocusGate
                    self.gate = FocusGate(self)
                else:
                    from playback.adaptive_caller import AdaptiveGate
                    self.gate = AdaptiveGate(self)
            else:
                self.gate = SegmentGate(self)
        self.isolation_fallback = "unavailable" if identity.isolation_enabled else "off"

    @property
    def isolation_status(self):
        if getattr(self.gate, "strict", False):
            return self.gate.status
        if getattr(self.gate, "adaptive", False) is True:
            job = getattr(self.identity, "extraction", None)
            if job is None or not job.done():
                return "learning_voice"
            return "unavailable" if job.cancelled() or job.exception() else "ready"
        return self.caller_audio.status if self.caller_audio else self.isolation_fallback

    def reset_turn(self):
        self.turn, self.probe_end, self.future = None, None, None
        self.probe_pcm = None
        self.evidence.clear()
        self.activity.clear()
        self.status = "short"

    @staticmethod
    def eligible_gap(regions, i):
        prior, following = regions[i-1], regions[i]
        end = prior["end"]
        return (380*16 <= following["start"] - end < RATE and end >= 2*RATE
                and end - prior["start"] >= RATE
                and not prior.get("tentative") and not following.get("tentative"))

    def pending_transition(self, pcm, regions, i):
        return (len(pcm) < regions[i]["start"] + CHANGE_RIGHT and self.eligible_gap(regions, i))

    def transition(self, pcm, regions, base):
        """Allow one bounded look-ahead at a short gap, preserving the next onset."""
        if not self.detect_changes or len(regions) < 2:
            return None
        if len(self.examined) > 64:
            self.examined = {k: v for k, v in self.examined.items() if k >= base}
        for i in range(1, len(regions)):
            end, start = regions[i-1]["end"], regions[i]["start"]
            gap = start - end
            if not self.eligible_gap(regions, i) or len(pcm) < start + CHANGE_RIGHT:
                continue
            key = base + start
            if key not in self.examined:
                try:
                    samples = pcm[max(0, end - 40000):start + CHANGE_RIGHT]
                    self.examined[key] = self.checks.load_models().voice_transition(samples, gap)
                except Exception:
                    logging.getLogger(__name__).exception("Speaker boundary unavailable")
                    self.detect_changes = False
                    return None
            if self.examined[key]:
                return base + end, base + start - RATE//8
        return None

    def collect(self):
        if self.future is not None and self.future.done():
            try:
                vector, overlap, voice, *details = self.future.result()
                self.evidence.append((vector, overlap, voice, self.probe_size, *details[:2]))
                if len(details) > 2 and details[2] is not None:
                    self.activity.append((vector, self.probe_start, details[2]))
                if self.probe_pcm is not None and self.identity.reference is None:
                    isolated = len(details) > 1 and details[1]
                    activity = details[2] if len(details) > 2 else None
                    self.identity.audio_reference.note_probe(vector, self.probe_pcm,
                                                            isolated=isolated, activity=activity)
                self.status = "checked"
            except Exception:
                self.status = "unavailable"
                logging.getLogger(__name__).exception("Speaker verification could not complete")
            self.future = None
            self.probe_pcm = None

    def observe(self, turn, pcm, regions, base):
        if turn != self.turn:
            self.reset_turn()
            self.turn = turn
        if self.gate:
            if self.gate.opening:
                self.gate.observe_opening(pcm, regions, base)
                return
            self.gate.observe(base, regions)
            return
        self.collect()
        end = regions[-1]["end"]
        start = max(regions[0]["start"], end - PROBE_SIZE)
        # Include natural gaps in the waveform, but require actual voiced samples.
        voiced = sum(max(0, region["end"] - max(start, region["start"])) for region in regions)
        paused = len(pcm) - end >= RATE//8
        stride = RATE // 2 if paused else RATE
        brief = MIN_BRIEF_PROBE if self.identity.reference is not None else MIN_PROBE
        if (self.future is None and (voiced >= 4 * RATE // 5 or (paused and voiced >= brief))
                and (self.probe_end is None or base + end - self.probe_end >= stride)):
            clip_start = max(0, start - RATE // 20) if paused and voiced < RATE else start
            clip_end = min(len(pcm), end + RATE // 16) if paused and voiced < RATE else end
            audio = pcm[clip_start:clip_end].tobytes()
            self.future = self.checks.inspect_async(audio,
                                                   enrolling=self.identity.reference is None)
            self.status = "pending" if self.future else "busy"
            if self.future:
                if self.caller_audio and self.identity.reference is None:
                    self.probe_pcm = audio
                self.probe_end = base + end
                self.probe_size = voiced
                self.probe_start = base + clip_start

    def caller_activity(self):
        caller, other, overlap = [], [], []
        reference = self.identity.reference
        for vector, base, activity in self.activity:
            overlap.extend((base + left, base + right) for left, right in activity.overlap)
            if reference is None or not activity.solo:
                continue
            first, second = self.identity.anchor_scores(vector)
            duration = covered_samples(activity.solo)
            if max(first, second) >= .42 and (first + second) / 2 >= .28:
                caller.extend((base + left, base + right) for left, right in activity.solo)
            elif max(first, second) <= (.24 if duration < .7 * RATE else .31):
                other.extend((base + left, base + right) for left, right in activity.solo)
        return {"caller_ms": covered_samples(caller) // 16, "other_ms": covered_samples(other) // 16,
                "overlap_ms": covered_samples(overlap) // 16}

    def mixed_turn(self, evidence):
        # A previous clean window cannot vouch for the rest of a mixed
        # turn. Do not pass a partial utterance to a downstream action.
        return isinstance(self.identity.reference, VoicePrint) and any(
            (overlap is not None and overlap >= .18) or
            (details and details[0] is not None and details[0] >= .08)
            for _, overlap, _, _, *details in evidence)

    def qualified_probe(self, vector, length):
        if self.gate and self.gate.wideband and not self.during_playback:
            return self.gate.matches_caller(vector, length)
        verifier = self.identity.verifier
        if verifier:
            if not isinstance(vector, VoicePrint) or not vector.telephone:
                return False
            if not verifier.accepts(self.identity.reference, self.identity.confirmation, vector, length):
                return False
            if not self.during_playback:
                return True
        first, second = self.identity.anchor_scores(vector)
        score = (first + second) / 2
        if min(first, second) < STRICT_ANCHOR or score < STRICT_MATCH:
            return False
        if not isinstance(vector, VoicePrint):
            return True
        # Recheck the same probe in the original ECAPA space. During
        # playback the joint score can veto a match but cannot grant one.
        a, b = self.identity.anchor_scores(original(vector))
        raw = (a + b) / 2
        if min(a, b) >= STRICT_ANCHOR and raw >= STRICT_MATCH:
            return True
        if self.during_playback or min(a, b) < .28 or raw < .38:
            return False
        # A short probe contains less evidence for overriding a rejection.
        return score >= (.55 if length < RATE * 1.5 else .51)

    def corroborated(self, evidence):
        """Require the same non-overlapping probe to match both enrollment turns."""
        if self.identity.reference is None or self.mixed_turn(evidence):
            return False
        for vector, overlap, voice, length, *_ in evidence:
            if isinstance(self.identity.reference, VoicePrint) and (
                    not isinstance(vector, VoicePrint) or vector.telephone != self.identity.reference.telephone):
                continue
            if (overlap is None or overlap >= .18 or voice is None or voice < .2
                    or length < (self.gate.minimum if self.gate and self.gate.wideband else MIN_BRIEF_PROBE)):
                continue
            if self.qualified_probe(vector, length):
                return True
        return False

    def suppress_preview(self):
        """Withhold a draft when completed probes show interference."""
        self.collect()
        if self.gate and self.gate.opening:
            return self.during_playback
        if self.gate and self.gate.adaptive:
            return self.during_playback or not self.evidence
        if self.enrollment_only or not self.evidence:
            return self.require_match
        if self.identity.reference is None and not self.require_match:
            return False
        if self.gate and self.gate.wideband and not self.during_playback:
            return not all(self.corroborated([e]) for e in self.evidence)
        probe = self.identity.decide(self.evidence, self.status, during_playback=self.during_playback,
                                     enroll=False, activity_spans=self.caller_activity() if self.activity else None)
        return (not probe["accepted"] or (self.require_match and
                (probe["status"] != "caller_match" or not self.corroborated(self.evidence))))

    def verified_interruption(self, turn):
        """A non-enrolling check for yielding playback. Never authorize a transcript here."""
        if self.enrollment_only or not self.during_playback or self.turn != turn or self.identity.reference is None:
            return False
        self.collect()
        if self.gate and self.gate.adaptive:
            if self.mixed_turn(self.evidence) or any(e[1] is not None and e[1] >= .18 for e in self.evidence):
                return False
            return bool(getattr(self, "echo_controlled", False) and self.evidence
                        and all(self.gate.matches_caller(e[0], e[3]) for e in self.evidence))
        if not self.evidence or not self.corroborated(self.evidence):
            return False
        if any(overlap is None or overlap >= .18 for _, overlap, *_ in self.evidence):
            return False
        activity = self.caller_activity() if self.activity else None
        if activity and (activity["other_ms"] or activity["overlap_ms"]):
            return False
        return self.identity.decide(self.evidence, self.status, during_playback=True, enroll=False,
                                    activity_spans=activity)["accepted"]

    def interference(self, pcm):
        self.collect()
        activity = self.caller_activity()
        if activity["overlap_ms"] >= 360 or (activity["other_ms"] >= 400 and activity["caller_ms"] >= 240):
            return "overlap"
        return interference_reason(pcm, enrolling=self.identity.reference is None)

    def decision(self, turn, *, has_transcript=True):
        self.collect()
        if self.gate and self.gate.opening:
            return self.gate.finish_opening(has_transcript)
        evidence = self.evidence if self.turn == turn else []
        # Only a completed worker result carries timing or enrollment evidence.
        early = getattr(self.future, "identity_result", None) if self.turn == turn else None
        if early is not None and early.done():
            evidence = [*evidence, (early.result(), None, None, self.probe_size, None, False)]
        activity = self.caller_activity() if self.turn == turn and self.activity else None
        if self.gate and (self.gate.adaptive or getattr(self.gate, "strict", False) or (self.gate.wideband and not self.during_playback)):
            return self.gate.decision(evidence, has_transcript)
        result = self.identity.decide(evidence, self.status if self.turn == turn else "short",
                                      during_playback=self.during_playback, enroll=has_transcript,
                                      activity_spans=activity)
        if self.caller_audio:
            self.identity.audio_reference.update(self.identity)
        result["caller_isolation"] = self.isolation_status
        if isinstance(self.identity.reference, VoicePrint):
            result["voice_scoring"] = ("telephone_fusion" if self.identity.reference.telephone
                                       else "wideband_fusion")
            if self.require_match and self.mixed_turn(evidence):
                result.update(accepted=False, status="overlap")
            if self.identity.verifier:
                result["voice_scoring"] = "trained_telephone"
                # Legacy scores remain useful for diagnostics and playback.
                # A trained decision may rescue uncertain foreground speech
                # only when the existing activity checks find no conflict.
                if (result["accepted"] and result["status"] not in ("caller_match", "reference_ready")
                        and not self.during_playback and self.corroborated(evidence)):
                    result["status"] = "caller_match"
        result["voice_match"] = result["status"] in ("caller_match", "reference_ready")
        if self.require_match and result["voice_match"]:
            result["voice_match"] = self.corroborated(evidence)
        if self.require_match and result["accepted"] and not result["voice_match"]:
            result.update(accepted=False, status="reference_required" if not result["reference_ready"]
                          else "unverified_speaker")
        if self.require_match and not evidence and not result["accepted"]:
            result["status"] = ("verification_unavailable" if self.status == "unavailable"
                                else "verification_pending" if self.status in ("pending", "busy")
                                else "insufficient_voice_evidence")
        if self.enrollment_only:
            result.update(accepted=False, voice_match=False,
                          status="reference_ready" if result["reference_ready"] else "reference_required")
        return result


class CallerIdentity:
    """Keep a call-scoped reference fixed after two consistent foreground turns."""

    def __init__(self, *, isolate_caller=True, verifier=None):
        self.speaking_pace = SpeakingPace()
        self.turn_language = None
        self.verifier = verifier
        self.reference = self.provisional = None
        self.confirmation = None
        self.provisional_bank = ()
        self.alternate_bank = ()
        self.confirmed_banks = None
        self.anchor_lengths = (PROBE_SIZE, PROBE_SIZE)
        self.provisional_turn = None
        self.opening_used = False
        self.agreement = None
        self.enrollment_overlaps = 0
        self.enrollment_minimum = ENROLLMENT_SCORE
        self.isolation_enabled = isolate_caller
        self.audio_reference = CallerReference() if isolate_caller and isolation_available() else None

    def enroll(self, probes):
        if self.verifier:
            # Mixed audio may contribute only the embedding of an isolated
            # dominant solo span. The complete mixed transcript stays held.
            probes = [p for p in probes if isinstance(p[0], VoicePrint) and p[0].telephone
                      and p[1] is not None and p[4] is not None
                      and ((p[1] < .18 and p[4] < .08) or (p[5] and p[4] < .45))]
        minimum = .65 if self.verifier else .80
        activity = .45 if self.verifier else .60
        clean = sorted(((vector, voice * length) for vector, fraction, voice, length, confidence, isolated in probes
                        if voice is not None and length >= RATE * minimum and
                        (isolated or (fraction is not None and fraction < 0.18 and voice >= activity
                                      and (confidence is None or confidence < 0.08)))),
                       key=lambda item: item[1], reverse=True)
        # One representative per turn keeps the number of comparisons the
        # same as the two-turn training examples, even with rolling windows.
        bank = tuple(vector for vector, _ in clean[:1 if self.verifier else 3])
        if not bank:
            return False
        # Each bank contains one turn. Confirm against every usable window
        # from that turn, so a short or noisy tail cannot erase enrollment.
        for previous_bank, threshold in ((self.provisional_bank, ENROLLMENT_SCORE),
                                         (self.alternate_bank, MATCH_SCORE)):
            matches = [(float(original(left) @ original(right)), left, right)
                       for left in previous_bank for right in bank]
            if matches:
                agreement, left, right = max(matches, key=lambda item: item[0])
                if self.verifier:
                    consistent = (agreement >= .20 and
                                  self.verifier.enrollment_score(left, right) >= self.verifier.enrollment_min)
                else:
                    consistent = agreement >= max(threshold, self.enrollment_minimum)
                if consistent:
                    self.reference, self.confirmation, self.agreement = left, right, agreement
                    # Keep the two corroborated opening turns distinct. The
                    # best phonetic match cannot come from just one of them.
                    self.confirmed_banks = ((left,), (right,)) if self.verifier else (
                        tuple(v for v in previous_bank if float(original(v) @ original(right)) >= ENROLLMENT_SCORE),
                        tuple(v for v in bank if float(original(v) @ original(left)) >= ENROLLMENT_SCORE),
                    )
                    self.provisional = None
                    self.provisional_bank = self.alternate_bank = ()
                    return True
        if not self.provisional_bank:
            self.provisional_bank = bank
            self.provisional = bank[0]
        else:
            # A first background voice must not permanently lock out a
            # different voice that then speaks twice on the foreground floor.
            self.alternate_bank = bank
        return False

    def anchor_scores(self, vector):
        if self.confirmed_banks:
            left, right = self.confirmed_banks
            return max(anchor_similarity(vector, v) for v in left), max(anchor_similarity(vector, v) for v in right)
        first = anchor_similarity(vector, self.reference)
        return first, first if self.confirmation is None else anchor_similarity(vector, self.confirmation)

    def decide(self, evidence, status, *, during_playback, enroll=True, activity_spans=None):
        probes = [(v, fraction, voice, length, extra[0] if extra else None, len(extra) > 1 and extra[1])
                  for v, fraction, voice, length, *extra in evidence]
        overlap = max((fraction for _, fraction, _, _, _, _ in probes if fraction is not None), default=None)
        confirmed_overlap = max((confidence for _, _, _, _, confidence, _ in probes if confidence is not None),
                                default=None)
        activity = [voice for _, _, voice, length, _, _ in probes if voice is not None and length >= RATE]
        reference = self.reference if self.reference is not None else self.provisional
        compared = []
        trusted_brief_match = False
        if reference is not None:
            for vector, fraction, voice, length, confidence, _ in probes:
                if length < MIN_BRIEF_PROBE or (voice is not None and voice < 0.20):
                    continue
                score = float(original(vector) @ original(reference))
                if self.confirmation is not None:
                    score, alternative = self.anchor_scores(vector)
                    best_anchor = max(score, alternative)
                    score = (score + alternative) / 2
                    if length < RATE and best_anchor >= 0.50 and score >= 0.25:
                        trusted_brief_match = True
                elif self.provisional_bank:
                    score = max(float(original(vector) @ original(candidate)) for candidate in self.provisional_bank)
                compared.append((score, fraction, confidence, length))
        clean_scores = [score for score, fraction, _, _ in compared if fraction is not None and fraction < 0.18]
        score = max(clean_scores, default=None)
        best_score = max((similarity for similarity, _, _, _ in compared), default=None)
        detected_overlap = overlap is not None and overlap >= 0.18
        sustained_pair = confirmed_overlap is not None and confirmed_overlap >= CONFIRMED_OVERLAP_RATIO
        # The enrollment turn can contain a long stretch of two voices.
        # A matching solo probe must not authorize its entire mixed transcript.
        if (self.reference is None and activity_spans is not None and
                activity_spans["overlap_ms"] >= 360 and confirmed_overlap is not None
                and confirmed_overlap >= .23):
            sustained_pair = True
        # A reliable caller match can survive a false overlap indication in
        # foreground. Playback still requires a clean, confirmed voice.
        matched = score is not None and score >= MATCH_SCORE
        weak_overlap_match = any(similarity >= MATCH_SCORE and confidence is not None and confidence < 0.15
                                 for similarity, _, confidence, _ in compared)
        clear_match = score is not None and score >= 0.46
        strong_match = clear_match or trusted_brief_match or (best_score is not None and best_score >= 0.51)
        cutoff = OTHER_SPEAKER_SCORE
        if self.agreement is not None:
            cutoff = min(0.43, max(cutoff, 0.68 * self.agreement))
        comparable = [(s, length) for s, fraction, _, length in compared if fraction is None or fraction < 0.18]
        clean_mismatch = self.is_mismatch(comparable, cutoff)
        if activity_spans is not None and self.reference is not None and not during_playback:
            caller_ms = activity_spans["caller_ms"]
            other_ms = activity_spans["other_ms"]
            mixed_ms = activity_spans["overlap_ms"]
            strong_match = strong_match or caller_ms >= 240
            decisive_brief_mismatch = best_score is not None and best_score < .17
            sustained_mismatch = any(s < .29 and length >= RATE * 1.4 for s, length in comparable)
            clean_mismatch = (other_ms >= 330 and caller_ms < 160 and
                              (other_ms >= 950 or sustained_mismatch or decisive_brief_mismatch))
            conflicting_spans = (other_ms >= 1_000 and 5 * other_ms >= caller_ms + other_ms and
                                 best_score is not None and best_score < .52)
            if conflicting_spans:
                clean_mismatch, strong_match = True, False
            # Hold sustained simultaneous speech even if one clean snippet
            # verifies the caller. The mixed region still contains both voices.
            sustained_pair = (sustained_pair and mixed_ms >= 240) or (
                mixed_ms >= 360 and confirmed_overlap is not None and confirmed_overlap >= .23)
        accepted = False
        if sustained_pair:
            status = "overlap"
            if enroll and self.reference is None and not during_playback:
                self.enrollment_overlaps += 1
                self.enroll([probe for probe in probes if probe[-1]])
        elif during_playback:
            accepted = self.reference is not None and matched and not detected_overlap
            status = ("caller_match" if accepted else "overlap" if detected_overlap else
                      "other_speaker" if clean_mismatch else "unverified_interruption")
        elif clean_mismatch and not strong_match:
            status = "other_speaker"
            if enroll and self.reference is None:
                # Retain an alternative for a repeated caller, while keeping
                # this unsupported turn out of the transcript and intent path.
                if self.enroll(probes):
                    accepted, status = True, "reference_ready"
        elif activity and max(activity) < 0.15 and not compared:
            status = "non_speech"
        elif (detected_overlap and (confirmed_overlap is None or confirmed_overlap >= 0.18)
              and not (matched or strong_match or weak_overlap_match)):
            status = "overlap"
            if enroll and self.reference is None:
                self.enrollment_overlaps += 1
        elif self.reference is None and (evidence or self.enrollment_overlaps >= 2):
            # Following two mixed opening replies, ask for a clean repeat
            # before releasing an unidentified voice from the same channel.
            accepted = self.enrollment_overlaps < 2
            status = "reference_pending" if accepted else "reference_required"
            if enroll and self.enroll(probes):
                accepted, status = True, "reference_ready"
        else:
            # Missing evidence is not a negative identity result. Reply on
            # schedule on the foreground floor, but leave playback protected.
            accepted = True
            if matched or strong_match or weak_overlap_match:
                status = "caller_match"
            elif status == "checked":
                status = "speaker_uncertain"
        return {"accepted": accepted, "status": status, "reference_ready": self.reference is not None,
                "similarity": None if best_score is None else round(best_score, 3),
                "overlap_pct": None if overlap is None else round(overlap * 100, 1),
                "confident_overlap_pct": None if confirmed_overlap is None else round(confirmed_overlap * 100, 1),
                "voice_activity_pct": round(100 * max(activity), 1) if activity else None,
                "caller_activity": activity_spans}

    def is_mismatch(self, scores, cutoff):
        if not scores:
            return False
        if self.reference is None:
            return all(similarity <= 0.24 for similarity, _ in scores)
        longest = max(length for _, length in scores)
        reliable = [(similarity, length) for similarity, length in scores
                    if length >= max(MIN_BRIEF_PROBE, longest - RATE * 0.35)]
        if max(similarity for similarity, _ in reliable) >= 0.50:
            return False
        def margin(similarity, length):
            boundary = (0.23 if length < RATE * 0.65 else min(0.34, cutoff)
                        if length < RATE else cutoff)
            return similarity - boundary
        return float(np.median([margin(similarity, length) for similarity, length in reliable])) <= 0


class SpeechChecks:
    def __init__(self, directory):
        self.directory = directory
        self.work = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speaker-check")
        self.active = None
        self.models = None
        self.slot = BoundedSemaphore()

    def inspect_async(self, pcm, *, enrolling=False, check_edges=False, wait=0.):
        if not self.slot.acquire(timeout=wait):
            return None
        identity = Future()
        inspect = self.inspect_with_edges if check_edges else self.inspect_guard
        try:
            future = self.work.submit(inspect, pcm, on_embedding=identity.set_result, enrolling=enrolling)
        except BaseException:
            self.slot.release()
            raise
        future.identity_result = identity
        future.add_done_callback(lambda f: setattr(f, "finished_at", time.monotonic()))
        future.add_done_callback(lambda _: self.slot.release())
        return future

    def inspect_with_edges(self, pcm, **kwargs):
        models = self.load_models()
        result = models.inspect_guard(pcm, **kwargs)
        edge = RATE * 2 // 5
        if len(pcm) < edge * 4 or models.secondary is None:
            return result
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        edges = tuple(combine(models.embed(x, None), models.secondary(x), models.center)
                      for x in (audio[:edge], audio[-edge:]))
        return (*result, edges)

    def load_models(self):
        if self.models is None:
            self.models = Models(self.directory)
        return self.models

    def inspect_guard(self, pcm, *, on_embedding=None, enrolling=False):
        return self.load_models().inspect_guard(pcm, on_embedding=on_embedding, enrolling=enrolling)

    def submit(self, session, turn, pcm):
        if len(pcm) < 2 * RATE:
            session.record(turn, "short")
        elif self.active is not None and not self.active.done():
            session.record(turn, "busy")
        else:
            self.active = self.work.submit(self.run, session, turn, pcm, time.perf_counter())

    def run(self, session, turn, pcm, started):
        try:
            if not (self.directory / "ecapa_tdnn.onnx").is_file():
                session.record(turn, "model_missing")
                return
            vector, overlap = self.load_models().inspect(pcm)
            session.classify(turn, vector, overlap, round(1000 * (time.perf_counter() - started)))
        except Exception:
            session.record(turn, "model_error")


class VoiceSession:
    def __init__(self, owner, checks):
        self.owner = owner
        self.checks = checks
        self.reference = self.provisional = None
        self.results = deque(maxlen=32)
        self.lock = RLock()
        self.closed = False

    def submit(self, turn, pcm):
        self.checks.submit(self, turn, pcm)

    def classify(self, turn, vector, overlap, elapsed):
        with self.lock:
            if not self.closed:
                self.update_reference(turn, vector, overlap, elapsed)

    def update_reference(self, turn, vector, overlap, elapsed):
        score = None
        if overlap is not None and overlap >= 0.08:
            status = "overlap"
        elif self.reference is not None:
            score = float(vector @ self.reference)
            status = "caller_match" if score >= 0.40 else "other_voice_possible" if score <= 0.20 else "uncertain"
        else:
            status = "reference_pending"
            if self.provisional is not None and float(vector @ self.provisional) >= 0.55:
                self.reference = self.provisional
                self.provisional = None
                status = "reference_ready"
            else:
                self.provisional = vector
        self.record(turn, status, score=None if score is None else round(score, 2),
                    overlap=None if overlap is None else round(overlap, 2), elapsed_ms=elapsed)

    def record(self, turn, status, **details):
        with self.lock:
            if not self.closed:
                self.results.append(dict(turn=turn, status=status, **details))

    def snapshot(self):
        with self.lock:
            return list(self.results)

    def close(self):
        with self.lock:
            self.closed = True
            # Final metadata may still use completed, numeric overlap checks.
            self.reference = self.provisional = None
