"""Opt-in caller-only front end. No original waveform is returned to ASR."""
from collections import deque
from copy import copy
from dataclasses import dataclass
from time import monotonic

import numpy as np

from playback.caller_isolation import isolation_available, prepare_reference, REFERENCE_SAMPLES
from playback.segment_gate import SegmentGate, RATE
from playback.speech_check import CallerIdentity, SpeakerGuard, interference_reason, STRICT_ANCHOR, STRICT_MATCH
from playback.voice_fusion import VoicePrint
from playback.speaker_tracks import EMPTY, enroll_track, track


@dataclass(frozen=True)
class Profile:
    anchors: tuple
    template: object
    memory: object


def bounded(checks, fn, *args, timeout):
    # Admission and execution share one deadline. No unbounded work backlog.
    end = monotonic() + timeout
    if not checks.slot.acquire(timeout=min(timeout, .25)):
        raise TimeoutError
    try:
        job = checks.work.submit(fn, *args)
    except Exception:
        checks.slot.release()
        raise
    job.add_done_callback(lambda _: checks.slot.release())
    try:
        return job.result(timeout=max(0., end-monotonic()))
    except TimeoutError:
        job.cancel()
        raise


def clean(result, enrollment=False):
    v, overlap, speech, confirmed, isolated, activity = result
    return (isinstance(v, VoicePrint) and activity is not None and bool(activity.solo)
            and not isolated and overlap is not None and overlap < (.05 if enrollment else .12)
            and confirmed is not None and confirmed < .04 and speech is not None
            and speech >= (.60 if enrollment else .30))


def enroll(checks, pcm, verifier=None):
    """Only invoked for a deliberately designated caller sample."""
    if not isolation_available():
        raise RuntimeError("Missing extraction model")
    if not REFERENCE_SAMPLES*2 <= len(pcm) <= 16*RATE:
        raise ValueError("Use three to eight seconds of speech.")
    audio = np.frombuffer(pcm, dtype="<i2")
    clips = []
    for start in range(0, len(audio), 3*RATE):
        part = audio[start:start+3*RATE]
        if len(part) < RATE//3:
            continue
        result = checks.inspect_guard(part.tobytes(), enrolling=True)
        if result[1] is None or result[1] >= .05 or result[4] or not result[5]:
            raise ValueError("Overlapping or uncertain voices. Try voice setup alone.")
        if not result[5].solo and (result[2] or 0) > .25:
            raise ValueError("Multiple or unclear voices during setup.")
        clips.extend(part[a:b] for a, b in result[5].solo)
    if not clips or sum(map(len, clips)) < REFERENCE_SAMPLES:
        raise ValueError("Need three seconds of clean speech. Try speaking throughout setup.")
    solo = np.concatenate(clips)
    if interference_reason(solo, enrolling=True) or np.mean(np.abs(solo.astype(float)) >= 32760) > .01:
        raise ValueError("Noisy or clipped sample. Repeat at a normal volume.")
    # Check all captured speech, including the tail. Never repeat a short clip.
    parts = np.array_split(solo, max(2, len(solo)//(RATE*3//2)))
    anchors = []
    for part in parts:
        result = checks.inspect_guard(part.tobytes(), enrolling=True)
        v = result[0]
        if not clean(result, True) or v.telephone != (verifier is not None):
            raise ValueError("Voice sample too uncertain. Repeat setup.")
        for other in anchors:
            raw = float(other.original @ v.original)
            if verifier:
                ok = raw >= .20 and verifier.enrollment_score(other, v) >= verifier.enrollment_min
            else:
                ok = raw >= .20 and float(other.joint @ v.joint) >= .32
            if not ok:
                raise ValueError("Voice samples were inconsistent. Repeat setup with only the caller.")
        anchors.append(v)
    memory = enroll_track(solo[:REFERENCE_SAMPLES])
    return Profile(tuple(anchors), prepare_reference([solo[:REFERENCE_SAMPLES]]), memory)


class SpeakerTracks:
    """Target 0 is fixed. Unknown clusters never acquire target privileges."""
    def __init__(self):
        self.others = deque(maxlen=6)
        self.next_id = 1
        self.timeline = deque(maxlen=128)

    def note(self, start, end, voice, kind):
        label = kind
        if kind == "other":
            score, match = max(((float(voice.joint @ v.joint), i) for i, v in self.others),
                               default=(-1., None))
            if score < .42:
                match = self.next_id
                self.next_id += 1
                self.others.append((match, voice))
            label = "other-" + str(match)
        self.timeline.append((start, end, label))


class TargetGate(SegmentGate):
    strict = True

    def __init__(self, guard):
        super().__init__(guard)
        self.progressive = self.opening = False
        self.profile = None
        self.tracks = SpeakerTracks()
        self.track_offset = 0
        self.fifo = EMPTY
        self.status = "setup_required"

    def bind(self, profile):
        if self.profile is not None or len(profile.anchors) < 2 or profile.template is None:
            raise ValueError("Invalid or duplicate profile")
        identity = self.guard.identity
        if any(v.telephone != bool(identity.verifier) for v in profile.anchors):
            raise ValueError("Wrong voice calibration")
        identity.reference, identity.confirmation = profile.anchors[:2]
        self.profile = profile
        self.wideband = not identity.reference.telephone
        self.status = "active"

    def matches_caller(self, v, n):
        if not isinstance(v, VoicePrint) or not self.profile or v.telephone != self.profile.anchors[0].telephone:
            return False
        if v.telephone:
            a, b = self.profile.anchors[:2]
            # Channel coloration can make the trained verifier accept two
            # distinct speakers. Require independent raw and fused support.
            raw = [float(x.original @ v.original) for x in (a, b)]
            joint = [float(x.joint @ v.joint) for x in (a, b)]
            return (max(raw) >= STRICT_ANCHOR and min(raw) >= .20
                    and min(joint) >= STRICT_ANCHOR and sum(joint)/2 >= STRICT_MATCH
                    and self.guard.identity.verifier.accepts(a, b, v, n))
        scores = sorted((float(a.joint @ v.joint) for a in self.profile.anchors), reverse=True)
        return (scores[1] >= .23 and (scores[0]+scores[1])/2 >= (.31 if n < RATE else .36)
                and max(float(a.original @ v.original) for a in self.profile.anchors) >= .16)

    def analyze(self, pcm, source=None):
        x = np.frombuffer(pcm, dtype="<i2")
        mask, simultaneous, history = track(x, self.profile.memory, self.fifo)
        return (*self.extract(pcm, mask, simultaneous, source), history)

    def extract(self, pcm, mask, simultaneous, source=None):
        if source is None:
            source = self.guard.checks.inspect_guard(pcm)
        n = len(pcm)//2
        if np.count_nonzero(mask) < self.minimum:
            return None, source[0], "other" if clean(source) else "uncertain"
        overlap = simultaneous or source[4] or (source[1] or 0) >= .12 or (source[3] or 0) >= .04
        if not overlap and (not clean(source) or not self.matches_caller(source[0], n)):
            return None, source[0], "other" if clean(source) else "uncertain"
        # Fresh recurrent state per independent span. Never continue from
        # an unverified speaker or substitute the original signal on error.
        stream = copy(self.profile.template)
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32)/32768
        y = np.concatenate((stream.push(x), stream.flush()))
        if len(y) != n or not np.isfinite(y).all():
            raise ValueError("Invalid target audio")
        isolated = np.clip(y*32768, -32768, 32767).astype("<i2")
        isolated[~mask] = 0
        result = self.guard.checks.inspect_guard(isolated.tobytes())
        if not clean(result) or not self.matches_caller(result[0], n):
            return None, source[0], "overlap" if overlap else "uncertain"
        if overlap and not simultaneous and not self.matches_caller(source[0], n):
            return None, source[0], "overlap"
        return (isolated, result), source[0], "target_overlap" if overlap else "target"

    def feed(self, data, vad, turn, final):
        if not self.profile:
            raise ValueError("Complete caller setup before recording.")
        if self.guard.during_playback:
            # Drop known render packets before feature extraction. Preserve time.
            data = bytes(len(data))
            self.feedback = "playback"
        self.buffer = np.concatenate((self.buffer, np.frombuffer(data, dtype="<i2")))
        out = bytearray()
        # A busy CPU can take longer than real time for a 1.5 s span.
        # Bound the packet too, without treating a slow check as a match.
        deadline = monotonic()+10
        while len(self.buffer):
            window = self.buffer[:2*RATE]
            regions = vad(window) if np.any(window) else []
            if not regions:
                count = len(window) - (0 if final or not np.any(window) else RATE//5)
                if count <= 0:
                    break
                self.consume(count, out)
                continue
            first = regions[0]
            self.consume(first["start"], out)
            duration = first["end"]-first["start"]
            n = min(duration, RATE*3//2)
            if n < duration < n+self.minimum and (final or len(regions) > 1):
                n = duration//2
            if not final and n < RATE*3//2 and len(regions) == 1 and len(self.buffer)-n < RATE//8:
                break
            accepted = None
            voice = None
            reason = "short"
            if n >= self.minimum and not first.get("tentative"):
                try:
                    remaining = deadline-monotonic()
                    if remaining <= 0:
                        raise TimeoutError
                    accepted, voice, reason, self.fifo = bounded(self.guard.checks, self.analyze,
                        self.buffer[:n].tobytes(), timeout=min(3.5, remaining))
                except TimeoutError:
                    reason = "timeout"
                except Exception:
                    reason = "unavailable"
            start = self.track_offset + self.cursor
            self.tracks.note(start, start+n, voice, reason)
            self.feedback = None if accepted else reason
            if accepted:
                isolated, (v, overlap, speech, confirmed, _, _) = accepted
                self.matches.append((self.cursor, self.cursor+n, (v, overlap, speech, n, confirmed, False), False))
                out.extend(isolated.tobytes())
                self.cursor += n
                self.buffer = self.buffer[n:]
            else:
                self.consume(n, out)
        return bytes(out)

    def decision(self, evidence, has_transcript):
        ok = bool(has_transcript and evidence and all(self.matches_caller(e[0], e[3]) for e in evidence))
        return dict(accepted=ok, voice_match=ok, reference_ready=self.profile is not None,
                    status="caller_match" if ok else "unverified_speaker", caller_isolation="active",
                    voice_scoring="wideband_fusion" if self.wideband else "trained_telephone",
                    probe_ms=[e[3]//16 for e in evidence])


def target_guard(checks, during_playback=False):
    guard = SpeakerGuard(checks, CallerIdentity(isolate_caller=False),
                         require_match=True, during_playback=during_playback)
    guard.gate = TargetGate(guard)
    return guard
