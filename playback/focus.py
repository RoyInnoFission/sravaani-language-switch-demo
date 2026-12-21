"""Browser-only caller focus. Bound original audio before publishing any speech."""
from time import monotonic
import numpy as np

from playback.adaptive_caller import AdaptiveGate
from playback.segment_gate import RATE


class OpeningBuffer:
    """One original 16 kHz stream, indexed from capture sample zero."""
    capacity = 7*RATE
    deadline = 2.

    def __init__(self):
        self.data = bytearray()
        self.ranges = []
        self.results = []
        self.job = self.started = None
        self.rechecked = False
        self.inspected_end = 0
        self.paused = False
        self.short_end = 0

    def clear(self):
        if self.job is not None:
            self.job.cancel()
        self.job = None
        self.results.clear()
        self.data.clear()

    def unexamined(self):
        # Preserve packets that arrived while the two voice checks ran.
        if not self.ranges:
            return b""
        return bytes(self.data[2*max(self.inspected_end, self.ranges[-1][1]):])

    def append(self, packet):
        if len(packet) % 2 or len(self.data)+len(packet) > 2*self.capacity:
            raise ValueError("Opening buffer limit")
        self.data.extend(packet)

    def plan(self, vad, final):
        if self.ranges:
            return True
        pcm = np.frombuffer(bytes(self.data), dtype="<i2")
        if len(pcm) < RATE and not final:
            return False
        regions = [r for r in vad(pcm) if not r.get("tentative")]
        exhausted = final or len(pcm) >= 5*RATE
        if not regions:
            if exhausted:
                raise ValueError("Missing caller")
            return False
        # A pause is not a license to concatenate a second person's answer.
        a, b = regions[0]["start"], regions[0]["end"]
        for r in regions[1:]:
            if r["start"]-b >= RATE*.45:
                break
            b = r["end"]
        stopped = len(pcm)-b >= RATE*.45
        if b-a < 3*RATE and not (stopped or exhausted):
            return False
        if b-a < RATE*1.5:
            self.short_end = b
            # Keep the first word while waiting for another independent crop.
            # Never skip an intervening voice or treat the gap as verified.
            following = [r for r in regions if r["start"] >= b]
            if b-a >= RATE*.75 and following:
                c = following[0]["start"]
                d = following[0]["end"]
                ready = exhausted or d-c >= RATE*1.5 or len(pcm)-d >= RATE*.45
                if ready and c-b <= RATE*1.5 and d-c >= RATE*.75 and d <= 5*RATE:
                    self.ranges = [(max(0, a-2560), b), (c, min(d, c+RATE*3//2))]
                    self.started = monotonic()
                    self.paused = True
                    return True
            if not exhausted:
                return False
            raise ValueError("Insufficient opening")
        start = max(0, a-2560)
        end = min(len(pcm), b+960, a+3*RATE)
        mid = (start+end)//2
        self.ranges = [(start, mid), (mid, end)]
        self.started = monotonic()
        return True

    def inspect(self, checks, flush):
        # At most one outstanding worker. A live packet can poll without waiting.
        while len(self.results) < len(self.ranges):
            left = self.started+self.deadline-monotonic()
            if left <= 0:
                raise TimeoutError
            if self.job is None:
                a, b = self.ranges[len(self.results)]
                self.job = checks.inspect_async(bytes(self.data[2*a:2*b]), enrolling=True,
                                                wait=min(.1, left) if flush else 0.)
                if self.job is None:
                    if flush:
                        raise TimeoutError
                    return False
            if not flush and not self.job.done():
                return False
            self.results.append(self.job.result(timeout=max(0., self.started+self.deadline-monotonic())))
            self.job = None
        return True


class FocusGate(AdaptiveGate):
    """The user explicitly selects the opening voice by starting a solo turn."""

    def __init__(self, guard):
        super().__init__(guard)
        self.capture = OpeningBuffer() if self.opening else None
        self.opening = False  # Never bypass speaker checks on the first turn.
        self.focus_error = None
        self.last_failure = None
        self.failures = 0
        self.onset_hint = None
        self.initial_end = 0
        self.track_checked = False
        self.leading = 0

    def timing(self):
        stats = super().timing()
        if self.capture:
            stats["buffered_ms"] = len(self.capture.data)//32
        return dict(stats, focus_error=self.focus_error, learning=bool(self.capture),
                    opening_failures=self.failures, last_opening_failure=self.last_failure)

    def suitable(self, result):
        from playback.voice_fusion import VoicePrint
        v, overlap, speech, *details = result
        return (isinstance(v, VoicePrint) and not v.telephone and self.clean(overlap, speech, details)
                and overlap < .05 and speech >= .6 and len(details) >= 3 and not any(details[:2])
                and bool(details[2]) and not details[2].overlap)

    def refine(self, buf):
        # If the tail is contaminated, recheck two disjoint crops of the
        # clean prefix. The entire tail goes back through speaker verification.
        if buf.paused or buf.rechecked or not self.suitable(buf.results[0]):
            return False
        start, mid = buf.ranges[0]
        b = buf.results[1]
        if not self.suitable(b) and mid-start >= RATE*1.5:
            end = start+RATE*3//2
            edges = [start, (start+end)//2, end]
        else:
            return False
        buf.inspected_end = buf.ranges[-1][1]
        buf.rechecked = True
        buf.ranges = list(zip(edges, edges[1:]))
        buf.results.clear()
        return True

    def bind_opening(self, buf):
        if not all(map(self.suitable, buf.results)):
            return False
        lengths = tuple(right-left for left, right in buf.ranges)
        a, b = buf.results
        if self.failures and self.onset_hint is not None:
            # Mixed audio is only a continuity veto. Never enroll from it.
            if not all(self.supports(self.onset_hint, result[0], length, strong=True)
                       for result, length in zip(buf.results, lengths)):
                return False
        if not self.supports(a[0], b[0], min(lengths), strong=buf.paused or bool(self.failures)):
            return False
        identity = self.guard.identity
        if self.supports(a[0], b[0], min(lengths), strong=True):
            identity.reference, identity.confirmation = a[0], b[0]
        else:
            # Clean, single-track, ordinary agreement only permits a local
            # opening caption. A new turn still has to meet enrollment rules.
            identity.provisional = a[0]
            identity.provisional_turn = (self.session, 1)
            self.opening_examples.append(b[0])
            self.opening_weights.append(self.quality(b[2], b[1], lengths[1]))
        identity.anchor_lengths = lengths
        identity.opening_used = True
        self.initial_end = self.leading+buf.ranges[-1][1]
        for (left, right), (v, overlap, voice, *details) in zip(buf.ranges, buf.results):
            evidence = (v, overlap, voice, right-left, *details[:2], "opening")
            self.matches.append((self.leading+left, self.leading+right, evidence, True))
            self.passed_samples += right-left
        return True

    def check_track(self, buf):
        from playback.speaker_tracks import enroll_track
        from playback.target_speaker import bounded
        left, right = buf.ranges[0][0], buf.ranges[-1][1]
        audio = np.frombuffer(bytes(buf.data[2*left:2*right]), "<i2")
        remaining = buf.started+buf.deadline-monotonic()
        if remaining <= 0:
            raise TimeoutError
        bounded(self.guard.checks, enroll_track, audio, timeout=remaining)

    def continue_listening(self, buf, stage, total):
        from playback.voice_fusion import VoicePrint
        if self.onset_hint is None and buf.results and isinstance(buf.results[0][0], VoicePrint):
            self.onset_hint = buf.results[0][0]
        if stage == "speech_duration" and buf.short_end:
            tail = bytes(buf.data[2*buf.short_end:])
        else:
            tail = buf.unexamined() if stage != "capture" else b""
        consumed = total-len(tail)
        self.cursor = self.leading = self.leading+consumed//2
        self.track_checked = False
        self.capture = OpeningBuffer()
        self.capture.append(tail)
        self.last_failure["withheld_ms"] = consumed//32
        buf.clear()
        return bytes(consumed)

    def feed(self, data, vad, turn, final):
        if self.focus_error:
            self.cursor += len(data)//2
            return bytes(len(data))
        buf = self.capture
        if buf is None:
            return super().feed(data, vad, turn, final)
        total = len(buf.data)+len(data)
        stage = "capture"
        try:
            if self.guard.during_playback:
                raise ValueError("Playback")
            buf.append(data)
            if not buf.ranges and not final and total >= 4*RATE and not vad(np.frombuffer(bytes(buf.data), "<i2")):
                # Do not time out a silent microphone before speech starts.
                drop = total//2-RATE//2
                self.leading += drop
                self.cursor += drop
                del buf.data[:2*drop]
                return bytes(2*drop)
            stage = "speech_duration"
            if final and self.failures and not buf.ranges and (
                    not total or not vad(np.frombuffer(bytes(buf.data), "<i2"))):
                self.capture = None
                self.cursor = self.leading+total//2
                self.focus_error = "unclear"
                buf.clear()
                return bytes(total)
            if not buf.plan(vad, final):
                return b""
            stage = "voice_analysis"
            flush = final or total >= 12*RATE
            if not buf.inspect(self.guard.checks, flush):
                return b""
            if not self.track_checked:
                stage = "speaker_track"
                self.check_track(buf)
                self.track_checked = True
            stage = "voice_analysis"
            if self.refine(buf) and not buf.inspect(self.guard.checks, flush):
                return b""
            stage = "sample_quality" if not all(map(self.suitable, buf.results)) else "voice_agreement"
            if not self.bind_opening(buf):
                raise ValueError("Multiple or unclear voices")
        except Exception as exc:
            error = "unclear" if isinstance(exc, ValueError) else "unavailable"
            self.failures += 1
            self.last_failure = dict(stage=stage, buffered_ms=total//32,
                                     end_sample=self.leading+total//2,
                                     reason="timeout" if isinstance(exc, TimeoutError) else error)
            if not final:
                return self.continue_listening(buf, stage, total)
            if (stage != "capture" and buf.ranges and not buf.rechecked
                    and len(buf.data)-2*buf.ranges[-1][1] >= 3*RATE):
                masked = self.continue_listening(buf, stage, total)
                return masked+self.feed(b"", vad, turn, True)
            self.focus_error = error
            self.capture = None
            buf.clear()
            self.cursor = self.leading+total//2
            return bytes(total)
        start, end = buf.ranges[0][0], buf.ranges[-1][1]
        if buf.paused:
            left, right = buf.ranges[0][1], buf.ranges[1][0]
            buf.data[2*left:2*right] = bytes(2*(right-left))
        original = bytes(buf.data)
        if (self.guard.identity.reference is not None
                and all(result[2] >= .7 and result[1] == 0 for result in buf.results)):
            # Seed tracking from the explicitly selected, cross-checked opening.
            # Do not train on a fragment recovered by separation.
            clean = b"".join(original[2*a:2*b] for a, b in buf.ranges)
            self.add_clean_audio(np.frombuffer(clean, "<i2"))
        self.capture = None
        buf.clear()
        self.onset_hint = None
        self.cursor = self.initial_end
        self.vad_tail = np.frombuffer(original[2*max(start, end-8192):2*end], "<i2")
        return bytes(2*start)+original[2*start:2*end]+super().feed(original[2*end:], vad, turn, final)

    def clean(self, overlap, voice, details):
        # Any confident pair interval must take the overlap path even if its
        # mean occupancy over the whole probe falls below the legacy cutoff.
        return (super().clean(overlap, voice, details)
                and not (len(details) >= 3 and details[2] and details[2].overlap))

    def evaluate(self, vector, length, clean, voice):
        ok, reason = super().evaluate(vector, length, clean, voice)
        # Do not display a local caption based only on the opening exemplar.
        # A brief acknowledgement needs evidence against BOTH anchors.
        if ok and reason != "match" and (length < RATE//2 or reason == "opening_match"):
            return False, "uncertain"
        return ok, reason

    def use_separator(self, length, source):
        # Recheck short partial overlaps against the persistent target first.
        profile = getattr(self.guard.identity, "extraction", None)
        if (profile is not None and profile.done() and not profile.cancelled()
                and profile.exception() is None and max(source[1] or 0., source[3] or 0.) < .5):
            return False
        return super().use_separator(length, source)

    def decision(self, evidence, has_transcript):
        opening = [e for e in evidence if len(e) > 6 and e[6] == "opening"]
        if not opening:
            return super().decision(evidence, has_transcript)
        # An enrollment crop is never evaluated against itself or counted
        # as independent permission, even when more speech shares the turn.
        rest = [e for e in evidence if not (len(e) > 6 and e[6] == "opening")]
        accepted = bool(has_transcript and not self.guard.during_playback)
        if rest:
            accepted = accepted and super().decision(rest, has_transcript)["accepted"]
        return dict(accepted=accepted, reference_ready=self.guard.identity.reference is not None,
                    voice_match=False,
                    status="first_reply" if accepted else "unverified_speaker",
                    probe_ms=[e[3]//16 for e in evidence], model_scores=[],
                    caller_isolation=self.guard.isolation_status)
