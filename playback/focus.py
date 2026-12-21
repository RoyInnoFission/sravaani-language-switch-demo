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

    def clear(self):
        if self.job is not None:
            self.job.cancel()
        self.job = None
        self.results.clear()
        self.data.clear()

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
        self.startup = ()

    def timing(self):
        stats = super().timing()
        if self.capture:
            stats["buffered_ms"] = len(self.capture.data)//32
        return dict(stats, focus_error=self.focus_error, learning=bool(self.capture))

    def bind_opening(self, buf):
        from playback.voice_fusion import VoicePrint
        a, b = buf.results
        for v, overlap, speech, *details in buf.results:
            if (not isinstance(v, VoicePrint) or v.telephone or not self.clean(overlap, speech, details)
                    or overlap >= .05 or speech < .6 or len(details) < 3 or any(details[:2])
                    or not details[2] or details[2].overlap):
                return False
        lengths = tuple(right-left for left, right in buf.ranges)
        if not self.supports(a[0], b[0], min(lengths), strong=True):
            return False
        identity = self.guard.identity
        identity.reference, identity.confirmation = a[0], b[0]
        identity.anchor_lengths = lengths
        identity.opening_used = True
        self.startup = (a[0], b[0])
        for (left, right), (v, overlap, voice, *details) in zip(buf.ranges, buf.results):
            evidence = (v, overlap, voice, right-left, *details[:2], "opening")
            self.matches.append((left, right, evidence, True))
            self.passed_samples += right-left
        return True

    def feed(self, data, vad, turn, final):
        if self.focus_error:
            self.cursor += len(data)//2
            return bytes(len(data))
        buf = self.capture
        if buf is None:
            return super().feed(data, vad, turn, final)
        total = len(buf.data)+len(data)
        try:
            if self.guard.during_playback:
                raise ValueError("Playback")
            buf.append(data)
            if not buf.plan(vad, final):
                return b""
            if not buf.inspect(self.guard.checks, final or total >= 12*RATE):
                return b""
            if not self.bind_opening(buf):
                raise ValueError("Multiple or unclear voices")
        except Exception as exc:
            self.focus_error = "unclear" if isinstance(exc, ValueError) else "unavailable"
            self.capture = None
            buf.clear()
            self.cursor = total//2
            return bytes(total)
        start, end = buf.ranges[0][0], buf.ranges[-1][1]
        original = bytes(buf.data)
        self.capture = None
        buf.clear()
        self.cursor = end
        self.vad_tail = np.frombuffer(original[2*max(start, end-8192):2*end], "<i2")
        return bytes(2*start)+original[2*start:2*end]+super().feed(original[2*end:], vad, turn, final)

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
        return dict(accepted=accepted, reference_ready=True, voice_match=False,
                    status="first_reply" if accepted else "unverified_speaker",
                    probe_ms=[e[3]//16 for e in evidence], model_scores=[],
                    caller_isolation=self.guard.isolation_status)
