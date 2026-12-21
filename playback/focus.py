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
