"""Near-silent PCM intervals on the original capture clock."""
from collections import deque

import numpy as np


class SilenceTracker:
    def __init__(self, rate, *, history_size=512):
        self.rate = rate
        self.min_samples = rate // 1000
        self.threshold = 58  # About -55 dBFS on signed 16-bit PCM.
        self.position = self.total = self.dropped_until = 0
        self.open_start = None
        self.history = deque(maxlen=history_size)

    def describe(self, start, end):
        scale = 1000 / self.rate
        return {"start_ms": start * scale, "end_ms": end * scale, "duration_ms": (end - start) * scale}

    def feed(self, samples, final=False):
        recorded = []

        def close(start, end):
            if end - start <= self.min_samples:
                return
            if len(self.history) == self.history.maxlen:
                self.dropped_until = self.history[0][1]
            self.history.append((start, end))
            recorded.append(self.describe(start, end))
            self.total += 1

        if len(samples):
            quiet = (samples >= -self.threshold) & (samples <= self.threshold)
            edges = np.flatnonzero(np.diff(quiet, prepend=False, append=False))
            previous_start = self.open_start
            self.open_start = None
            if previous_start is not None and not quiet[0]:
                close(previous_start, self.position)
            for left, right in zip(edges[::2], edges[1::2]):
                start = previous_start if left == 0 and previous_start is not None else self.position + int(left)
                if right == len(samples):
                    self.open_start = start
                else:
                    close(start, self.position + int(right))
            self.position += len(samples)
        if final and self.open_start is not None:
            close(self.open_start, self.position)
            self.open_start = None
        ongoing = None
        if self.open_start is not None and self.position - self.open_start > self.min_samples:
            ongoing = self.describe(self.open_start, self.position)
        return {"intervals": recorded[-512:], "total": self.total, "ongoing": ongoing}

    def within(self, start, end):
        intervals = [self.describe(max(start, left), min(end, right)) for left, right in self.history
                     if min(end, right) - max(start, left) > self.min_samples]
        if self.open_start is not None:
            left = max(start, self.open_start)
            right = min(end, self.position)
            if right - left > self.min_samples:
                intervals.append(self.describe(left, right))
        return {"intervals": intervals, "truncated": start < self.dropped_until}
