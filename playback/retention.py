"""Volatile diagnostic copy. No route from this buffer to assistant delivery."""
from collections import Counter, deque


class Ledger:
    def __init__(self, capacity=40*16000):
        if capacity <= 0:
            raise ValueError("Invalid capacity")
        self.capacity = capacity
        self.raw = bytearray(2*capacity)
        self.end = self.detected = self.forwarded = self.settled = 0
        self.duplicates = self.gaps = 0
        self.reasons = Counter()
        self.events = deque(maxlen=256)
        self.windows = []
        self.probability = None
        self.provisional = []

    def append(self, data):
        if len(data) % 2:
            raise ValueError("Incomplete PCM16")
        self.end += len(data)//2
        data = data[-len(self.raw):]
        i = (2*self.end-len(data)) % len(self.raw)
        take = min(len(data), len(self.raw)-i)
        self.raw[i:i+take] = data[:take]
        self.raw[:len(data)-take] = data[take:]

    def recover(self, start, end):
        if not max(0, self.end-self.capacity) <= start <= end <= self.end:
            raise ValueError("Outside retained audio")
        i = 2*(start % self.capacity)
        size = 2*(end-start)
        return bytes(self.raw[i:i+size] + self.raw[:max(0, i+size-len(self.raw))])

    def context(self, start, end):
        """Available review window only. Never cross an eviction or session edge."""
        if not max(0, self.end-self.capacity) <= start < end <= self.end:
            raise ValueError("Outside retained audio")
        return max(0, self.end-self.capacity, start-3840), min(self.end, end+3840)

    def ctc(self, start, end):
        # Count unique source samples across repeated preview/refinement windows.
        merged = []
        for a,b in sorted(self.windows + [(start,end)], key=lambda pair: pair[0]):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a,b])
        self.forwarded += sum(b-a for a,b in merged) - sum(b-a for a,b in self.windows)
        self.windows = merged

    def observe(self, base, n, regions):
        self.provisional = [(base+int(r["start"]), base+min(n,int(r["end"])))
                            for r in regions if r["start"] < n]

    def resolve(self, end, reason):
        if not self.settled <= end <= self.end:
            raise ValueError("Invalid stream clock")
        pos = self.settled
        for a,b in self.provisional:
            a, b = max(pos,a), min(end,b)
            if b <= a:
                continue
            if pos < a:
                self.events.append((pos,a,"no_vad"))
            self.events.append((a,b,reason))
            self.detected += b-a
            self.reasons[reason] += b-a
            pos = b
        if pos < end:
            self.events.append((pos,end,"no_vad"))
        self.provisional = []
        self.windows = [(a,b) for a,b in self.windows if b > end]
        self.settled = end

    def snapshot(self):
        return dict(captured=self.end, buffered=self.end-self.settled,
                    retained=min(self.capacity,self.end), detected=self.detected,
                    pending=self.provisional, ctc=self.forwarded, reasons=dict(self.reasons),
                    probability=self.probability, ledger=list(self.events)[-24:],
                    duplicates=self.duplicates, gaps=self.gaps,
                    review=[self.context(a,b) for a,b,k in list(self.events)[-24:]
                            if k != "no_vad" and a >= self.end-self.capacity])
