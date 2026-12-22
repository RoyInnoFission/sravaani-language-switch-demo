"""Opt-in offline verification instrumentation. No live assistant integration."""
from collections import Counter
from concurrent.futures import wait
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic

from playback.speech_check import MIN_BRIEF_PROBE, MIN_PROBE, PROBE_SIZE, RATE, SpeakerGuard

BUDGETS = (0, 100, 200, 300, 500)


def window(pcm, regions):
    end = min(len(pcm), regions[-1]["end"])
    start = max(regions[0]["start"], end - PROBE_SIZE)
    voiced = sum(max(0, min(end,r["end"])-max(start,r["start"])) for r in regions)
    # Same real context as a paused brief probe, clipped to available audio.
    left = max(0, start-RATE//20) if voiced < RATE else start
    right = min(len(pcm), end+RATE//16) if voiced < RATE else end
    return left, right, voiced


class ShadowGuard(SpeakerGuard):
    def __init__(self, checks, identity, budget):
        super().__init__(checks, identity, require_match=True)
        if budget is not None and budget not in BUDGETS:
            raise ValueError("Unsupported wait budget")
        self.budget = budget  # None reproduces the baseline.
        self.stats = Counter()
        self.outcomes = {}
        self.inputs = {}

    def observe(self, turn, pcm, regions, base):
        super().observe(turn, pcm, regions, base)
        if self.status == "busy":
            self.stats["occupied_observations"] += 1

    def close_probe(self, turn, pcm, regions, base, eos, draft):
        left,right,n = window(pcm,regions)
        minimum = MIN_PROBE if self.identity.reference is None else MIN_BRIEF_PROBE
        self.collect()
        if self.turn != turn:
            raise ValueError("Wrong speaker turn")
        eligible = n >= minimum
        if not self.evidence and self.future is None:
            why = ("worker_busy" if self.status=="busy" else "worker_error" if self.status=="unavailable"
                   else "too_short" if not eligible else "eligible_unscheduled")
        elif not self.evidence:
            why = "in_flight"
        else:
            why = "complete"
        self.stats["at_close_"+why] += 1
        if (eos and self.budget is not None and eligible and self.future is None
                and not self.evidence and self.probe_end is None and not self.during_playback):
            self.future = self.checks.inspect_async(pcm[left:right].tobytes(),
                                                    enrolling=self.identity.reference is None)
            if self.future is None:
                self.status = "busy"
                self.stats["eos_busy"] += 1
            else:
                self.probe_start = base+left
                self.probe_end = base+min(len(pcm), regions[-1]["end"])
                self.probe_size = n
                self.status = "pending"
                self.stats["eos_submitted"] += 1
        if self.future is not None and self.budget:
            self.stats["waited"] += 1
            _,pending = wait([self.future],timeout=self.budget/1000)
            if pending:
                self.stats["deadline"] += 1
            self.collect()
        if draft and n >= MIN_BRIEF_PROBE and not self.during_playback:
            self.inputs[turn] = (base+left,base+right,n,pcm[left:right].tobytes(),draft)

    def decision(self, turn, **kwargs):
        result = super().decision(turn,**kwargs)
        self.outcomes[turn] = ("complete" if self.evidence else "pending" if self.future is not None
                               else self.status)
        return result


@dataclass(frozen=True)
class Draft:
    session: object
    clip: int
    start: int
    end: int
    voiced: int
    pcm: bytes = field(repr=False)
    text: str = field(repr=False)
    created: float = field(default_factory=monotonic)


class Provisional:
    """One owner, bounded lifetime and size. No retrieval or delivery API."""
    def __init__(self, owner, limit=8, ttl=90):
        if owner is None or not 1 <= limit <= 32 or not 0 < ttl <= 300:
            raise ValueError("Invalid retention limits")
        self.owner, self.limit, self.ttl = owner,limit,ttl
        self.pending = []
        self.lock = Lock()
        self.closed = False
        self.last = (-1,-1)

    def expire(self):
        now = monotonic()
        self.pending = [d for d in self.pending if 0 <= now-d.created < self.ttl]

    def hold(self,d):
        with self.lock:
            self.expire()
            if (self.closed or d.session is not self.owner or not d.text or len(d.text)>4096
                    or not isinstance(d.pcm,bytes) or d.start<0 or d.clip<0
                    or not MIN_BRIEF_PROBE <= d.voiced <= d.end-d.start <= PROBE_SIZE
                    or len(d.pcm)!=2*(d.end-d.start) or (d.clip,d.start)<=self.last
                    or not 0 <= monotonic()-d.created < self.ttl):
                return False
            self.last = (d.clip,d.start)
            self.pending.append(d)
            self.pending = self.pending[-self.limit:]
            return True

    def reconsider(self,owner,anchors,verify):
        # Consume once under the lock, even if verification fails. No text leaves here.
        with self.lock:
            self.expire()
            if (self.closed or owner is not self.owner or len(set(anchors))!=2
                    or len(anchors)!=2):
                return 0,0
            batch,self.pending = self.pending,[]
            eligible = [d for d in batch if d.clip not in anchors and d.clip < max(anchors)]
            return len(eligible),sum(bool(verify(d.pcm,d.voiced)) for d in eligible)

    def clear(self):
        with self.lock:
            self.pending.clear()
            self.closed = True
