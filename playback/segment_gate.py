"""Optional input gate. Only resolved PCM enters the streaming decoder."""
from collections import deque
import json
import logging
import os
from time import monotonic
from uuid import uuid4

import numpy as np

from playback.voice_fusion import original

RATE = 16000
MAX_WINDOW = RATE
HOLD = 3200
TIMEOUT = 1.2
FLUSH_BUDGET = .25


class SegmentGate:
    def __init__(self, guard):
        self.guard = guard
        self.session = uuid4().hex
        self.trace = os.getenv("SRAVAANI_SEGMENT_TRACE") == "on"
        self.buffer = np.empty(0, dtype="<i2")
        self.cursor = 0
        self.pending = None
        self.matches = deque(maxlen=128)

    def resolve(self, job, output, wait, deadline):
        future, length, queued, turn, enrolling, reason = job
        evidence = scores = raw = overlap = voice = None
        approved = False
        if future is not None:
            if not wait and not future.done() and monotonic()-queued < TIMEOUT:
                return False
            try:
                expires = queued + TIMEOUT
                result = future.result(timeout=max(0., min(deadline, expires)-monotonic()))
                if getattr(future, "finished_at", monotonic()) > expires:
                    raise TimeoutError
                vector, overlap, voice, *details = result
                evidence = (vector, overlap, voice, length, *details[:2])
                identity = self.guard.identity
                reason = "uncertain"
                clean = (overlap is not None and overlap < .18 and voice is not None and voice >= .2
                         and (not details or details[0] is None or details[0] < .08)
                         and (len(details) < 2 or not details[1])
                         and (len(details) < 3 or details[2] is None or bool(details[2].solo)))
                if enrolling and identity.reference is None:
                    approved = bool(clean and voice >= .6)
                    if approved:
                        reason = "enrollment_only"
                elif not enrolling and identity.reference is not None:
                    scores = identity.anchor_scores(vector)
                    raw = identity.anchor_scores(original(vector))
                    # A telephone classifier can accept wideband impostors even
                    # when neither original ECAPA comparison supports a match.
                    approved = bool(clean and max(raw) >= .30 and self.guard.corroborated([evidence]))
                    reason = "match" if approved else "unverified"
            except TimeoutError:
                future.cancel()
                reason = "timeout"
            except Exception:
                reason = "unavailable"
                approved = False
        start, end = self.cursor, self.cursor + length
        if approved:
            self.matches.append((start, end, evidence, enrolling))
        if self.trace:
            logging.getLogger(__name__).warning("%s", json.dumps(dict(
                session=self.session, turn=turn, segment=start, speech=[start, end], probe=[start, end] if future is not None else [],
                queued=queued, completed=getattr(future, "finished_at", None), resolved=monotonic(),
                similarity=scores, ecapa=raw, confidence=voice, overlap=overlap, enrolling=enrolling,
                reason=reason, decoder=[start, end] if approved else [],
                authorized=[start, end] if approved and not enrolling else []), default=float))
        self.consume(length, output, approved)
        self.pending = None
        return True

    def consume(self, length, output, keep=False):
        output.extend(self.buffer[:length].tobytes() if keep else bytes(2*length))
        self.cursor += length
        self.buffer = self.buffer[length:]

    def feed(self, data, vad, turn, final):
        self.buffer = np.concatenate((self.buffer, np.frombuffer(data, dtype="<i2")))
        output = bytearray()
        deadline = monotonic()+FLUSH_BUDGET
        while len(self.buffer):
            if self.pending:
                if not self.resolve(self.pending, output, final or len(self.buffer) > 3*RATE, deadline):
                    break
                continue
            window = self.buffer[:2*RATE]
            if not np.any(window):
                self.consume(len(window), output)
                continue
            regions = vad(window)
            if not regions:
                count = min(len(self.buffer), 2*RATE) - (0 if final else HOLD)
                if count <= 0:
                    break
                self.consume(count, output)
                continue
            start, end = regions[0]["start"], regions[0]["end"]
            if start:
                self.consume(start, output)
            length = min(MAX_WINDOW, end-start)
            if length < MAX_WINDOW and not final and len(regions) == 1 and len(self.buffer)-length < 2000:
                break
            enrolling = self.guard.identity.reference is None
            queued = monotonic()
            future = None
            reason = "short"
            if length >= RATE * (.60 if enrolling else .44):
                reason = "flush_budget"
                if not final or queued < deadline:
                    reason = "busy"
                    try:
                        future = self.guard.checks.inspect_async(self.buffer[:length].tobytes(), enrolling=enrolling)
                    except RuntimeError:
                        reason = "shutdown"
            self.pending = (future, length, queued, turn, enrolling, reason)
        return bytes(output)

    def observe(self, base, regions):
        while self.matches and self.matches[0][1] <= base:
            self.matches.popleft()
        left, right = base + regions[0]["start"], base + regions[-1]["end"]
        hits = [(e, enrollment) for a, b, e, enrollment in self.matches if b > left and a < right]
        self.guard.evidence = [e for e, _ in hits]
        self.guard.enrollment_only = any(enrollment for _, enrollment in hits)
        self.guard.status = "checked" if hits else "short"
        if self.guard.enrollment_only and len(hits) > 1:
            # Do not pick a representative from mutually inconsistent windows.
            first = original(hits[0][0][0])
            if any(float(first @ original(e[0])) < .30 for e, _ in hits[1:]):
                self.guard.evidence = []
                self.guard.status = "ambiguous"

    def log_output(self, turn, base, result):
        if not self.trace:
            return
        logging.getLogger(__name__).warning("%s", json.dumps(dict(
            session=self.session, turn=turn, at=monotonic(), processed=self.cursor,
            released=[[round(row["start"]*RATE), round(row["end"]*RATE)] for row in result["committed"]],
            preview_context=[base, self.cursor] if result.get("live_preview") else [],
            interruption=result.get("verified_interruption", False),
            decisions=[(t["id"], t.get("speaker", {}).get("status"))
                       for t in result["turns"] + result["rejected_turns"]]), default=float))
