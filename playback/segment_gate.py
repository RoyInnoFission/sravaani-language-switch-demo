"""Optional input gate. Only resolved PCM enters the streaming decoder."""
from collections import deque
import json
import logging
import os
from time import monotonic
from uuid import uuid4

import numpy as np

from playback.voice_fusion import VoicePrint, original

RATE = 16000
MAX_WINDOW = RATE
HOLD = 3200
TIMEOUT = 1.2
FLUSH_BUDGET = .25


class SegmentGate:
    def __init__(self, guard):
        self.guard = guard
        self.wideband = os.getenv("SRAVAANI_CALLER_FUSION") == "wideband"
        self.minimum = 320*16
        self.feedback = None
        self.brief_support = None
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
                    approved = bool(clean and (self.wideband or max(raw) >= .30) and self.guard.corroborated([evidence]))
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
        if self.wideband:
            self.feedback = None if approved else reason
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
            enrolling = self.guard.identity.reference is None
            # End on a natural pause. Give a continuous enrollment phrase
            # more context without imposing a minimum phrase duration.
            limit = 1600*16 if self.wideband and enrolling else MAX_WINDOW
            length = min(limit, end-start)
            if length < limit and not final and len(regions) == 1 and len(self.buffer)-length < 2000:
                break
            queued = monotonic()
            future = None
            reason = "short"
            minimum = self.minimum if self.wideband else RATE * (.60 if enrolling else .44)
            if length >= minimum:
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
        if not self.wideband and self.guard.enrollment_only and len(hits) > 1:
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

    @staticmethod
    def agrees(a, b, samples, *, supporting=False):
        """Both encoders must support a wideband comparison."""
        if not all(isinstance(v, VoicePrint) and not v.telephone for v in (a, b)):
            return False
        raw = float(a.original @ b.original)
        joint = float(a.joint @ b.joint)
        secondary = float(a.joint[192:] @ b.joint[192:]) / .6
        # A VAD frame of extra silence must not introduce a threshold jump.
        progress = min(1., max(0., (samples/RATE - .6) / .8))
        limit = .30 + .13 * progress
        if supporting:
            limit -= .05
        return raw >= .10 and secondary >= .25 and joint >= limit

    def matches_caller(self, vector, length):
        identity = self.guard.identity
        anchors = (identity.reference, identity.confirmation)
        pairs = [(anchor, min(length, duration))
                 for anchor, duration in zip(anchors, identity.anchor_lengths, strict=True)]
        # Require one full match plus independent support from the other
        # anchor. Both encoders still have to agree for each comparison.
        return (any(self.agrees(a, vector, n) for a, n in pairs)
                and all(self.agrees(a, vector, n, supporting=True) for a, n in pairs))

    def decision(self, evidence, has_transcript):
        identity = self.guard.identity
        result = identity.decide(evidence, self.guard.status, during_playback=False, enroll=False)
        status = "insufficient_voice_evidence"
        accepted = False
        if not has_transcript:
            status = "no_transcript"
        elif evidence and self.guard.enrollment_only and identity.reference is None:
            status = self.enroll(identity, evidence, result)
            accepted = status == "reference_ready"
        elif evidence and not self.guard.enrollment_only and identity.reference is not None:
            accepted = all(self.guard.corroborated([e]) for e in evidence)
            status = "caller_match" if accepted else "unverified_speaker"
        if evidence:
            result["voice_activity_pct"] = round(100 * max(e[2] for e in evidence), 1)
        result.update(accepted=accepted, status=status, voice_match=accepted,
                      reference_ready=identity.reference is not None,
                      voice_scoring="wideband_fusion", caller_isolation="off",
                      probe_ms=[e[3]//16 for e in evidence])
        return result

    def enroll(self, identity, evidence, result):
        # The current reply cannot confirm itself. Compare every released
        # window to an independent earlier turn before freezing either anchor.
        vector, _, _, length, *_ = max(evidence, key=lambda e: e[3])
        if not isinstance(vector, VoicePrint) or vector.telephone:
            return "verification_unavailable"
        if identity.provisional_turn == (self.session, self.guard.turn):
            return "reference_pending"
        previous = identity.provisional
        if previous is not None:
            result["joint_similarity"] = round(float(previous.joint @ vector.joint), 3)
            if all(self.agrees(previous, e[0], min(identity.anchor_lengths[0], e[3])) for e in evidence):
                # Two very short acknowledgements can coincide across
                # speakers. Keep them private until a third reply agrees.
                if self.brief_support is not None:
                    support, duration = self.brief_support
                    self.brief_support = None
                    if not all(self.agrees(support, e[0], min(duration, e[3])) for e in evidence):
                        return "reference_mismatch"
                elif max(identity.anchor_lengths[0], length) < 500*16:
                    self.brief_support = (vector, length)
                    identity.provisional_turn = (self.session, self.guard.turn)
                    return "reference_brief"
                identity.reference, identity.confirmation = previous, vector
                identity.anchor_lengths = (identity.anchor_lengths[0], length)
                identity.provisional = None
                return "reference_ready"
        # Do not make a disputed multi-speaker turn the new provisional voice.
        if any(not self.agrees(vector, e[0], min(length, e[3])) for e in evidence):
            return "reference_ambiguous"
        identity.provisional_turn = (self.session, self.guard.turn)
        self.brief_support = None
        identity.provisional = vector
        identity.anchor_lengths = (length, length)
        return "reference_pending" if previous is None else "reference_mismatch"
