"""Resolve speaker ranges before updating any public recognition state."""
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
    adaptive = False
    opening_samples = RATE
    def __init__(self, guard):
        self.guard = guard
        self.wideband = os.getenv("SRAVAANI_CALLER_FUSION") == "wideband"
        self.progressive = os.getenv("SRAVAANI_FIRST_REPLY") == "on"
        self.opening = bool(self.progressive and not guard.during_playback
                            and not guard.identity.opening_used and guard.identity.reference is None
                            and guard.identity.provisional is None)
        self.attribution = None
        self.opening_pause = False
        self.first_job = None
        self.minimum = 320*16
        self.feedback = None
        self.playback_end = 0
        self.feedback_scores = None
        self.extra_anchors = ()
        self.brief_support = None
        self.session = uuid4().hex
        self.trace = os.getenv("SRAVAANI_SEGMENT_TRACE") == "on"
        self.buffer = np.empty(0, dtype="<i2")
        self.cursor = 0
        self.pending = None
        self.matches = deque(maxlen=128)
        self.retrying = False
        self.original_span = None

    @staticmethod
    def clean(overlap, voice, details):
        return (overlap is not None and overlap < .18 and voice is not None and voice >= .2
                 and (not details or details[0] is None or details[0] < .08)
                 and (len(details) < 2 or not details[1])
                 and (len(details) < 3 or details[2] is None or bool(details[2].solo)))

    def resolve(self, job, output, wait, deadline):
        future, length, queued, turn, enrolling, reason = job
        if (self.adaptive and self.wideband and future is None and reason in {"busy", "unavailable"}
                and self.original_span is not None and self.original_span[0] == self.cursor
                and not self.guard.during_playback and self.cursor >= self.playback_end
                and monotonic() < min(deadline, queued+.4)):
            # Keep the exact span private until the next packet. A retry cannot
            # borrow the following speaker's samples or reset the job deadline.
            if not self.retrying and not wait:
                self.retrying = True
                return False
            self.retrying = True
            try:
                future = self.guard.checks.inspect_async(
                    self.original_span[1], enrolling=enrolling,
                    check_edges=bool(self.attribution and not enrolling and length >= RATE*4//5),
                    wait=max(0., min(.05, deadline-monotonic())))
            except RuntimeError:
                reason = "shutdown"
            self.pending = (future, length, queued, turn, enrolling, reason)
        evidence = scores = raw = overlap = voice = None
        left, right = 0, length
        approved = False
        if future is not None:
            timeout = 2.0 if self.adaptive and self.wideband else TIMEOUT
            if not wait and not future.done() and monotonic()-queued < timeout:
                return False
            try:
                expires = queued + timeout
                result = future.result(timeout=max(0., min(deadline, expires)-monotonic()))
                if getattr(future, "finished_at", monotonic()) > expires:
                    raise TimeoutError
                vector, overlap, voice, *details = result
                evidence = (vector, overlap, voice, length, *details[:2])
                identity = self.guard.identity
                reason = "uncertain"
                clean = self.clean(overlap, voice, details)
                if self.adaptive:
                    self.collect_opening()
                    approved, reason = self.evaluate(vector, length, clean, voice)
                    if clean and enrolling and reason == "other" and self.cursor >= self.playback_end:
                        self.track_alternative(evidence)
                    if (approved and clean and enrolling and self.cursor >= self.playback_end
                            and len(details) >= 3 and reason == "match"):
                        self.probe_solo(evidence, details[2], self.buffer[:length])
                    if (self.wideband and not approved and reason == "other"
                            and identity.reference is not None and identity.confirmation is not None):
                        scores = [float(a.joint @ vector.joint)
                                  for a in (identity.reference, identity.confirmation)]
                    if not clean and (overlap or (len(details) >= 2 and details[1])):
                        separated = None
                        direct = self.use_separator(length, result)
                        if direct:
                            separated = self.separate_overlap(self.buffer[:length], result)
                        # If three stems are implausible, try the existing
                        # target extractor only when a prepared profile exists.
                        recovered = None
                        if not direct or (getattr(self, "classic_browser", False) and separated is None
                                          and monotonic() < min(deadline, queued+.4)):
                            recovered = self.recover(self.buffer[:length], result)
                        if recovered is not None:
                            isolated, verified = recovered
                            self.buffer = self.buffer.copy()
                            self.buffer[:length] = isolated
                            v, o, speech, confirmed, _, _ = verified
                            evidence = (v, o, speech, length, confirmed, False, "isolated")
                            approved, reason = True, "isolated"
                        elif self.wideband:
                            solo = None if separated is not None else self.solo_remainder(self.buffer[:length], result)
                            if solo is not None:
                                left, right, verified = solo
                                v, o, speech, confirmed, _, _ = verified
                                evidence = (v, o, speech, right-left, confirmed, False)
                                approved, reason = True, "verified_solo"
                            elif separated is not None:
                                isolated, verified = separated
                                self.buffer = self.buffer.copy()
                                self.buffer[:length] = isolated
                                v, o, speech, confirmed, _, _ = verified
                                evidence = (v, o, speech, length, confirmed, False, "separated")
                                approved, reason = True, "separated"
                elif enrolling and identity.reference is None:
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
                    if approved and self.attribution and len(details) > 3:
                        # Local speaker slots can stay unchanged through a
                        # handoff. Compare the edges to both caller anchors.
                        edges = details[3]
                        strengths = [max(float(anchor.joint @ p.joint)
                                         for anchor in (identity.reference, identity.confirmation))
                                     for p in edges]
                        if min(strengths) < .23 and max(strengths) >= .50:
                            side = int(strengths[1] > strengths[0])
                            size = RATE * 2 // 5
                            left, right = (length-size, length) if side else (0, size)
                            evidence = (edges[side], overlap, voice, size, *details[:2])
                            approved = self.guard.corroborated([evidence])
                            reason = "caller_edge" if approved else "uncertain_edge"
            except TimeoutError:
                future.cancel()
                reason = "timeout"
            except Exception:
                # An early transient worker failure gets one fresh submission
                # on the next packet, under the original absolute deadline.
                if (self.adaptive and self.wideband and not wait and not self.retrying
                        and evidence is None and self.original_span is not None
                        and not self.guard.during_playback and monotonic()-queued < .4):
                    self.pending = (None, length, queued, turn, enrolling, "unavailable")
                    self.retrying = True
                    return False
                reason = "unavailable"
                approved = False
        start, end = self.cursor, self.cursor + length
        if (self.adaptive or (enrolling and self.wideband)) and start < self.playback_end:
            approved, reason = False, "playback"
        if self.attribution:
            if enrolling and approved:
                prior = identity.provisional
                # Never let a clearly different fragment poison the whole
                # confirmation turn. Marginal evidence stays private until
                # the existing multi-fragment decision at the endpoint.
                if prior is not None and (not isinstance(vector, VoicePrint) or vector.telephone
                                          or float(prior.joint @ vector.joint) < .22):
                    approved, reason = False, "unverified"
                if self.opening and (prior is None or not self.agrees(
                        prior, vector, min(length, identity.anchor_lengths[0]))):
                    approved, reason = False, "uncertain"
            if approved and (left or right != length or reason in {"separated", "isolated"}):
                # A mixed CTC path cannot be safely trimmed at a token
                # center. Discard it and decode only the verified edge.
                self.attribution.resolve(start, end, False)
                try:
                    self.attribution.recognize(start+left, self.buffer[left:right].tobytes())
                except Exception:
                    self.attribution.failed += 1
            self.attribution.resolve(start+left, start+right, approved and not enrolling)
        if approved:
            if self.adaptive and reason == "match" and enrolling:
                self.stage_clip(evidence, self.buffer[:length])
            if self.adaptive and reason == "match" and not enrolling:
                self.note_clean(evidence, self.buffer[:length])
            self.matches.append((start+left, start+right, evidence, enrolling))
        if self.adaptive:
            self.record_span(start, end, left, right, reason, approved, evidence,
                             monotonic()-queued, self.retrying)
        self.retrying = False
        if self.adaptive and not approved:
            self.filtered.append((start, end, reason))
        if self.wideband or self.adaptive:
            self.feedback = None if approved else reason
            self.feedback_scores = None
            if (not approved and scores and self.progressive and not self.guard.during_playback
                    and isinstance(vector, VoicePrint)):
                self.feedback_scores = [round(float(v.joint @ vector.joint), 3)
                                        for v in (identity.reference, identity.confirmation)]
                if max(self.feedback_scores) >= .15:
                    self.feedback = "uncertain"
        if self.trace:
            logging.getLogger(__name__).warning("%s", json.dumps(dict(
                session=self.session, turn=turn, segment=start, speech=[start, end], probe=[start, end] if future is not None else [],
                queued=queued, completed=getattr(future, "finished_at", None), resolved=monotonic(),
                similarity=scores, ecapa=raw, confidence=voice, overlap=overlap, enrolling=enrolling,
                reason=reason, decoder=[start+left, start+right] if approved else [],
                # Downstream permission is known only after turn resolution.
                authorized=[]), default=float))
        if left:
            self.consume(left, output)
        self.consume(right-left, output, approved)
        if right < length:
            self.consume(length-right, output)
        self.pending = None
        self.original_span = None
        return True

    def consume(self, length, output, keep=False):
        output.extend(self.buffer[:length].tobytes() if keep else bytes(2*length))
        self.cursor += length
        self.buffer = self.buffer[length:] if length < len(self.buffer) else np.empty(0, dtype="<i2")

    def feed(self, data, vad, turn, final):
        if self.opening and not self.opening_pause:
            self.cursor += len(data)//2
            return data
        self.collect_opening()
        if self.guard.during_playback and not (self.adaptive and getattr(self.guard, "echo_controlled", False)):
            # Buffered PCM may be resolved after playback has already stopped.
            self.playback_end = self.cursor + len(self.buffer) + len(data)//2
        self.buffer = np.concatenate((self.buffer, np.frombuffer(data, dtype="<i2")))
        output = bytearray()
        deadline = monotonic()+(2 if self.adaptive else FLUSH_BUDGET)
        while len(self.buffer):
            if self.pending:
                # Drain a completed speech span before the following reply.
                # The opening still never waits on speaker work.
                backlog = self.pending[1] + HOLD if self.adaptive else 3*RATE
                if self.adaptive and self.wideband and not final:
                    # Absorb normal inference jitter without blocking ingestion.
                    backlog = self.pending[1] + RATE//2
                if not self.resolve(self.pending, output, final or len(self.buffer) > backlog, deadline):
                    break
                continue
            window = self.buffer[:2*RATE]
            if not np.any(window):
                self.consume(len(window), output)
                continue
            regions = self.speech_regions(vad, window) if self.adaptive else vad(window)
            if not regions:
                count = min(len(self.buffer), 2*RATE) - (0 if final else HOLD)
                if count <= 0:
                    break
                self.consume(count, output)
                continue
            start, end = regions[0]["start"], regions[0]["end"]
            if self.adaptive:
                # Keep a small onset margin, bounded by the previous consumed
                # interval. Re-running VAD on an exact cut can lose a syllable.
                start = max(0, start - 1280)
                if len(regions) > 1 or len(window)-end >= 2000 or final:
                    end = min(len(window), end+960, regions[1]["start"] if len(regions)>1 else len(window))
            if start:
                self.consume(start, output)
            enrolling = self.guard.identity.reference is None
            # End on a natural pause. Give a continuous enrollment phrase
            # more context without imposing a minimum phrase duration.
            limit = 1600*16 if self.wideband and enrolling else MAX_WINDOW
            if self.adaptive:
                limit = self.span_limit(end-start, final or len(regions) > 1 or
                                        (self.wideband and len(window)-end >= 2000))
            length = min(limit, end-start)
            if length < limit and not final and len(regions) == 1 and len(self.buffer)-length < 2000:
                break
            queued = monotonic()
            future = None
            reason = "short"
            minimum = self.minimum if self.wideband or self.adaptive else RATE * (.60 if enrolling else .44)
            if (self.adaptive and self.wideband and not self.guard.during_playback
                    and (not enrolling or self.guard.identity.provisional is not None)):
                minimum = RATE//5
            if (self.adaptive and self.wideband and not final and length < minimum
                    and len(regions) == 1 and len(self.buffer)-length < HOLD+1600):
                # One more VAD look with up to 300 ms of right context. Never
                # concatenate disjoint speech or inherit an adjacent identity.
                break
            # One immutable source window, separate from any isolated waveform.
            # Snapshot starts after VAD pre-roll. No future owns mutable PCM.
            assert 0 < length <= 2*RATE
            source = self.buffer[:length].tobytes()
            self.original_span = (self.cursor, source)
            if length >= minimum:
                reason = "flush_budget"
                if not final or queued < deadline:
                    reason = "busy"
                    try:
                        options = {}
                        if self.adaptive and self.wideband:
                            # Live packets get a deferred retry instead of a
                            # 150 ms admission stall. Flush shares one budget.
                            options["wait"] = max(0., min(.15, deadline-monotonic())) if final else 0.
                        if self.attribution and not enrolling and length >= RATE * 4 // 5:
                            options["check_edges"] = True
                        future = self.guard.checks.inspect_async(source,
                                                                enrolling=enrolling, **options)
                    except RuntimeError:
                        reason = "shutdown"
            self.pending = (future, length, queued, turn, enrolling, reason)
            if self.attribution:
                try:
                    self.attribution.recognize(self.cursor, source)
                except Exception:
                    # An optional hypothesis must never authorize a span.
                    # Fall back to verified audio for the normal ASR pass.
                    self.attribution.failed += 1
        return bytes(output)

    def observe(self, base, regions):
        while self.matches and self.matches[0][1] <= base:
            self.matches.popleft()
        left, right = base + regions[0]["start"], base + regions[-1]["end"]
        hits = [(e, enrollment) for a, b, e, enrollment in self.matches if b > left and a < right]
        self.guard.evidence = [e for e, _ in hits]
        self.guard.enrollment_only = any(enrollment for _, enrollment in hits)
        self.guard.status = "checked" if hits else "short"
        if not self.adaptive and not self.wideband and self.guard.enrollment_only and len(hits) > 1:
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

    @classmethod
    def consensus(cls, anchor, duration, probes):
        """Aggregate clean fragments while vetoing unsupported individual audio."""
        if not probes or not all(isinstance(p, VoicePrint) and not p.telephone
                                 for p in [anchor, *(v for v, _ in probes)]):
            return False
        if all(cls.agrees(anchor, p, min(n, duration)) for p, n in probes):
            return True
        if len(probes) < 2 or duration < 800*16:
            return False
        scores = []
        for p, n in probes:
            raw = float(anchor.original @ p.original)
            secondary = float(anchor.joint[192:] @ p.joint[192:]) / .6
            joint = float(anchor.joint @ p.joint)
            if raw < .10 or secondary < .16 or joint < .22:
                return False
            scores.append(joint)
        return sum(scores)/len(scores) >= .34

    def matches_caller(self, vector, length):
        identity = self.guard.identity
        anchors = (identity.reference, identity.confirmation)
        pairs = [(anchor, min(length, duration))
                 for anchor, duration in zip(anchors, identity.anchor_lengths, strict=True)]
        # Require one full match plus independent support from the other
        # anchor. Both encoders still have to agree for each comparison.
        if (any(self.agrees(a, vector, n) for a, n in pairs)
                and all(self.agrees(a, vector, n, supporting=True) for a, n in pairs)):
            return True
        if not self.progressive or not self.extra_anchors:
            return False
        # An extra anchor may support one original, never replace both.
        return (any(self.agrees(a, vector, n) for a, n in pairs)
                and all(float(a.joint @ vector.joint) >= .20 for a, _ in pairs)
                and any(self.agrees(a, vector, min(n, length)) for a, n in self.extra_anchors))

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
                      reference_count=(2 + len(self.extra_anchors) if identity.reference is not None
                                       else int(identity.provisional is not None)),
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
            probes = [(e[0], e[3]) for e in evidence]
            duration = identity.anchor_lengths[0]
            scores = [round(float(previous.joint @ p.joint), 3) for p, _ in probes]
            result["fragment_scores"] = scores
            consistent = (self.consensus(previous, duration, probes) if self.progressive else
                          all(self.agrees(previous, p, min(duration, n)) for p, n in probes))
            if consistent:
                # Two very short acknowledgements can coincide across
                # speakers. Keep them private until a third reply agrees.
                if self.brief_support is not None:
                    support, brief_length = self.brief_support
                    self.brief_support = None
                    if not all(self.agrees(support, e[0], min(brief_length, e[3])) for e in evidence):
                        return "reference_mismatch"
                elif max(identity.anchor_lengths[0], length) < 500*16:
                    self.brief_support = (vector, length)
                    identity.provisional_turn = (self.session, self.guard.turn)
                    return "reference_brief"
                if self.progressive:
                    vector, length = max(probes, key=lambda item: float(previous.joint @ item[0].joint))
                    self.extra_anchors = tuple((p, n) for p, n in probes if p is not vector
                                               and self.agrees(previous, p, min(n, duration))
                                               and self.agrees(vector, p, min(n, length)))[:2]
                identity.reference, identity.confirmation = previous, vector
                identity.anchor_lengths = (identity.anchor_lengths[0], length)
                identity.provisional = None
                return "reference_ready"
            if self.progressive:
                return "reference_mismatch" if max(scores) < .15 else "reference_uncertain"
        # Do not make a disputed multi-speaker turn the new provisional voice.
        if any(not self.agrees(vector, e[0], min(length, e[3])) for e in evidence):
            return "reference_ambiguous"
        identity.provisional_turn = (self.session, self.guard.turn)
        self.brief_support = None
        identity.provisional = vector
        identity.anchor_lengths = (length, length)
        return "reference_pending" if previous is None else "reference_mismatch"

    def observe_opening(self, pcm, regions, base, final=False):
        """Use the first eligible contiguous region without waiting for it."""
        if self.attribution and self.first_job and len(pcm)-regions[-1]["end"] >= RATE//8:
            self.opening_pause = True
        if self.first_job or self.opening_pause or self.guard.during_playback:
            return
        minimum = RATE//5 if self.adaptive and self.wideband else self.minimum
        region = next((r for r in regions if not r.get("tentative")
                       and r["end"]-r["start"] >= minimum), None)
        if region is None:
            return
        start = region["start"]
        end = min(region["end"], len(pcm), start + self.opening_samples)
        length = end - start
        if length < minimum:
            return
        if not final and length < self.opening_samples and len(pcm) - end < RATE//8:
            return
        try:
            queued = monotonic()
            future = self.guard.checks.inspect_async(pcm[start:end].tobytes(), enrolling=True)
            if future is not None:
                self.first_job = (future, queued, length, self.guard.turn, base + end)
                if self.attribution and len(pcm)-regions[-1]["end"] >= RATE//8:
                    self.opening_pause = True
        except RuntimeError:
            pass

    def collect_opening(self):
        if not self.first_job:
            return
        future, queued, length, turn, _ = self.first_job
        timeout = 2.0 if self.adaptive and self.wideband else TIMEOUT
        if not future.done() and monotonic() - queued < timeout:
            return
        self.first_job = None
        identity = self.guard.identity
        if (not future.done() or getattr(future, "finished_at", monotonic()) > queued + timeout
                or identity.reference is not None or identity.provisional is not None):
            # The job was captured before playback. Playback at collection
            # time alone says nothing about its source audio.
            return
        try:
            vector, overlap, voice, *details = future.result()
        except Exception:
            return
        if (not self.clean(overlap, voice, details) or voice < .6
                or not isinstance(vector, VoicePrint) or vector.telephone == self.wideband):
            return
        if self.wideband or self.adaptive:
            identity.provisional = vector
            identity.provisional_turn = (self.session, turn)
            identity.anchor_lengths = (length, length)
        elif len(details) >= 2:
            identity.enroll([(vector, overlap, voice, length, *details[:2])])

    def finish_opening(self, has_transcript):
        self.opening = False
        identity = self.guard.identity
        identity.opening_used = True
        if has_transcript and not self.guard.during_playback:
            self.collect_opening()
            return dict(accepted=True, status="first_reply", voice_match=False,
                        reference_ready=False, caller_isolation="off",
                        learning="sample" if identity.provisional is not None else
                        "pending" if self.first_job else "insufficient")
        self.first_job = None
        return dict(accepted=False, status="unverified_interruption" if self.guard.during_playback
                    else "no_transcript", voice_match=False, reference_ready=False)
