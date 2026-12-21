"""Start immediately, then screen fragments against independent caller turns."""
from collections import deque

import numpy as np

from playback.segment_gate import RATE, SegmentGate
from playback.voice_fusion import VoicePrint


class AdaptiveGate(SegmentGate):
    adaptive = True
    opening_samples = RATE * 3 // 2

    def __init__(self, guard):
        super().__init__(guard)
        self.progressive = True
        self.candidate = None
        self.endpoint_holds = self.endpoint_cancellations = 0
        self.filtered = deque(maxlen=96)
        self.last_mismatch = None
        self.other_examples = deque(maxlen=24)
        self.alternatives = deque(maxlen=3)
        self.selection_required = False
        self.classic_browser = False
        self.track_seq = 0
        self.current_track = None
        self.corroborated_others = deque(maxlen=128)
        self.solo_job = None
        self.supporting_turns = deque(maxlen=3)
        self.opening_examples = deque(maxlen=3)
        self.opening_weights = deque(maxlen=3)
        self.extra_job = None
        self.sampled_until = 0
        self.latest_comparison = None
        self.last_probe = None
        self.retried_samples = self.recovered_samples = self.uncertain_samples = 0
        self.passed_samples = self.other_samples = 0
        self.spans = deque(maxlen=128)
        self.voice_examples = deque(maxlen=6)
        self.pending_clips = deque(maxlen=6)
        self.vad_tail = np.empty(0, dtype="<i2")
        identity = guard.identity
        self.opening = not identity.opening_used and identity.reference is None and identity.provisional is None
        self.first_job = getattr(identity, "pending_opening", None)
        self.opening_session = getattr(identity, "opening_session", self.session)

    def feed(self, data, vad, turn, final):
        if self.guard.during_playback and (self.guard.identity.reference is None or not getattr(self.guard, "echo_controlled", False)):
            # Keep captured playback out of both provisional learning and ASR.
            data = bytes(len(data))
        # An accelerated gateway can finish a turn while its first probe
        # still owns the sole worker. Buffer the next span until it completes.
        if self.extra_job:
            self.collect_extra()
        if not self.opening and self.first_job:
            self.collect_opening()
            if self.first_job:
                self.buffer = np.concatenate((self.buffer, np.frombuffer(data, dtype="<i2")))
                if not final and len(self.buffer) < 2*RATE:
                    return b""
                try:
                    self.first_job[0].result(timeout=.5)
                except Exception:
                    pass
                self.collect_opening()
                data = b""
        return super().feed(data, vad, turn, final)

    def record_span(self, start, end, left, right, reason, kept, evidence, elapsed, retry):
        score = self.model_scores(evidence[0]) if evidence else None
        self.latest_comparison = dict(score, kept=kept, end_ms=end//16) if score else None
        size = end-start
        passed = right-left if kept else 0
        self.passed_samples += passed
        if retry:
            self.retried_samples += size
        if kept and (retry or reason in {"verified_solo", "isolated", "separated"}):
            self.recovered_samples += passed
        if reason in {"other", "competing_voice"}:
            self.other_samples += size
        elif reason != "playback":
            self.uncertain_samples += size-passed
        track = self.current_track if reason == "other" else None
        self.current_track = None
        self.last_probe = dict(track=track, start=start, end=end, reason=reason, retry=retry,
                               decoder=[start+left, start+right] if kept else [],
                               overlap=float(evidence[1]) if evidence and evidence[1] is not None else None,
                               elapsed_ms=round(1000*elapsed))
        if reason == "other" and self.guard.identity.reference is None:
            self.last_probe["provisional_mismatch"] = True
        self.spans.append(self.last_probe)

    def timing(self):
        identity = self.guard.identity
        return dict(endpoint_holds=self.endpoint_holds, endpoint_cancellations=self.endpoint_cancellations,
                    pending_endpoint=self.candidate, buffered_ms=len(self.buffer)//16, passed_ms=self.passed_samples//16,
                    uncertain_ms=self.uncertain_samples//16, other_ms=self.other_samples//16,
                    recovered_ms=self.recovered_samples//16, retried_ms=self.retried_samples//16,
                    anchor_ms=sum(identity.anchor_lengths)//16 if identity.reference is not None else 0,
                    references=2 if identity.reference is not None else 0,
                    provisional=int(identity.provisional is not None), probe=self.last_probe,
                    alternate_profiles=len(self.alternatives), selection_required=self.selection_required)

    def consume(self, length, output, keep=False):
        # Only VAD sees prior context. The speaker model and ASR receive each
        # interval exactly once, with no inherited match across a handoff.
        if length:
            self.vad_tail = self.buffer[max(0, length-8192):length].copy() if keep else self.vad_tail[:0]
        super().consume(length, output, keep)

    def speech_regions(self, vad, window):
        regions = vad(window)
        if not self.wideband or not len(self.vad_tail) or regions or len(window) < self.minimum:
            return regions
        # A packet can start halfway through a word. Only repair the onset
        # when the contextual detector actually sees a continuous crossing.
        left = len(self.vad_tail)
        prior = vad(np.concatenate((self.vad_tail, window)))
        crossing = next((r for r in prior if r["start"] < left < r["end"] and not r.get("tentative")), None)
        if not crossing:
            return regions
        return [dict(start=0, end=crossing["end"]-left)]

    def span_limit(self, duration, ended):
        limit = self.opening_samples
        if self.wideband and self.guard.identity.reference is not None:
            if limit <= duration < limit+self.minimum and ended:
                return duration
        return duration//2 if ended and limit < duration < limit+self.minimum else limit

    def unresolved_tail(self, previous, boundary):
        # The detector measures target inactivity. A weak provisional
        # comparison cannot convert source speech into physical silence.
        for start, end, reason in reversed(self.filtered):
            if end <= previous:
                break
            if start >= boundary or reason in {"competing_voice", "playback"}:
                continue
            if reason != "other" or self.guard.identity.reference is None:
                return True
        return False

    def candidate_boundary(self, previous, boundary, available, final=False):
        if self.candidate and self.candidate[0] != previous:
            self.endpoint_cancellations += 1
            self.candidate = None
        if boundary is None or previous is None or final:
            self.candidate = None
            return boundary
        if not self.unresolved_tail(previous, boundary):
            self.candidate = None
            return boundary
        if self.candidate is None:
            self.endpoint_holds += 1
            self.candidate = (previous, boundary, boundary+RATE//3)
        if available < self.candidate[2]:
            return None
        self.candidate = None
        return boundary

    def revise_endpoint(self, previous, boundary, available):
        if previous is None or available >= boundary+RATE//3:
            return boundary
        return None if self.unresolved_tail(previous, boundary) else boundary

    def omissions(self, start, end):
        """Report only filtered candidate spans inside the completed turn."""
        return [dict(start_ms=max(a, start)//16, end_ms=min(b, end)//16, reason=why)
                for a, b, why in self.filtered if b > start and a < end]

    def observe_opening(self, pcm, regions, base, final=False):
        if not self.wideband or self.guard.during_playback:
            return super().observe_opening(pcm, regions, base, final)
        self.collect_opening()
        identity = self.guard.identity
        if identity.provisional is None:
            super().observe_opening(pcm, regions, base, final)
            if self.first_job:
                self.sampled_until = self.first_job[-1]
            return
        # Additional windows never delay a reply or confirm the opening turn.
        if final or self.extra_job or len(self.opening_examples) >= 3:
            return
        for region in regions:
            start = max(region["start"], self.sampled_until - base)
            end = min(start + self.opening_samples, region["end"], len(pcm))
            if region.get("tentative") or end-start < RATE//2:
                continue
            if end-start < self.opening_samples and len(pcm)-end < RATE//8:
                continue
            try:
                future = self.guard.checks.inspect_async(pcm[start:end].tobytes(), enrolling=True)
            except RuntimeError:
                return
            if future is not None:
                self.extra_job = (future, identity.provisional, end-start)
                self.sampled_until = base+end
            break

    def collect_extra(self):
        if not self.extra_job or not self.extra_job[0].done():
            return
        future, first, length = self.extra_job
        self.extra_job = None
        if first is not self.guard.identity.provisional or self.guard.during_playback:
            return
        try:
            v, overlap, voice, *details = future.result()
        except Exception:
            return
        if (isinstance(v, VoicePrint) and not v.telephone and self.clean(overlap, voice, details)
                and overlap < .05 and voice >= .7 and self.supports(first, v, length, strong=True)):
            self.opening_examples.append(v)
            self.opening_weights.append(self.quality(voice, overlap, length))

    def collect_opening(self):
        self.collect_extra()
        identity = self.guard.identity
        job = self.first_job
        prior = identity.provisional
        super().collect_opening()
        if job and prior is None and identity.provisional is not None:
            identity.provisional_turn = (self.opening_session, job[3])
        identity.pending_opening = self.first_job
        identity.opening_session = self.opening_session

    def finish_opening(self, has_transcript):
        result = super().finish_opening(has_transcript)
        if not result["accepted"]:
            self.extra_job = None
            self.opening_examples.clear()
            self.opening_weights.clear()
            self.guard.identity.opening_used = False
            self.opening = True
        return result

    def supports(self, anchor, probe, samples, strong=False):
        raw = float(anchor.original @ probe.original)
        joint = float(anchor.joint @ probe.joint)
        if probe.telephone:
            return raw >= (.30 if strong else .22) and joint >= (.48 if strong else .41)
        short = samples < RATE
        secondary = float(anchor.joint[192:] @ probe.joint[192:]) / .6
        return (raw >= (.14 if strong else .09) and secondary >= (.24 if strong else .16)
                and joint >= ((.31 if short else .36) if strong else (.23 if short else .27)))

    def stage_clip(self, evidence, samples):
        # Keep the exact waveform only until this confirmation turn resolves.
        if (self.wideband and not self.guard.during_playback and evidence[1] < .05
                and evidence[2] >= .7 and not any(evidence[4:6]) and len(samples) >= RATE//2):
            self.pending_clips.append((evidence, samples.copy()))

    def note_clean(self, evidence, samples):
        """Accumulate only confirmed, non-overlapping, independent source spans."""
        identity = self.guard.identity
        if (getattr(identity, "extraction", None) is not None or self.guard.during_playback
                or evidence[1] >= .05 or evidence[2] < .7 or len(samples) < RATE//2
                or any(evidence[4:6]) or len(evidence) > 6):
            return
        if not all(self.supports(a, evidence[0], len(samples), strong=True)
                   for a in (identity.reference, identity.confirmation)):
            return
        self.add_clean_audio(samples)

    def add_clean_audio(self, samples):
        identity = self.guard.identity
        from playback.caller_isolation import isolation_available, ENROLLMENT
        if not isolation_available():
            return
        clips = getattr(identity, "clean_clips", [])
        clips.append(samples.copy())
        identity.clean_clips = clips
        if sum(map(len, clips)) >= 3*RATE:
            from playback.target_speaker import Profile
            from playback.caller_isolation import prepare_reference
            from playback.speaker_tracks import enroll_track

            def prepare(anchors, audio):
                return Profile(anchors, prepare_reference([audio]), enroll_track(audio))

            audio = np.concatenate(clips)[:3*RATE]
            identity.clean_clips = []
            identity.extraction = ENROLLMENT.submit(prepare, (identity.reference, identity.confirmation), audio)

    def solo_remainder(self, samples, source):
        """Rescore only a continuous solo region outside detected overlap."""
        if (not self.wideband or self.guard.during_playback or self.guard.identity.reference is None
                or not source or len(source) < 6 or not source[5] or not source[5].overlap):
            return None
        activity = source[5]
        # Never bridge two solo runs across an overlap.
        runs = [(a, b) for a, b in activity.solo if 0 <= a < b <= len(samples)
                and b-a >= RATE//2
                and all(b <= left or a >= right for left, right in activity.overlap)]
        if not runs:
            return None
        a, b = max(runs, key=lambda span: span[1]-span[0])
        from playback.target_speaker import bounded, clean
        try:
            result = bounded(self.guard.checks, self.guard.checks.inspect_guard,
                             samples[a:b].tobytes(), timeout=1.)
            if not clean(result, enrollment=True) or not self.opening_match(result[0], b-a):
                return None
            if not self.matches_caller(result[0], b-a):
                return None
            return a, b, result
        except Exception:
            return None

    def use_separator(self, length, source):
        import os
        identity = self.guard.identity
        return (self.wideband and not self.guard.during_playback and identity.reference is not None
                and identity.confirmation is not None and length >= RATE
                and os.getenv("SRAVAANI_SEPFORMER") == "on"
                and max(source[1] or 0., source[3] or 0.) >= .12)

    def separate_overlap(self, samples, source):
        identity = self.guard.identity
        if not self.use_separator(len(samples), source):
            return None
        from playback.target_speaker import bounded
        from playback.separate import isolate
        try:
            return bounded(self.guard.checks, isolate, self.guard.checks, samples.copy(),
                           (identity.reference, identity.confirmation),
                           tuple(v for _, v in self.voice_examples), timeout=2.)
        except Exception:
            self.feedback = "unavailable"
            return None

    def recover(self, samples, source):
        """Only an isolated, independently verified waveform can rescue overlap."""
        identity = self.guard.identity
        job = getattr(identity, "extraction", None)
        if job is None or not job.done() or self.guard.during_playback:
            return None
        from playback.target_speaker import TargetGate, bounded
        try:
            if not hasattr(self, "separator"):
                gate = TargetGate(self.guard)
                gate.bind(job.result())
                gate.fifo = getattr(identity, "overlap_history", gate.fifo)
                self.separator = gate
            result, _, _, history = bounded(self.guard.checks, self.separator.analyze,
                                             samples.tobytes(), source, timeout=2.5)
            self.separator.fifo = identity.overlap_history = history
            if result and self.matches_caller(result[1][0], len(samples)):
                return result
        except Exception:
            self.feedback = "unavailable"
        return None

    @staticmethod
    def quality(voice, overlap, samples):
        # Cap duration influence so a long phrase cannot dominate a profile.
        return voice * (1-overlap) * min(1., samples/RATE)**.5

    @classmethod
    def rank(cls, evidence):
        return cls.quality(evidence[2], evidence[1], evidence[3])

    def model_scores(self, vector, first=None):
        identity = self.guard.identity
        if first is None:
            first = identity.reference if identity.reference is not None else identity.provisional
        if (not self.wideband or not isinstance(first, VoicePrint)
                or not isinstance(vector, VoicePrint) or self.guard.during_playback):
            return None
        return dict(ecapa=round(float(first.original @ vector.original), 3),
                    wespeaker=round(float(first.joint[192:] @ vector.joint[192:]) / .6, 3),
                    combined=round(float(first.joint @ vector.joint), 3))

    def profile_support(self, first, vector, length):
        # Keep the original speaker fixed. A new phrase needs evidence from
        # both encoders against the opening AND the pooled voice profile.
        from playback.voice_fusion import combine
        examples = [*self.opening_examples, *(v for turn, v, _ in self.supporting_turns
                                              if turn != self.guard.turn)]
        if (not examples or length < RATE//2 or self.guard.during_playback
                or float(first.original @ vector.original) < .08
                or float(first.joint[192:] @ vector.joint[192:]) < .6*.13
                or float(first.joint @ vector.joint) < .18):
            return False
        # Pool each encoder separately for caption support only. Neither
        # the trusted anchors nor the action decision use this centroid.
        weights = [1., *self.opening_weights]
        members = [(v, weights[i] if i < len(weights) else 1.)
                   for i, v in enumerate([first, *examples])]
        raw = sum(w*v.original for v, w in members)
        secondary = sum(w*v.joint[192:] for v, w in members)
        if min(np.linalg.norm(raw), np.linalg.norm(secondary)) < 1e-6:
            return False
        profile = combine(raw / np.linalg.norm(raw), secondary, None)
        return (self.supports(profile, vector, length, strong=True)
                and any(self.supports(v, vector, length) for v in examples))

    def provisional_support(self, vector, length):
        """Keep a plausible caption while the first sample is still uncertain."""
        identity = self.guard.identity
        prior = identity.provisional
        n = identity.anchor_lengths[0]
        if self.wideband and length < self.minimum:
            return self.opening_match(vector, length)
        if self.supports(prior, vector, min(n, length)):
            return True
        if not self.wideband or length < RATE//2 or self.guard.during_playback:
            return False
        if self.profile_support(prior, vector, length):
            return True
        # Supplementary matches can restore captions, never grant permission
        # for assistant actions or replace the original sample.
        return (float(prior.joint @ vector.joint) >= .15
                and float(prior.original @ vector.original) >= .06
                and any(turn != self.guard.turn and self.supports(v, vector, min(size, length), strong=True)
                        for turn, v, size in self.supporting_turns))

    def corroborate_turns(self, evidence):
        """Confirm weak opening agreement only with another independent reply."""
        identity = self.guard.identity
        first, n = identity.provisional, identity.anchor_lengths[0]
        if not self.wideband or self.guard.during_playback or not all(
                self.supports(first, e[0], min(n, e[3])) for e in evidence):
            return False
        clean = [e for e in evidence if e[3] >= RATE//2 and e[1] < .08 and e[2] >= .6
                 and not any(e[4:6]) and len(e) <= 6]
        if not clean:
            return False
        for turn, anchor, duration in self.supporting_turns:
            if turn == self.guard.turn:
                continue
            if (all(self.supports(anchor, e[0], min(duration, e[3])) for e in evidence)
                    and any(self.supports(anchor, e[0], min(duration, e[3]), strong=True) for e in clean)):
                identity.reference, identity.confirmation = first, anchor
                identity.anchor_lengths = (n, duration)
                identity.provisional = None
                self.supporting_turns.clear()
                return True
        if not any(turn == self.guard.turn for turn, _, _ in self.supporting_turns):
            best = max(clean, key=self.rank)
            self.supporting_turns.append((self.guard.turn, best[0], best[3]))
        return False

    def opening_match(self, vector, length):
        """Strong agreement with the original voice can recover a local caption."""
        identity = self.guard.identity
        first = identity.reference if identity.reference is not None else identity.provisional
        if (not self.wideband or self.guard.during_playback or first is None
                or not isinstance(vector, VoicePrint) or vector.telephone or length < RATE//5):
            return False
        # A short acknowledgement needs stronger evidence than a full phrase.
        threshold = .52 if min(length, identity.anchor_lengths[0]) < self.minimum else .45
        return (float(first.joint @ vector.joint) >= threshold
                and float(first.original @ vector.original) >= .30
                and float(first.joint[192:] @ vector.joint[192:]) >= .6 * .35)

    def learn_reply(self, evidence):
        """Keep at most one trusted voice example per independently verified reply."""
        identity = self.guard.identity
        if not self.wideband or self.guard.during_playback or self.guard.turn is None:
            return
        if any(turn == self.guard.turn for turn, _ in self.voice_examples):
            return
        eligible = [e for e in evidence if e[3] >= RATE//2 and e[1] < .05 and e[2] >= .7
                    and not any(e[4:6])
                    and all(self.supports(a, e[0], e[3], strong=True)
                            for a in (identity.reference, identity.confirmation))]
        if eligible:
            self.voice_examples.append((self.guard.turn, max(eligible, key=self.rank)[0]))

    def caption_match(self, vector, length):
        if self.opening_match(vector, length):
            return "opening_match"
        identity = self.guard.identity
        if (self.wideband and not self.guard.during_playback and length >= RATE//2
                and isinstance(vector, VoicePrint) and not vector.telephone
                and self.supports(identity.reference, vector, length)
                and sum(self.supports(a, vector, length, strong=True)
                        for _, a in self.voice_examples) >= 2):
            return "profile_match"
        # Immediately after confirmation no trusted examples exist yet.
        # Score the same span against the normalized mean of both anchors.
        if (self.wideband and not self.guard.during_playback and length >= RATE//2
                and isinstance(vector, VoicePrint) and not vector.telephone):
            a, b = identity.reference, identity.confirmation
            if a is None or b is None:
                return None
            def pooled(x, y, probe):
                total = x+y
                return float(total @ probe) / max(1e-8, float(np.linalg.norm(total)*np.linalg.norm(probe)))
            first, second = float(a.joint @ vector.joint), float(b.joint @ vector.joint)
            if first < .18 or second < .08 or first < second:
                return None
            # Require agreement from both encoders. A weak second sample
            # needs particularly clear evidence from the opening voice.
            raw = pooled(a.original, b.original, vector.original)
            secondary = pooled(a.joint[192:], b.joint[192:], vector.joint[192:])
            # Preserve the historical decision boundary on the new unit scale.
            if ((first >= .30 and self.supports(a, vector, length)
                 and raw >= .14 and secondary >= .24/np.sqrt(.6))
                    or (second >= .15 and raw >= .25 and secondary >= .15/np.sqrt(.6)
                        and pooled(a.joint, b.joint, vector.joint) >= .22)):
                return "pooled_match"
        return None

    def competing_voice(self, vector, length, voice, accepted, recovery):
        """Compare a clean microphone span to recent, clearly different voices."""
        identity = self.guard.identity
        if not self.wideband or self.guard.during_playback:
            return False
        while self.other_examples and self.cursor - self.other_examples[0][0] > 30*RATE:
            self.other_examples.popleft()
        first, second = [float(a.joint @ vector.joint)
                         for a in (identity.reference, identity.confirmation)]
        if not accepted and not recovery:
            if length >= RATE//2 and voice >= .65 and max(first, second) < .16:
                self.other_examples.append((self.cursor+length, vector))
            return False
        # A marginal average can hide a mismatch with one of the originals.
        if accepted and max(first, second) < .32 and (first < .24 or second < .22):
            return True
        if not self.other_examples:
            return False
        strength = max(first, second)
        competitors = [float(other.joint @ vector.joint) for _, other in self.other_examples]
        # Unrelated voices in memory are not evidence against the caller.
        if recovery == "pooled_match" and max(competitors) < .25:
            return False
        if recovery == "pooled_match" and first < .30:
            return True
        if first < .24 and strength < .40:
            return True
        if strength >= .32:
            return False
        return (max(competitors) >= max(.38, strength+.04)
                or sum(score >= max(.32, strength) for score in competitors) >= 2)

    def probe_solo(self, evidence, activity, pcm):
        """Recheck an underfilled turn using only one contiguous solo region."""
        from time import monotonic
        identity = self.guard.identity
        if (self.solo_job or self.selection_required or self.guard.during_playback
                or not self.wideband or identity.reference is not None or identity.provisional is None
                or not activity or activity.overlap or evidence[1] >= .05 or any(evidence[4:])
                or evidence[2] >= .6 or not self.supports(identity.provisional, evidence[0], evidence[3])):
            return
        spans = [(a, b) for a, b in activity.solo if 0 <= a < b <= len(pcm)
                 and RATE//2 <= b-a < len(pcm)]
        if not spans:
            return
        a, b = max(spans, key=lambda pair: pair[1]-pair[0])
        try:
            job = self.guard.checks.inspect_async(pcm[a:b].tobytes(), enrolling=True)
        except RuntimeError:
            return
        if job is not None:
            self.solo_job = (job, monotonic(), evidence, identity.provisional, b-a)

    def solo_candidate(self, evidence):
        from time import monotonic
        if not self.solo_job:
            return []
        job, queued, source, prior, size = self.solo_job
        self.solo_job = None
        if (not job.done() or monotonic()-queued > 2 or self.guard.during_playback
                or self.selection_required or prior is not self.guard.identity.provisional
                or not any(source is item for item in evidence)):
            job.cancel()
            return []
        try:
            probe, overlap, voice, *details = job.result()
        except Exception:
            return []
        if (not isinstance(probe, VoicePrint) or probe.telephone or not self.clean(overlap, voice, details)
                or overlap >= .05 or voice < .7 or any(details[:2])
                or not self.supports(prior, probe, size, strong=True)
                or not self.supports(source[0], probe, size, strong=True)):
            return []
        # Replace the source as a learning candidate only. Full-span checks
        # still apply to every caption. The crop is never counted as a turn.
        return [(probe, overlap, voice, size, *details[:2])]

    def track_alternative(self, evidence):
        """Two independent, strongly agreeing probes can veto blind enrollment.
        An alternate never becomes an identity or grants permission.
        """
        identity = self.guard.identity
        probe, overlap, voice, length = evidence[:4]
        if (not self.wideband or self.guard.during_playback or identity.reference is not None
                or identity.provisional is None or not isinstance(probe, VoicePrint) or probe.telephone
                or length < RATE//2 or overlap is None or overlap >= .05 or voice is None or voice < .7
                or any(evidence[4:]) or float(identity.provisional.joint @ probe.joint) >= .16):
            return
        while self.alternatives and self.cursor-self.alternatives[0][0] > 30*RATE:
            self.alternatives.popleft()
        self.current_track = None
        for item in list(self.alternatives):
            end, anchor, size, track = item
            if end <= self.cursor and self.supports(anchor, probe, min(length, size), strong=True):
                self.selection_required = True
                # Keep the clean anchor fixed. Refresh recency without letting
                # a long run evict every other speaker or train the caller.
                self.current_track = track
                self.alternatives.remove(item)
                self.alternatives.append((self.cursor+length, anchor, size, track))
                if not self.classic_browser:
                    self.corroborated_others.extend([(end-size, end), (self.cursor, self.cursor+length)])
                return
        if any(end > self.cursor for end, *_ in self.alternatives):
            return
        self.track_seq += 1
        self.current_track = self.track_seq
        self.alternatives.append((self.cursor+length, probe, length, self.track_seq))

    def evaluate(self, vector, length, clean, voice):
        identity = self.guard.identity
        if self.guard.during_playback and (identity.reference is None or not getattr(self.guard, "echo_controlled", False)):
            return False, "playback"
        if not clean or not isinstance(vector, VoicePrint) or vector.telephone == self.wideband:
            return False, "uncertain"
        if length < self.minimum and (voice < .6 or
                (identity.reference is None and not self.opening_match(vector, length))):
            return False, "short"
        if identity.reference is None:
            prior = identity.provisional
            if prior is None:
                return (True, "learning") if voice >= .45 else (False, "uncertain")
            ok = self.provisional_support(vector, length)
        else:
            ok = self.matches_caller(vector, length)
            # Never carry a bystander's veto across clear opening-speaker evidence.
            if voice >= .6 and self.opening_match(vector, length):
                self.last_mismatch = None
                return True, "match" if ok else "opening_match"
            recovery = self.caption_match(vector, length) if not ok and voice >= .6 else None
            if self.competing_voice(vector, length, voice, ok, recovery):
                return False, "competing_voice"
            # A continuous run of a different voice can briefly resemble
            # the caller. Compare this exact probe to its recent neighbor.
            if self.wideband and self.last_mismatch and (ok or recovery):
                end, other = self.last_mismatch
                if 0 <= self.cursor-end < RATE*45//100:
                    similarity = float(other.joint @ vector.joint)
                    caller = max(float(a.joint @ vector.joint)
                                 for a in (identity.reference, identity.confirmation))
                    if similarity >= .45 and similarity > caller+.10:
                        return False, "other"
            if self.wideband:
                self.last_mismatch = None
                if recovery:
                    return True, recovery
                if not ok and length >= RATE//2 and sum(
                        float(a.joint @ vector.joint) for a in (identity.reference, identity.confirmation))/2 < .20:
                    self.last_mismatch = (self.cursor+length, vector)
        return ok, "match" if ok else "other"

    def matches_caller(self, vector, length):
        identity = self.guard.identity
        a, b = identity.reference, identity.confirmation
        if not isinstance(vector, VoicePrint) or a is None or b is None:
            return False
        if vector.telephone != a.telephone:
            return False
        pairs = list(zip((a, b), identity.anchor_lengths))
        supported = [self.supports(v, vector, min(length, n)) for v, n in pairs]
        if vector.telephone:
            return all(supported) and identity.verifier.accepts(a, b, vector, length)
        if length < self.minimum:
            return all(self.supports(v, vector, length, strong=True) for v, _ in pairs)
        joint = [float(v.joint @ vector.joint) for v, _ in pairs]
        if all(supported) or (min(joint) >= .18 and
                any(self.supports(v, vector, min(length, n), strong=True) for v, n in pairs)):
            return True
        # A single reference may be weak on a different phrase.
        # Require positive evidence from both encoders on the same span.
        if length < RATE//2 or not any(supported) or min(joint) < .16:
            return False
        def cosine(x, y):
            return float(x @ y) / max(1e-8, float(np.linalg.norm(x)*np.linalg.norm(y)))
        return (cosine(a.original+b.original, vector.original) >= .21
                and cosine(a.joint[192:]+b.joint[192:], vector.joint[192:]) >= .27
                and cosine(a.joint+b.joint, vector.joint) >= .30)

    def decision(self, evidence, has_transcript):
        identity = self.guard.identity
        # Speaker learning is an acoustic operation. An empty decode can
        # corroborate a reference but can never authorize an action.
        accepted = bool(evidence)
        ready = identity.reference is not None
        # Snapshot comparisons before any reference update to avoid self scores.
        comparisons = [score for e in evidence if (score := self.model_scores(e[0])) is not None]
        confirmation_scores = ([self.model_scores(e[0], identity.confirmation) for e in evidence]
                               if identity.confirmation is not None and self.wideband else [])
        solo = self.solo_candidate(evidence)
        status = "no_transcript"
        if accepted and ready and any(len(e) > 6 and e[6] in {"isolated", "separated"} for e in evidence):
            # A separated caption never authorizes an action or trains the caller.
            accepted = all((len(e) > 6 and e[6] == "separated") or
                           self.matches_caller(e[0], e[3]) for e in evidence)
            status, ready = "separated_caption" if accepted else "unverified_speaker", False
        elif accepted and ready:
            accepted = all(self.matches_caller(e[0], e[3]) for e in evidence)
            status = "caller_match" if accepted else "unverified_speaker"
            if accepted and has_transcript:
                self.learn_reply(evidence)
            elif not accepted:
                recovered = [self.caption_match(e[0], e[3]) if e[2] >= .6 else None
                             for e in evidence if not self.matches_caller(e[0], e[3])]
                if recovered and all(recovered):
                    # Local caption only. Never train on a recovered reply.
                    accepted, ready, status = True, False, recovered[0]
        elif accepted:
            status = "learning_caller"
            self.collect_opening()
            prior = identity.provisional
            if prior is None:
                # A very short or mixed opening may have provided no anchor.
                # Continue the conversation while looking for clean evidence.
                candidates = [e for e in evidence if e[2] >= .6 and e[1] < .08
                              and not any(e[4:6]) and len(e) <= 6]
                if candidates and not self.first_job:
                    best = max(candidates, key=self.rank)
                    if all(self.supports(best[0], e[0], min(best[3], e[3])) for e in evidence):
                        identity.provisional = best[0]
                        identity.anchor_lengths = (best[3], best[3])
                        identity.provisional_turn = (self.session, self.guard.turn)
            else:
                n = identity.anchor_lengths[0]
                accepted = all(self.provisional_support(e[0], e[3]) for e in evidence)
                if not accepted:
                    status = "unverified_speaker"
                elif self.selection_required:
                    status = "target_selection_required"
                elif identity.provisional_turn != (self.session, self.guard.turn):
                    candidates = [e for e in [*evidence, *solo] if e[2] >= .6 and e[1] < .08
                                  and not any(e[4:6]) and len(e) <= 6
                                  and min(n, e[3]) >= self.minimum
                                  and max(n, e[3]) >= RATE//2
                                  and self.supports(prior, e[0], min(n, e[3]), strong=True)]
                    if not candidates and self.corroborate_turns(evidence):
                        status, ready = "reference_ready", True
                    elif candidates and all(self.supports(prior, e[0], min(n, e[3])) for e in evidence):
                        best = max(candidates, key=self.rank)
                        verifier = identity.verifier
                        if not verifier or verifier.enrollment_score(prior, best[0]) >= verifier.enrollment_min:
                            identity.reference, identity.confirmation = prior, best[0]
                            identity.anchor_lengths = (n, best[3])
                            identity.provisional = None
                            status = "reference_ready"
                            ready = all(self.matches_caller(e[0], e[3]) for e in evidence)
                            if ready and any(best is crop for crop in solo):
                                # A rescue can complete the acoustic profile.
                                # Require a fresh turn before granting permission.
                                ready, status = False, "reference_pending_match"
                            elif not ready:
                                identity.reference = identity.confirmation = None
                                identity.provisional = prior
                                identity.anchor_lengths = (n, n)
                                status = "learning_caller"
        if self.pending_clips:
            if ready and accepted and has_transcript and status == "reference_ready":
                for probe, pcm in self.pending_clips:
                    if any(probe is item for item in evidence):
                        self.note_clean(probe, pcm)
            self.pending_clips.clear()
        if self.classic_browser and status == "reference_ready":
            # A confirmation probe helped construct the acoustic bank. Only
            # a fresh reply may use that bank for a downstream action.
            ready, status = False, "reference_pending_match"
        if not has_transcript:
            status, accepted = "no_transcript", False
        return dict(accepted=accepted, status=status, voice_match=accepted and ready,
                    confirmation_scores=confirmation_scores,
                    model_scores=comparisons, opening_examples=len(self.opening_examples),
                    reference_ready=identity.reference is not None, caller_isolation=self.guard.isolation_status,
                    learned_examples=len(self.voice_examples),
                    probe_ms=[e[3]//16 for e in evidence])
