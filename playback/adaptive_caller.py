"""Start immediately, then screen fragments against independent caller turns."""
import numpy as np

from playback.segment_gate import RATE, SegmentGate
from playback.voice_fusion import VoicePrint


class AdaptiveGate(SegmentGate):
    adaptive = True
    opening_samples = RATE * 3 // 2

    def __init__(self, guard):
        super().__init__(guard)
        self.progressive = True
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

    def collect_opening(self):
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

    def note_clean(self, evidence, samples):
        """Accumulate only confirmed, non-overlapping, independent source spans."""
        identity = self.guard.identity
        if (getattr(identity, "extraction", None) is not None or self.guard.during_playback
                or evidence[1] >= .05 or evidence[2] < .7 or len(samples) < RATE//2):
            return
        if not all(self.supports(a, evidence[0], len(samples), strong=True)
                   for a in (identity.reference, identity.confirmation)):
            return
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

    def evaluate(self, vector, length, clean, voice):
        identity = self.guard.identity
        if self.guard.during_playback and (identity.reference is None or not getattr(self.guard, "echo_controlled", False)):
            return False, "playback"
        if not clean or not isinstance(vector, VoicePrint) or vector.telephone == self.wideband:
            return False, "uncertain"
        if identity.reference is None:
            prior = identity.provisional
            if prior is None:
                return (True, "learning") if voice >= .45 else (False, "uncertain")
            ok = self.supports(prior, vector, min(length, identity.anchor_lengths[0]))
        else:
            ok = self.matches_caller(vector, length)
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
        return all(supported) or (
            min(float(v.joint @ vector.joint) for v, _ in pairs) >= .18
            and any(self.supports(v, vector, min(length, n), strong=True) for v, n in pairs))

    def decision(self, evidence, has_transcript):
        identity = self.guard.identity
        # Speaker learning is an acoustic operation. An empty decode can
        # corroborate a reference but can never authorize an action.
        accepted = bool(evidence)
        ready = identity.reference is not None
        status = "no_transcript"
        if accepted and ready:
            accepted = all(self.matches_caller(e[0], e[3]) for e in evidence)
            status = "caller_match" if accepted else "unverified_speaker"
        elif accepted:
            status = "learning_caller"
            self.collect_opening()
            prior = identity.provisional
            if prior is None:
                # A very short or mixed opening may have provided no anchor.
                # Continue the conversation while looking for clean evidence.
                candidates = [e for e in evidence if e[2] >= .6 and e[1] < .08]
                if candidates and not self.first_job:
                    best = max(candidates, key=lambda e: e[3])
                    if all(self.supports(best[0], e[0], min(best[3], e[3])) for e in evidence):
                        identity.provisional = best[0]
                        identity.anchor_lengths = (best[3], best[3])
                        identity.provisional_turn = (self.session, self.guard.turn)
            else:
                n = identity.anchor_lengths[0]
                accepted = all(self.supports(prior, e[0], min(n, e[3])) for e in evidence)
                if not accepted:
                    status = "unverified_speaker"
                elif identity.provisional_turn != (self.session, self.guard.turn):
                    candidates = [e for e in evidence if e[2] >= .6 and e[1] < .08
                                  and max(n, e[3]) >= RATE//2
                                  and self.supports(prior, e[0], min(n, e[3]), strong=True)]
                    if candidates:
                        best = max(candidates, key=lambda e: e[3])
                        verifier = identity.verifier
                        if not verifier or verifier.enrollment_score(prior, best[0]) >= verifier.enrollment_min:
                            identity.reference, identity.confirmation = prior, best[0]
                            identity.anchor_lengths = (n, best[3])
                            identity.provisional = None
                            status = "reference_ready"
                            ready = all(self.matches_caller(e[0], e[3]) for e in evidence)
                            if not ready:
                                identity.reference = identity.confirmation = None
                                identity.provisional = prior
                                identity.anchor_lengths = (n, n)
                                status = "learning_caller"
        if not has_transcript:
            status, accepted = "no_transcript", False
        return dict(accepted=accepted, status=status, voice_match=accepted and ready,
                    reference_ready=identity.reference is not None, caller_isolation=self.guard.isolation_status,
                    probe_ms=[e[3]//16 for e in evidence])
