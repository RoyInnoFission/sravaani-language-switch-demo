from concurrent.futures import Future
import unittest
from unittest.mock import Mock

import numpy as np

from playback.speech_check import CallerIdentity, ProbeActivity, RATE, SpeakerGuard, covered_samples, voiced_runs


class SpeakerGuardTests(unittest.TestCase):
    def test_sustained_overlap_cannot_be_overridden_by_known_caller(self):
        caller = np.array([1., 0.])
        identity = CallerIdentity()
        identity.reference = caller
        centers = 80 + np.arange(32) * 160
        runs = voiced_runs(np.ones(32, dtype=bool), centers, 160, 5120, RATE * .19)
        self.assertEqual(runs, ((0, 5120),))
        self.assertEqual(voiced_runs(np.ones(8, dtype=bool), centers[:8], 160, 1280, RATE * .19), ())
        mixed = identity.decide([(caller, .82, 1., 2 * RATE, .68)], "checked", during_playback=False)
        self.assertFalse(mixed["accepted"])
        self.assertEqual(mixed["status"], "overlap")
        brief = identity.decide([(caller, .29, 1., 2 * RATE, .05)], "checked", during_playback=False)
        self.assertTrue(brief["accepted"])

    def test_timed_identity_uses_unique_samples_and_labels_uncertain_speech(self):
        caller = np.array([1., 0.])
        identity = CallerIdentity()
        identity.reference = identity.confirmation = caller
        guard = SpeakerGuard(Mock(), identity)
        guard.activity.extend([
            (caller, 0, ProbeActivity(((0, 6400),), ())),
            (caller, 3200, ProbeActivity(((0, 6400),), ())),
            (np.array([0., 1.]), 9600, ProbeActivity(((0, 6400),), ((6400, 9600),))),
            (np.array([.37, .93]), 19000, ProbeActivity(((0, 8000),), ())),
        ])
        self.assertEqual(guard.caller_activity(), {"caller_ms": 600, "other_ms": 400, "overlap_ms": 200})
        self.assertEqual(covered_samples(((0, 400), (200, 500), (600, 800))), 700)

    def test_timed_caller_support_can_rescue_a_weak_match(self):
        caller = np.array([1., 0.])
        identity = CallerIdentity()
        identity.reference = identity.confirmation = caller
        evidence = [(np.array([.27, .96]), 0., 1., 2*RATE, 0., False)]
        accepted = identity.decide(evidence, "checked", during_playback=False,
                                   activity_spans={"caller_ms": 350, "other_ms": 0, "overlap_ms": 0})
        self.assertTrue(accepted["accepted"])
        rejected = identity.decide(evidence, "checked", during_playback=False,
                                   activity_spans={"caller_ms": 0, "other_ms": 600, "overlap_ms": 0})
        self.assertEqual(rejected["status"], "other_speaker")

    def test_conflicting_long_voice_evidence_is_held_but_a_brief_mismatch_abstains(self):
        identity = CallerIdentity()
        identity.reference = identity.confirmation = np.array([1., 0.])
        conflicting = identity.decide([(np.array([.45, .89]), 0., 1., RATE, 0.)], "checked",
                                      during_playback=False,
                                      activity_spans={"caller_ms": 5000, "other_ms": 2000, "overlap_ms": 0})
        self.assertEqual(conflicting["status"], "other_speaker")
        brief = identity.decide([(np.array([.20, .98]), 0., 1., int(.8 * RATE), 0.)], "checked",
                                during_playback=False,
                                activity_spans={"caller_ms": 0, "other_ms": 800, "overlap_ms": 0})
        self.assertEqual(brief["status"], "speaker_uncertain")

    def test_foreground_reference_stays_fixed_and_playback_requires_a_match(self):
        identity = CallerIdentity()
        caller = np.array([1., 0.])
        other = np.array([0., 1.])
        check = lambda vector, *, overlap=0, voice=1, playing=False: identity.decide(
            [(vector, overlap, voice, 2 * RATE)], "checked", during_playback=playing)
        self.assertFalse(check(other, playing=True)["accepted"])
        self.assertEqual(check(caller)["status"], "reference_pending")
        self.assertEqual(check(caller)["status"], "reference_ready")
        self.assertEqual(check(other)["status"], "other_speaker")
        self.assertEqual(check(caller, overlap=.24)["status"], "caller_match")
        self.assertEqual(check(caller, overlap=.24, playing=True)["status"], "overlap")
        self.assertEqual(check(other, overlap=.45)["status"], "overlap")
        self.assertEqual(check(caller, voice=.09)["status"], "non_speech")
        self.assertTrue(check(caller, playing=True)["accepted"])
        self.assertIs(identity.reference, caller)
        self.assertTrue(identity.decide([], "short", during_playback=False)["accepted"])
        self.assertTrue(identity.decide([], "pending", during_playback=False)["accepted"])
        self.assertFalse(identity.decide([], "pending", during_playback=True)["accepted"])

    def test_unfinished_worker_never_blocks_endpoint_or_authorizes_playback(self):
        future = Future()
        checks = Mock()
        checks.inspect_async.return_value = future
        guard = SpeakerGuard(checks, CallerIdentity(), during_playback=True)
        pcm = np.ones(2 * RATE, dtype="<i2")
        guard.observe(1, pcm, [{"start": 0, "end": len(pcm)}], 0)
        self.assertFalse(guard.decision(1)["accepted"])
        self.assertFalse(future.done())
        future.set_result((np.array([1., 0.]), 0., 1.))
        self.assertFalse(guard.decision(1)["accepted"])
        self.assertIsNone(guard.identity.provisional)

    def test_tentative_reference_holds_a_different_voice_without_losing_the_caller(self):
        identity = CallerIdentity()
        caller = np.array([1., 0.])
        other = np.array([0., 1.])
        def check(vector, length=RATE):
            return identity.decide([(vector, 0., 1., length, 0.)], "checked", during_playback=False)
        self.assertEqual(check(caller)["status"], "reference_pending")
        self.assertFalse(check(other)["accepted"])
        self.assertIs(identity.provisional, caller)
        self.assertEqual(check(caller)["status"], "reference_ready")
        self.assertTrue(check(np.array([.38, .925]), 4 * RATE // 5)["accepted"])

    def test_fragmented_brief_reply_gets_a_probe_after_a_pause(self):
        identity = CallerIdentity()
        identity.reference = np.array([1., 0.])
        checks = Mock()
        checks.inspect_async.return_value = Future()
        guard = SpeakerGuard(checks, identity)
        regions = [{"start": 0, "end": 3500}, {"start": 12000, "end": 17100}]
        guard.observe(1, np.zeros(20000, dtype="<i2"), regions, 0)
        checks.inspect_async.assert_called_once()
        self.assertEqual(guard.probe_size, 8600)

    def test_full_probe_can_reject_a_mismatch_despite_a_short_prefix(self):
        identity = CallerIdentity()
        identity.reference = np.array([1., 0.])
        identity.confirmation = identity.reference
        identity.agreement = .58
        evidence = [(np.array([.30, .954]), 0., 1., 8000, 0.),
                    (np.array([.22, .976]), 0., 1., 28000, 0.)]
        self.assertEqual(identity.decide(evidence, "checked", during_playback=False)["status"], "other_speaker")

    def test_mixed_opening_replies_require_clean_confirmation(self):
        identity = CallerIdentity()
        vector = np.array([1., 0.])
        mixed = [(vector, .86, 1., RATE, .65, False)]
        clean = [(vector, 0., 1., RATE, 0., False)]
        for _ in range(2):
            self.assertEqual(identity.decide(mixed, "checked", during_playback=False)["status"], "overlap")
        first_clean = identity.decide(clean, "checked", during_playback=False)
        self.assertFalse(first_clean["accepted"])
        self.assertEqual(first_clean["status"], "reference_required")
        second_clean = identity.decide(clean, "checked", during_playback=False)
        self.assertTrue(second_clean["accepted"])
        self.assertEqual(second_clean["status"], "reference_ready")

    def test_clear_caller_window_outweighs_a_weaker_tail(self):
        identity = CallerIdentity()
        identity.reference = np.array([1., 0.])
        identity.confirmation = identity.reference
        identity.agreement = .60
        evidence = [(np.array([.483, .876]), 0., 1., 13500, 0.),
                    (np.array([.26, .965]), 0., 1., 24500, 0.)]
        self.assertTrue(identity.decide(evidence, "checked", during_playback=False)["accepted"])

    def test_identity_result_filters_foreground_before_overlap_job_completes(self):
        job = Future()
        job.identity_result = Future()
        job.identity_result.set_result(np.array([0., 1.]))
        checks = Mock()
        checks.inspect_async.return_value = job
        identity = CallerIdentity()
        identity.reference = np.array([1., 0.])
        guard = SpeakerGuard(checks, identity)
        pcm = np.ones(RATE, dtype="<i2")
        guard.observe(1, pcm, [{"start": 0, "end": RATE}], 0)
        self.assertEqual(guard.decision(1)["status"], "other_speaker")
        self.assertFalse(job.done())
