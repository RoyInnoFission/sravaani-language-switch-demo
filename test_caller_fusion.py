import unittest
from unittest.mock import patch
import numpy as np

from playback.voice_fusion import combine, features, original, anchor_similarity
from playback.speech_check import CallerIdentity, SpeakerGuard
from voicebot_worker import WorkerStreams, caller_track


def vector(cosine, axis=1, size=192):
    a = np.zeros(size, np.float32)
    a[0] = cosine
    a[axis] = np.sqrt(1 - cosine ** 2)
    return a


def sample(first, second, axis=1, telephone=True):
    return combine(vector(first, axis), vector(second, axis, 256),
                   np.zeros(448, np.float32) if telephone else None)


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.guard = SpeakerGuard(None, CallerIdentity(isolate_caller=False), require_match=True)
        self.anchor = sample(1., 1.)
        self.assertFalse(self.check(self.anchor, 1)["accepted"])
        self.assertTrue(self.check(self.anchor, 2)["reference_ready"])

    def check(self, v, turn=3, overlap=0., confirmed=0.):
        self.guard.reset_turn()
        self.guard.turn = turn
        self.guard.evidence = [(v, overlap, .91, 28000, confirmed, False)]
        return self.guard.decision(turn)

    def test_enrollment_still_requires_original_agreement(self):
        self.guard = SpeakerGuard(None, CallerIdentity(isolate_caller=False), require_match=True)
        self.check(self.anchor, 1)
        self.assertFalse(self.check(sample(.4, 1.), 2)["reference_ready"])

    def test_joint_evidence_can_recover_a_reply_and_veto_a_false_match(self):
        self.assertTrue(self.check(sample(.41, .6))["accepted"])
        self.assertFalse(self.check(sample(.55, -.1))["accepted"])
        self.assertFalse(self.check(sample(.05, .09))["accepted"])

    def test_missing_or_mismatched_model_cannot_authorize(self):
        self.assertFalse(self.check(original(self.anchor))["accepted"])
        self.assertFalse(self.check(sample(1., 1., telephone=False))["accepted"])
        self.assertFalse(self.check(self.anchor, overlap=None)["accepted"])

    def test_recovery_is_more_selective_on_brief_replies(self):
        # Joint cosine .316 and calibrated score .536.
        probe = sample(.43, .24)
        self.assertTrue(self.guard.qualified_probe(probe, 25000))
        self.assertFalse(self.guard.qualified_probe(probe, 17000))
        self.assertFalse(self.guard.qualified_probe(sample(.34, .9), 25000))

    def test_playback_retains_the_original_match_requirement(self):
        self.guard.during_playback = True
        self.assertFalse(self.check(sample(.41, .72))["accepted"])
        self.assertFalse(self.check(sample(.55, -.1))["accepted"])
        self.assertTrue(self.check(sample(.61, .72))["accepted"])

    def test_clean_window_does_not_pardon_sustained_overlap(self):
        for busy in (False, True):
            self.guard.during_playback = busy
            self.check(self.anchor)
            self.guard.evidence.append((self.anchor, .16, .89, 40000, .12, False))
            self.assertTrue(self.guard.suppress_preview())
            result = self.guard.decision(3)
            self.assertFalse(result["accepted"])
            self.assertEqual(result["status"], "overlap")
            self.assertTrue(self.check(self.anchor, 4)["accepted"])

    def test_audio_features_are_mean_normalized_and_do_not_mutate_input(self):
        x = np.random.default_rng(101).normal(size=16000).astype('float32')
        y = x.copy()
        out = features(x)
        self.assertEqual(out.shape, (1, 98, 80))
        self.assertTrue(np.allclose(out.mean(1), 0., atol=1e-5))
        np.testing.assert_array_equal(x, y)
        self.assertTrue(np.isfinite(features(np.zeros_like(x))).all())

    def test_no_nonfinite_scores(self):
        with self.assertRaises(ValueError):
            combine(vector(1.), vector(1., size=256), np.full(448, np.nan))
        self.assertAlmostEqual(anchor_similarity(self.anchor, self.anchor), 1., places=5)

    def test_both_track_orders_and_no_downmix(self):
        x = np.array([[1, 32767], [-2, -32768], [4, 8]], dtype="<i2")
        for layout, i in (("caller_left", 0), ("caller_right", 1)):
            self.assertEqual(caller_track(x.tobytes(), layout), x[:, i].tobytes())
        self.assertEqual(caller_track(x.tobytes(), "mono"), x.tobytes())
        with self.assertRaises(ValueError):
            caller_track(bytes(6), "caller_left")
        with self.assertRaises(ValueError):
            caller_track(bytes(4), "auto")

    def test_stream_layout_cannot_switch_on_retry(self):
        s = WorkerStreams()
        with self.assertRaises(ValueError):
            s.feed(None, "k", 0, bytes(16), False, channel_layout="caller_left")
        with patch('voicebot_worker.TurnStream') as stream, patch('voicebot_worker.AsrEvents'):
            stream.return_value.feed.return_value = dict(committed=[], turns=[], partial=[],
                live_route=None, silence=[], language_detection_enabled=True)
            s.feed(None, "k", 0, bytes(16), False, channel_layout="caller_right", call="first")
            stream.return_value.feed.assert_called_once_with(bytes(8), False)
            for layout, call in [("caller_left","first"), ("caller_right","next"), ("mono","first")]:
                with self.assertRaises(ValueError):
                    s.feed(None, "k", 0, bytes(16), False, channel_layout=layout, call=call)
