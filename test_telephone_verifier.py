from unittest import TestCase
from unittest.mock import patch
import os

import numpy as np

from playback.speech_check import CallerIdentity, SpeakerGuard
from playback.telephone_verifier import TelephoneVerifier, profile, pair, reply
from playback.voice_fusion import combine


def weights():
    return dict(center=np.zeros(448), projection=np.eye(448), covariance=np.eye(448),
                enroll=np.r_[np.zeros(10), 1.], reply=np.r_[np.zeros(37), .6],
                limits=np.array([.8, .5, .75]))


def voice(cosine=1.):
    first, second = np.zeros(192), np.zeros(256)
    first[:2] = second[:2] = (cosine, np.sqrt(1 - cosine ** 2))
    return combine(first, second, np.zeros(448))


class TelephoneTests(TestCase):
    def setUp(self):
        self.weights = weights()
        self.verifier = TelephoneVerifier(self.weights)
        self.identity = CallerIdentity(verifier=self.verifier, isolate_caller=False)
        self.guard = SpeakerGuard(None, self.identity, require_match=True)

    def send(self, turn, v, *, samples=26000, overlap=0., confident=0., isolated=False, transcript=True):
        self.guard.reset_turn()
        self.guard.turn = turn
        self.guard.status = "checked"
        self.guard.evidence = [(v, overlap, .91, samples, confident, isolated)]
        return self.guard.decision(turn, has_transcript=transcript)

    def test_wrong_shape_nan_and_untrusted_encoder(self):
        with self.assertRaises(ValueError):
            TelephoneVerifier({**self.weights, "reply": np.zeros(37)})
        with self.assertRaises(ValueError):
            TelephoneVerifier({**self.weights, "enroll": np.full(11, np.nan)})
        with self.assertRaises(ValueError):
            self.verifier.describe(voice().original)

    def test_scalar_matches_batch(self):
        a, b = voice(), voice(.4)
        x = self.verifier.describe(a)
        y = self.verifier.describe(b)
        z = profile(np.stack([a.original,b.original]), np.stack([a.joint,b.joint]), self.weights)
        np.testing.assert_allclose(pair(x,y), pair(z.take(0),z.take(1)))
        p = reply(z,z,z,np.array([8000,30000]))
        np.testing.assert_allclose(p[1],reply(y,y,y,30000))
        self.assertTrue(np.isfinite(p).all())

    def test_separate_enrollment_and_reply_thresholds(self):
        self.assertFalse(self.send(1, voice())['accepted'])
        self.assertTrue(self.send(2, voice(.42))['reference_ready'])
        self.assertFalse(self.send(3, voice(),samples=16000)['accepted'])
        self.assertTrue(self.send(4, voice())['accepted'])
        self.assertFalse(self.send(5, voice(),samples=7039)['accepted'])

    def test_no_enrollment_on_silence_or_mixed_raw_audio(self):
        self.send(1,voice(),transcript=False)
        self.send(2,voice(),overlap=.4,confident=.32)
        self.send(3,voice(),samples=9000)
        self.assertFalse(self.send(4,voice())['reference_ready'])

    def test_isolated_reference_never_authorizes_mixture(self):
        self.send(1,voice())
        result=self.send(2,voice(),overlap=.33,confident=.21,isolated=True)
        self.assertTrue(result['reference_ready'])
        self.assertFalse(result['accepted'])
        self.assertEqual(result['status'],'overlap')
        self.assertFalse(self.send(3,voice(),overlap=None,confident=None)['accepted'])

    def test_enrollment_requires_both_raw_and_learned_evidence(self):
        self.send(1,voice())
        self.assertFalse(self.send(2,voice(.1))['reference_ready'])
        self.weights['enroll'][-1]=.1
        self.assertFalse(self.send(3,voice())['reference_ready'])

    def test_no_reference_created_during_playback(self):
        self.guard.during_playback=True
        self.send(1,voice())
        self.assertFalse(self.send(2,voice())['reference_ready'])
        self.send(3,voice(),overlap=.55,confident=.5,isolated=True)
        self.assertIsNone(self.identity.provisional)
        self.assertEqual(self.identity.enrollment_overlaps,0)

    def test_verified_probe_cannot_override_playback_floor(self):
        self.send(1,voice())
        self.send(2,voice())
        self.assertTrue(self.send(3,voice(.42))['accepted'])
        self.guard.during_playback=True
        self.assertFalse(self.send(4,voice(.42))['accepted'])

    def test_default_does_not_load_calibration(self):
        with patch.dict(os.environ,{'SRAVAANI_CALLER_FUSION':'telephone'}):
            other=CallerIdentity(isolate_caller=False)
            SpeakerGuard(None,other,require_match=True)
            self.assertIsNone(other.verifier)
