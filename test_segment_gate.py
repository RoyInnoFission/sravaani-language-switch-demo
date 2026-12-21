"""Synthetic ground truth. Sample values are speaker labels, never recordings."""
import os
import unittest
from concurrent.futures import Future
from unittest.mock import Mock, patch

import numpy as np
from playback.speech_check import CallerIdentity, SpeakerGuard


def regions(x):
    edges = np.flatnonzero(np.diff(np.r_[False, x != 0, False]))
    return [dict(start=int(a), end=int(b)) for a, b in edges.reshape(-1, 2)]


def inspect(audio, **kwargs):
    labels = set(np.frombuffer(audio, dtype="<i2"))
    f = Future()
    f.set_result((np.array([1., 0.] if labels == {1} else [0., 1.]), 0., 1.))
    return f


@patch.dict(os.environ, SRAVAANI_SEGMENT_GATE="on", SRAVAANI_CALLER_FUSION="off")
class SegmentTests(unittest.TestCase):
    def guard(self):
        i = CallerIdentity(isolate_caller=False)
        i.reference = i.confirmation = np.array([1., 0.])
        checks = Mock()
        checks.inspect_async.side_effect = inspect
        return SpeakerGuard(checks, i, require_match=True)

    def test_tail(self):
        g = self.guard()
        a = np.ones(16000, dtype="<i2")
        x = np.r_[a, a[:5600]*0, a[:7200]*2].astype("<i2")
        if getattr(g, "gate", None):
            x = np.frombuffer(g.gate.feed(x.tobytes(), regions, 1, True), dtype="<i2")
        else:
            g.observe(1, a, regions(a), 0)
            g.observe(1, x, regions(x), 0)
            self.assertFalse(g.decision(1)["accepted"] and not g.suppress_preview())
        self.assertFalse(np.any(x == 2))
        self.assertEqual(sum(x == 1), len(a))


    def test_handoffs_and_controls(self):
        for gap in (0, 100, 200, 350, 379, 380, 500, 800, 999, 1000, 2000, 5000):
            for stride in (1600, 3744, 6400):
                for middle in (0, 1, 2):
                    with self.subTest(gap=gap, stride=stride, middle=middle):
                        gate = self.guard().gate
                        a = np.ones(16000, dtype="<i2")
                        pause = np.zeros(gap*16, dtype="<i2")
                        x = np.r_[a, pause, a*middle, pause, a]
                        result = b"".join(gate.feed(x[k:k+stride].tobytes(), regions, 1, False)
                                          for k in range(0, len(x), stride))
                        result += gate.feed(b"", regions, 1, True)
                        np.testing.assert_array_equal(np.frombuffer(result, "<i2"), np.where(x == 2, 0, x))

    def test_busy_timeout_overlap_short_and_late(self):
        a = np.ones(16000, dtype="<i2")
        late = Future()
        late.set_running_or_notify_cancel()
        overlap = Future()
        overlap.set_result((np.array([1., 0.]), .6, 1.))
        g = self.guard()
        g.checks.inspect_async.side_effect = [None, overlap, late]
        for _ in range(2):
            self.assertEqual(g.gate.feed(a.tobytes(), regions, 1, True), bytes(32000))
        with patch("playback.segment_gate.TIMEOUT", .01):
            self.assertEqual(g.gate.feed(a.tobytes(), regions, 1, True), bytes(32000))
        late.set_result((g.identity.reference, 0., 1.))
        self.assertFalse(g.gate.matches)
        self.assertEqual(g.gate.feed(a[:4000].tobytes(), regions, 2, True), bytes(8000))

    def test_enrollment_private_and_frozen(self):
        g = self.guard()
        g.identity.reference = g.identity.confirmation = None
        a = np.ones(16000, dtype="<i2")
        for turn, label in enumerate((1, 1, 2, 1), 1):
            y = g.gate.feed((a*label).tobytes(), regions, turn, True)
            if label == 2:
                self.assertEqual(y, bytes(len(y)))
                continue
            g.observe(turn, a, regions(a), (turn-1)*len(a))
            self.assertEqual(g.suppress_preview(), turn < 3)
            self.assertEqual(g.decision(turn)["accepted"], turn > 2)
        np.testing.assert_array_equal(g.identity.reference, [1., 0.])

    def test_stream_outputs_only_decode_verified_samples(self):
        from playback.turn_routing import LANGUAGES, TurnStream
        model = Mock(languages=LANGUAGES)
        model.speech_regions.side_effect = regions
        model.same_pause.return_value = False
        model.asr.allowed = {"mixed": np.array([0, 1])}
        model.asr.blank = 0
        model.asr.emissions.side_effect = lambda data: np.eye(2)[[1, 0]]
        model.asr.sp.decode.side_effect = lambda ids: "hello"
        stream = TurnStream(model, speaker_guard=self.guard(), browser_preview=True)

        def decode(pcm, spans, final):
            self.assertFalse(np.any(pcm == 2))
            return [{"text": "hello", "alternate": "", "language": "en",
                     "start": stream.base/16000, "end": (stream.base+len(pcm))/16000}] if spans else []

        stream.candidates = decode
        a = np.ones(16000, dtype="<i2")
        self.assertEqual(stream.feed(a.tobytes())["live_preview"]["text"], "hello")
        held = stream.feed((2*a).tobytes())
        self.assertEqual([t["transcript"] for t in held["turns"]], ["hello"])
        self.assertFalse(held.get("verified_interruption"))
        self.assertFalse(held["live_preview"])
        self.assertFalse(stream.feed((2*a).tobytes())["committed"])
        self.assertEqual(stream.feed(a.tobytes(), final=True)["committed"][0]["text"], "hello")

@patch.dict(os.environ, SRAVAANI_SEGMENT_GATE="on", SRAVAANI_CALLER_FUSION="wideband")
class MicrophoneTests(unittest.TestCase):
    @patch.dict(os.environ, SRAVAANI_SEGMENT_GATE="on", SRAVAANI_CALLER_FUSION="wideband")
    def setUp(self):
        self.guard = SpeakerGuard(Mock(), CallerIdentity(isolate_caller=False), require_match=True)
        self.offset = 0

    def reply(self, turn, vector, ms=600):
        g = self.guard
        f = Future()
        f.set_result((vector, 0., 1., 0., False))
        g.checks.inspect_async.return_value = f
        a = np.ones(16*ms, dtype="<i2")
        y = g.gate.feed(a.tobytes(), regions, turn, True)
        self.offset += len(a)
        if not any(y):
            return {"status": "silenced", "accepted": False}
        g.observe(turn, a, regions(a), self.offset-len(a))
        return g.decision(turn)

    def test_short_confirmation_and_return(self):
        from test_caller_fusion import sample
        a = sample(1., 1., telephone=False)
        self.assertEqual(self.reply(1, a)["status"], "reference_pending")
        self.assertTrue(self.reply(2, sample(.15, .55, telephone=False))["accepted"])
        self.assertFalse(self.reply(3, sample(.1, .1, axis=2, telephone=False))["accepted"])
        self.assertTrue(self.reply(4, a, 350)["accepted"])

    def test_weak_pair_does_not_unlock(self):
        from test_caller_fusion import sample
        self.reply(1, sample(1., 1., telephone=False))
        r = self.reply(2, sample(.12, .15, telephone=False))
        self.assertEqual(r["status"], "reference_mismatch")
        self.assertFalse(r["reference_ready"])

    def test_two_tiny_replies_need_independent_support(self):
        from test_caller_fusion import sample
        a = sample(1., 1., telephone=False)
        self.reply(1, a, 350)
        r = self.reply(2, a, 450)
        self.assertEqual(r["status"], "reference_brief")
        self.assertFalse(r["accepted"])
        self.assertFalse(self.guard.decision(2)["accepted"])
        self.assertTrue(self.reply(3, a, 400)["accepted"])

    def test_duplicate_turn_cannot_confirm_itself(self):
        from test_caller_fusion import sample
        a = sample(1., 1., telephone=False)
        self.reply(1, a)
        self.assertFalse(self.guard.decision(1)["accepted"])
        self.assertIsNone(self.guard.identity.reference)

    def test_longer_enrollment_phrase_keeps_context(self):
        from test_caller_fusion import sample
        a = sample(1., 1., telephone=False)
        self.assertEqual(self.reply(1, a, 1350)["probe_ms"], [1350])
        self.assertTrue(self.reply(2, a, 450)["accepted"])
        self.assertFalse(self.reply(3, sample(.04, .95, telephone=False))["accepted"])
        self.assertFalse(self.reply(4, sample(.95, .04, telephone=False))["accepted"])

    def test_reports_too_short_without_enrollment(self):
        from test_caller_fusion import sample
        self.assertFalse(self.reply(1, sample(1., 1., telephone=False), 200)["accepted"])
        self.assertEqual(self.guard.gate.feedback, "short")
        self.assertIsNone(self.guard.identity.provisional)


class FirstReplyTests(unittest.TestCase):
    @patch.dict(os.environ, SRAVAANI_SEGMENT_GATE="on", SRAVAANI_CALLER_FUSION="wideband",
                SRAVAANI_FIRST_REPLY="on")
    def setUp(self):
        from playback.turn_routing import LANGUAGES, TurnStream
        from test_caller_fusion import sample
        self.a = sample(1., 1., telephone=False)
        self.b = sample(.03, .02, telephone=False)
        self.checks = Mock()
        self.first = Future()
        self.checks.inspect_async.return_value = self.first
        self.guard = SpeakerGuard(self.checks, CallerIdentity(isolate_caller=False), require_match=True)
        model = Mock(languages=LANGUAGES)
        model.same_pause.return_value = False
        model.speech_regions.side_effect = regions
        model.asr.allowed = {"mixed": np.array([0, 1])}
        model.asr.blank = 0
        model.asr.emissions.side_effect = lambda data: np.eye(2)[[1, 0]]
        model.asr.sp.decode.side_effect = lambda ids: "hello"
        self.stream = TurnStream(model, speaker_guard=self.guard, browser_preview=True)
        self.stream.candidates = lambda pcm, spans, final: [{
            "text": "hello", "alternate": "", "language": "en",
            "start": self.stream.base/16000, "end": (self.stream.base+len(pcm))/16000}] if spans else []
        self.audio = np.ones(16000, dtype="<i2").tobytes()

    def test_pending_probe_never_delays_first_draft_or_final(self):
        first = self.stream.feed(self.audio)
        self.assertEqual(first["live_preview"]["text"], "hello")
        t = self.stream.feed(bytes(32000))["turns"][0]
        self.assertFalse(self.first.done())
        self.assertTrue(t["speaker"]["accepted"])
        self.assertFalse(t["speaker"]["voice_match"])
        self.assertEqual(t["speaker"]["status"], "first_reply")
        self.first.set_result((self.a, 0., 1., 0., False))
        self.stream.feed(bytes(3200))
        self.assertIs(self.guard.identity.provisional, self.a)

    def test_batched_impostor_does_not_get_first_turn_permission(self):
        self.first.set_result((self.a, 0., 1., 0., False))
        next_job = Future()
        next_job.set_result((self.b, 0., 1., 0., False))
        self.checks.inspect_async.side_effect = [self.first, next_job]
        r = self.stream.feed((self.audio + bytes(32000))*2, final=True)
        self.assertEqual(len(r["turns"]), 1)
        self.assertEqual(r["rejected_turns"][0]["speaker"]["status"], "reference_mismatch")
        self.assertIs(self.guard.identity.provisional, self.a)

    def test_first_word_below_probe_minimum(self):
        self.checks.inspect_async.return_value = None
        r = self.stream.feed(self.audio[:8000], final=True)
        self.assertEqual(r["turns"][0]["speaker"]["learning"], "insufficient")
        self.assertIsNone(self.guard.identity.reference)

    def test_playback_cannot_use_first_reply_exception(self):
        self.guard.during_playback = True
        r = self.stream.feed(self.audio, final=True)
        self.assertFalse(r["turns"])
        self.assertFalse(r.get("verified_interruption"))

    def test_consensus_recovers_soft_fragment_but_vetoes_impostor(self):
        from playback.segment_gate import SegmentGate
        from test_caller_fusion import sample
        soft = sample(.23, .26, telephone=False)
        strong = sample(.44, .5, telephone=False)
        self.assertFalse(SegmentGate.agrees(self.a, soft, 16000))
        self.assertTrue(SegmentGate.consensus(self.a, 16000, [(strong, 25600), (soft, 19456)]))
        self.assertFalse(SegmentGate.consensus(self.a, 16000, [(self.a, 25600), (self.b, 19456)]))
        self.assertFalse(SegmentGate.consensus(self.a, 16000, [(soft, 19456)]))

    def test_playback_cannot_seed_buffered_enrollment(self):
        gate = self.guard.gate
        gate.opening = False
        self.guard.during_playback = True
        self.assertFalse(gate.feed(self.audio[:16000], regions, 2, False))
        self.guard.during_playback = False
        self.first.set_result((self.b, 0., 1., 0., False))
        y = gate.feed(self.audio[16000:], regions, 2, True)
        self.assertEqual(y, bytes(len(self.audio)))
        self.assertEqual(gate.feedback, "playback")
        self.assertFalse(gate.matches)

    def test_short_initial_sound_does_not_prevent_learning(self):
        x = np.r_[np.ones(2000), np.zeros(3500), np.ones(16000)].astype("<i2")
        self.first.set_result((self.a, 0., 1., 0., False))
        self.guard.observe(1, x, regions(x), 0)
        self.assertTrue(self.guard.decision(1)["accepted"])
        self.assertIs(self.guard.identity.provisional, self.a)

    def test_extra_references_are_bounded_and_uncertainty_is_reported(self):
        from test_caller_fusion import sample
        g = self.guard
        g.identity.provisional = self.a
        g.identity.anchor_lengths = (16000, 16000)
        g.turn = 2
        r = {}
        evidence = [(sample(.17, .15, telephone=False), 0., 1., 19456)]
        self.assertEqual(g.gate.enroll(g.identity, evidence, r), "reference_uncertain")
        self.assertIs(g.identity.provisional, self.a)
        self.assertEqual(r["fragment_scores"], [.158])
        g.turn = 3
        probes = [(sample(.9, .9, telephone=False), 0., 1., 16000) for _ in range(6)]
        self.assertEqual(g.gate.enroll(g.identity, probes, {}), "reference_ready")
        self.assertEqual(len(g.gate.extra_anchors), 2)
