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
