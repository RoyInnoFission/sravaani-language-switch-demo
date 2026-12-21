import os
import unittest
from concurrent.futures import Future
from unittest.mock import Mock, patch

import numpy as np

from benchmarks.retry_replay import edits
from playback.speech_check import CallerIdentity, SpeakerGuard, SpeechChecks
from test_caller_fusion import sample


@patch.dict(os.environ, SRAVAANI_ADAPTIVE_CALLER="on", SRAVAANI_TARGET_ONLY="off",
            SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_SEGMENT_GATE="on",
            SRAVAANI_FIRST_REPLY="on", SRAVAANI_CALLER_FUSION="wideband")
class RetryTests(unittest.TestCase):
    def gate(self):
        identity = CallerIdentity(isolate_caller=False)
        identity.reference = identity.confirmation = sample(1, 1, telephone=False)
        return SpeakerGuard(Mock(), identity).gate

    def test_submit_failure_returns_permit(self):
        checks = SpeechChecks(None)
        checks.work.shutdown()
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                checks.inspect_async(b"")

    def test_replay_alignment(self):
        self.assertEqual(edits("one two three".split(), ["one", "three"]), (1, 1))
        self.assertEqual(edits(["one"], ["two"]), (1, 0))

    def test_retry_is_private_and_sample_exact(self):
        for score in (1., .01):
            gate = self.gate()
            future = Future()
            future.set_result((sample(score, score, telephone=False), 0., .95, 0., False, None))
            checks = gate.guard.checks.inspect_async
            checks.side_effect = [None, future]
            pcm = np.arange(24000, dtype="<i2").tobytes()
            vad = lambda x: [dict(start=0, end=min(len(x), 24000))]
            self.assertEqual(gate.feed(pcm, vad, 1, False), b"")
            self.assertFalse(gate.matches)
            out = gate.feed(bytes(3200), vad, 1, True)
            self.assertEqual([c.args[0] for c in checks.call_args_list], [pcm, pcm])
            self.assertEqual(out, (pcm if score == 1 else bytes(len(pcm))) + bytes(3200))
            self.assertEqual(gate.timing()["recovered_ms"], 1500 if score == 1 else 0)
            self.assertEqual(gate.cursor, 25600)

    def test_transient_error_preserves_only_pending_source(self):
        gate = self.gate()
        failed, recovered = Future(), Future()
        failed.set_exception(RuntimeError("transient"))
        recovered.set_result((gate.guard.identity.reference, 0., .98, 0., False, None))
        gate.guard.checks.inspect_async.side_effect = [failed, recovered]
        pcm = np.arange(24000, dtype="<i2").tobytes()
        vad = lambda x: [dict(start=0, end=len(x))]
        self.assertEqual(gate.feed(pcm, vad, 1, False), b"")
        self.assertEqual(gate.original_span, (0, pcm))
        self.assertEqual(gate.feed(b"", vad, 1, True), pcm)
        self.assertIsNone(gate.original_span)
        self.assertIsNone(gate.buffer.base)

    def test_still_busy_fails_closed_without_stale_score(self):
        gate = self.gate()
        gate.latest_comparison = {"combined": .99}
        gate.guard.checks.inspect_async.return_value = None
        pcm = np.ones(8000, "<i2").tobytes()
        out = gate.feed(pcm, lambda x: [dict(start=0, end=len(x))], 1, True)
        self.assertEqual(out, bytes(len(pcm)))
        self.assertEqual(gate.guard.checks.inspect_async.call_count, 2)
        self.assertIsNone(gate.latest_comparison)
        self.assertEqual(gate.timing()["uncertain_ms"], 500)
        self.assertFalse(gate.matches)

    def test_extracted_speech_cannot_train(self):
        gate = self.gate()
        gate.guard.turn = 4
        result = gate.decision([(gate.guard.identity.reference, 0., .99, 16000, 0., False, "isolated")], True)
        self.assertFalse(gate.voice_examples)
        self.assertFalse(result["voice_match"])
