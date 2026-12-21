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
            self.assertEqual(checks.call_args.kwargs["wait"], 0.)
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

    def test_underfilled_reply_needs_independent_clean_solo_recheck(self):
        for clean in [True, False]:
            gate = self.gate()
            identity = gate.guard.identity
            identity.provisional = identity.reference
            identity.provisional_turn = (gate.session, 1)
            identity.reference = identity.confirmation = None
            gate.guard.turn = 2
            probe = sample(.365, .351, telephone=False)
            source = (probe, 0., .55, 24000, 0., False)
            job = Future()
            job.set_result((sample(.52, .49, telephone=False), 0., .95, 0., not clean, None))
            gate.guard.checks.inspect_async.return_value = job
            pcm = np.arange(24000, dtype="<i2")
            gate.probe_solo(source, Mock(solo=[(1000, 12500)], overlap=[]), pcm)
            self.assertEqual(gate.guard.checks.inspect_async.call_args.args[0], pcm[1000:12500].tobytes())
            result = gate.decision([source], True)
            self.assertEqual(result["reference_ready"], clean)
            self.assertFalse(result["voice_match"])
            self.assertEqual(result["model_scores"][0]["combined"], .357)
            self.assertFalse(gate.solo_job)

    def test_repeated_alternate_blocks_automatic_confirmation(self):
        gate = self.gate()
        identity = gate.guard.identity
        first = identity.provisional = identity.reference
        identity.reference = identity.confirmation = None
        other = (sample(.01, .01, axis=2, telephone=False), 0., .99, 16000, 0., False)
        gate.track_alternative(other)
        gate.track_alternative(other)
        self.assertFalse(gate.selection_required)
        gate.cursor = 16000
        gate.track_alternative(other)
        self.assertTrue(gate.selection_required)
        gate.guard.turn = 3
        result = gate.decision([(first, 0., .99, 16000, 0., False)], True)
        self.assertEqual(result["status"], "target_selection_required")
        self.assertFalse(result["voice_match"])
        self.assertIsNone(identity.reference)

    def test_short_onset_gets_revision_without_a_neighbor_match(self):
        gate = self.gate()
        vad = lambda x: [dict(start=0, end=1800 if len(x) < 6000 else 4500)]
        audio = np.ones(7000, dtype="<i2").tobytes()
        self.assertEqual(gate.feed(audio[:10000], vad, 1, False), b"")
        self.assertFalse(gate.guard.checks.inspect_async.called)
        future = Future()
        future.set_result((gate.guard.identity.reference, 0., .95, 0., False, None))
        gate.guard.checks.inspect_async.return_value = future
        out = gate.feed(audio[10000:], lambda x: [dict(start=0, end=len(x))], 1, True)
        self.assertEqual(out, audio)

    def test_uncertain_tail_grace_is_bounded(self):
        gate = self.gate()
        gate.filtered.append((10000, 16000, "busy"))
        self.assertIsNone(gate.revise_endpoint(8000, 24000, 24000))
        self.assertEqual(gate.revise_endpoint(8000, 24000, 30000), 24000)
        gate.filtered.clear()
        gate.filtered.append((10000, 16000, "competing_voice"))
        self.assertEqual(gate.revise_endpoint(8000, 24000, 24000), 24000)

    def test_channel_permutations_do_not_change_selected_identity(self):
        from itertools import permutations
        from playback.separate import select
        rows = ((.1, .1), (.36, .4), (.1, .17))
        for order in permutations(rows):
            self.assertEqual(order[select(order)], rows[1])
        self.assertIsNone(select([[.01, .01], [.21, .21], [.05, .05]]))

    def test_capture_silence_ignores_gate_mask(self):
        from playback.turn_routing import TurnStream
        from detector import LANGUAGES
        gate = self.gate()
        gate.guard.checks.inspect_async.return_value = None
        model = Mock(languages=LANGUAGES)
        model.speech_regions.side_effect = lambda x: [dict(start=0, end=len(x))] if np.any(x) else []
        stream = TurnStream(model, speaker_guard=gate.guard)
        stream.speech_regions = model.speech_regions
        result = stream.feed(np.full(16000, 500, "<i2").tobytes(), final=True)
        self.assertEqual(result["silence"]["total"], 0)
        self.assertEqual(result["speaker_timing"]["uncertain_ms"], 1000)
        self.assertFalse(result["turns"])

    def test_extracted_speech_cannot_train(self):
        gate = self.gate()
        gate.guard.turn = 4
        result = gate.decision([(gate.guard.identity.reference, 0., .99, 16000, 0., False, "isolated")], True)
        self.assertFalse(gate.voice_examples)
        self.assertFalse(result["voice_match"])
