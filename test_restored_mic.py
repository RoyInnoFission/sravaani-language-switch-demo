import os
import unittest
from unittest.mock import Mock, patch
from playback.speech_check import CallerIdentity, SpeakerGuard


class RestoredMicTests(unittest.TestCase):
    def gate(self, focus):
        with patch.dict(os.environ, SRAVAANI_CALLER_FOCUS=focus, SRAVAANI_CALLER_FUSION="wideband",
                        SRAVAANI_SEGMENT_GATE="on", SRAVAANI_ADAPTIVE_CALLER="on",
                        SRAVAANI_FIRST_REPLY="on"):
            return SpeakerGuard(Mock(), CallerIdentity(isolate_caller=False), require_match=True).gate

    def test_classic_loop_uses_existing_controls_without_setup(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from run_live_test import build_page
        with TemporaryDirectory() as root, patch.dict(os.environ, SRAVAANI_CALLER_FOCUS="off",
                SRAVAANI_CLASSIC_MIC="on", SRAVAANI_ADAPTIVE_CALLER="on"):
            path = Path(root)/"test.html"
            build_page(path, 18284)
            html = path.read_text(encoding="utf8")
            self.assertIn('data-classic="on"', html)
            self.assertIn("Finished replies appear below, newest first.", html)
            self.assertIn('id="focusReport"', html)
            self.assertNotIn("Which voices to keep", html)
            self.assertNotIn("Waiting for retry", html)

    def test_classic_and_endpoint_lab_can_be_rendered_from_the_same_checkout(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from run_live_test import build_page
        with TemporaryDirectory() as root, patch.dict(os.environ, SRAVAANI_CALLER_FOCUS="off",
                SRAVAANI_CLASSIC_MIC="on", SRAVAANI_ADAPTIVE_CALLER="on"):
            path = Path(root)/"test.html"
            build_page(path, 18284)
            html = path.read_text(encoding="utf8")
            self.assertIn('data-classic="on"', html)
            self.assertIn("X-Draft-Offset", html)
            self.assertIn("X-Retention", html)
            build_page(path, 18254, lab=True, endpoint=True)
            html = path.read_text(encoding="utf8")
            self.assertIn('data-lab', html)
            self.assertNotIn('data-classic="on"', html)
            self.assertNotIn('id="alternateDraft"', html)

    def test_one_provisional_mismatch_does_not_silence_future_drafts(self):
        from playback.direct_caption import classic_exclusions
        from test_caller_fusion import sample
        gate = self.gate("off")
        gate.guard.identity.provisional = sample(1., 1., telephone=False)
        evidence = (sample(.01, .01, telephone=False), 0., .9, 16000, False, False)
        gate.track_alternative(evidence)
        gate.record_span(0, 16000, 0, 0, "other", False, evidence, 0., False)
        self.assertEqual(classic_exclusions(gate), [])
        gate.cursor = 16000
        gate.track_alternative(evidence)
        self.assertEqual(classic_exclusions(gate), [[0, 16640], [15360, 32640]])
        self.assertIsNone(gate.guard.identity.reference)

    def test_second_track_cannot_identify_or_delete_the_caller(self):
        from playback.direct_caption import classic_exclusions
        from test_caller_fusion import sample
        gate = self.gate("off")
        gate.classic_browser = True
        gate.guard.identity.provisional = sample(1., 1., telephone=False)
        evidence = (sample(.01, .01, telephone=False), 0., .9, 16000, False, False)
        for gate.cursor in (0, 16000, 32000):
            gate.track_alternative(evidence)
            gate.record_span(gate.cursor, gate.cursor+16000, 0, 0, "other", False, evidence, 0., False)
        self.assertEqual([p["track"] for p in gate.spans], [1, 1, 1])
        self.assertTrue(gate.selection_required)
        self.assertTrue(classic_exclusions(gate))
        self.assertIn((0, 16000), gate.corroborated_others)
        self.assertIsNone(gate.guard.identity.reference)

    def test_candidate_cancel_expire_and_background(self):
        gate = self.gate("off")
        gate.filtered.append((11000, 18000, "other"))
        self.assertIsNone(gate.candidate_boundary(8000, 24000, 24000))
        self.assertIsNone(gate.candidate_boundary(26000, None, 27000))
        self.assertEqual(gate.endpoint_cancellations, 1)
        self.assertEqual(gate.candidate_boundary(8000, 24000, 31000), 24000)
        gate.guard.identity.reference = object()
        self.assertEqual(gate.candidate_boundary(8000, 24000, 24000), 24000)

    def test_old_and_new_first_packet(self):
        packet = b"ab"*2560
        self.assertEqual(self.gate("off").feed(packet, Mock(), 1, False), packet)
        self.assertEqual(self.gate("on").feed(packet, Mock(), 1, False), b"")
