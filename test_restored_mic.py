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

    def test_old_and_new_first_packet(self):
        packet = b"ab"*2560
        self.assertEqual(self.gate("off").feed(packet, Mock(), 1, False), packet)
        self.assertEqual(self.gate("on").feed(packet, Mock(), 1, False), b"")
