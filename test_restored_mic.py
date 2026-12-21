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

    def test_old_and_new_first_packet(self):
        packet = b"ab"*2560
        self.assertEqual(self.gate("off").feed(packet, Mock(), 1, False), packet)
        self.assertEqual(self.gate("on").feed(packet, Mock(), 1, False), b"")
