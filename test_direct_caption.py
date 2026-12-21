import unittest
from unittest.mock import Mock
from playback.focus import FocusGate
from playback.speech_check import CallerIdentity


class DirectTests(unittest.TestCase):
    def test_six_short_windows_withhold_every_sample_from_guarded_decoder(self):
        gate = FocusGate(Mock(identity=CallerIdentity(isolate_caller=False), during_playback=False))
        def short(pcm):
            return [dict(start=0, end=4000)]
        audio = b"\x10\x01"*80000
        out = b"".join(gate.feed(audio, short, 1, False) for _ in range(6))
        out += gate.feed(b"", lambda _: [], 1, True)
        self.assertEqual(out, bytes(len(audio)*6))
        self.assertEqual(gate.timing()["passed_ms"], 0)
        self.assertFalse(gate.matches)
