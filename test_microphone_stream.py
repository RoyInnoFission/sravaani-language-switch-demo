import unittest
from unittest.mock import Mock

import numpy as np

from playback.live_decoder import HOP
from playback.microphone_stream import MicrophoneStream


class MicrophoneStreamTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock(languages=("hi", "bn", "en"))
        self.stream = MicrophoneStream(self.model, "bn")

    def test_noise_does_not_create_partial_language_changes(self):
        self.model.speech_regions.return_value = []
        packet = np.full(HOP, 1000, dtype="<i2").tobytes()
        for _ in range(5):
            output = self.stream.feed(packet)
            self.assertEqual(output["partial"], [])
            self.assertEqual(output["committed"], [])
        self.model.analyze.assert_not_called()
        self.assertEqual(self.stream.pcm.nbytes, 3 * len(packet))
        self.assertEqual(self.stream.base + len(self.stream.pcm), 5 * HOP)

    def test_noisy_endpoint_tolerates_a_short_hesitation_and_keeps_tail(self):
        self.model.speech_regions.return_value = [{"start":0, "end":HOP}]
        self.stream.pcm = np.full(2 * HOP, 1000, dtype="<i2")
        self.assertEqual(self.stream.cut(), 0)
        self.stream.pcm = np.full(3 * HOP + 19, 1000, dtype="<i2")
        self.assertEqual(self.stream.cut(), 3 * HOP)
        self.model.speech_regions.return_value = [{"start":0, "end":HOP},
                                                 {"start":2 * HOP, "end":3 * HOP}]
        self.stream.pcm = np.full(4 * HOP, 1000, dtype="<i2")
        self.assertEqual(self.stream.cut(), 0)
