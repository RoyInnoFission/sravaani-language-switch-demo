import unittest

import numpy as np

from playback.silence import SilenceTracker


class SilenceTests(unittest.TestCase):
    def test_exactly_one_ms_excluded_and_gap_survives_packet_boundary(self):
        tracker = SilenceTracker(16000)
        first = np.array([0] * 16 + [100] + [0] * 8, dtype="<i2")
        self.assertEqual(tracker.feed(first)["intervals"], [])
        reading = tracker.feed(np.array([0] * 9 + [100], dtype="<i2"))
        self.assertEqual(reading["total"], 1)
        self.assertEqual(reading["intervals"],
                         [{"start_ms": 1.0625, "end_ms": 2.125, "duration_ms": 1.0625}])
        self.assertEqual(tracker.within(0, 35)["intervals"], reading["intervals"])

    def test_stop_closes_trailing_silence_once(self):
        tracker = SilenceTracker(16000)
        reading = tracker.feed(np.array([100] + [40] * 32, dtype="<i2"))
        self.assertEqual(reading["ongoing"]["duration_ms"], 2)
        stopped = tracker.feed(np.empty(0, dtype="<i2"), final=True)
        self.assertEqual(stopped["intervals"], [reading["ongoing"]])
        self.assertIsNone(stopped["ongoing"])
        self.assertEqual(tracker.feed(np.empty(0, dtype="<i2"), final=True)["total"], 1)
