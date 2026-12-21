from concurrent.futures import Future
from types import SimpleNamespace
import unittest

import numpy as np

from playback.caller_isolation import CallerIsolation


class DelayedIsolation:
    def __init__(self):
        self.tail = np.empty(0, dtype=np.float32)

    def push(self, audio):
        combined = np.concatenate((self.tail, audio / 2))
        self.tail = combined[-4:]
        return combined[:-4]

    def flush(self):
        return self.tail


class CallerIsolationTests(unittest.TestCase):
    def test_enrollment_waits_for_next_turn_and_flush_preserves_sample_order(self):
        pending = Future()
        isolation = CallerIsolation(SimpleNamespace(prepared=pending))
        packet = np.arange(6, dtype="<i2") * 100
        self.assertEqual(isolation.feed(packet.tobytes(), final=False, between_turns=True), packet.tobytes())
        template = DelayedIsolation()
        pending.set_result(template)
        self.assertEqual(isolation.feed(packet.tobytes(), final=False, between_turns=False), packet.tobytes())
        first = isolation.feed(packet.tobytes(), final=False, between_turns=True)
        rest = isolation.feed(packet.tobytes(), final=True, between_turns=False)
        np.testing.assert_array_equal(np.frombuffer(first + rest, dtype="<i2"), np.tile(packet // 2, 2))
        self.assertEqual(isolation.status, "active")
        self.assertEqual(len(template.tail), 0)

    def test_failure_silences_previously_buffered_input_and_marks_isolation_unavailable(self):
        prepared = Future()
        template = DelayedIsolation()
        prepared.set_result(template)
        isolation = CallerIsolation(SimpleNamespace(prepared=prepared))
        packet = np.arange(8, dtype="<i2") * 200
        first = isolation.feed(packet.tobytes(), final=False, between_turns=True)
        self.assertEqual(len(first), 8)

        def fail(_audio):
            raise ValueError("simulated model failure")

        isolation.stream.push = fail
        with self.assertLogs("playback.caller_isolation", "ERROR"):
            rest = isolation.feed(packet.tobytes(), final=True, between_turns=False)
        self.assertEqual(rest, bytes(24))
        self.assertEqual(isolation.feed(packet.tobytes(), final=True, between_turns=True), bytes(16))
        self.assertEqual(isolation.status, "unavailable")
