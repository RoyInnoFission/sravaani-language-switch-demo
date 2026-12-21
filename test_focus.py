import unittest
from concurrent.futures import Future
from unittest.mock import Mock
import numpy as np
from playback.focus import OpeningBuffer


def vad(x):
    return [dict(start=0, end=len(x))]


def done(value):
    job = Future()
    job.set_result(value)
    return job


class BufferTests(unittest.TestCase):
    def test_exact_non_overlapping_crops_and_release(self):
        buf = OpeningBuffer()
        x = np.arange(50000, dtype=np.int16).tobytes()
        buf.append(x[:16000])
        self.assertFalse(buf.plan(vad, False))
        buf.append(x[16000:])
        self.assertTrue(buf.plan(vad, False))
        checks = Mock()
        checks.inspect_async.side_effect = [done(1), done(2)]
        self.assertTrue(buf.inspect(checks, False))
        self.assertEqual(b"".join(c.args[0] for c in checks.inspect_async.call_args_list), x[:96000])
        self.assertEqual(buf.results, [1, 2])
        buf.clear()
        self.assertFalse(buf.data)
        self.assertFalse(buf.results)

    def test_backlog_and_late_future(self):
        buf = OpeningBuffer()
        buf.append(bytes(96000))
        buf.plan(vad, False)
        job = Future()
        checks = Mock()
        checks.inspect_async.return_value = job
        self.assertFalse(buf.inspect(checks, False))
        with self.assertRaises(ValueError):
            buf.append(bytes(224000))
        buf.clear()
        self.assertTrue(job.cancelled())

    def test_no_bridging_handoff(self):
        buf = OpeningBuffer()
        buf.append(bytes(96000))
        with self.assertRaises(ValueError):
            buf.plan(lambda _: [dict(start=0, end=10000), dict(start=20000, end=48000)], True)
