from types import SimpleNamespace
from unittest import TestCase

from playback.caller_review import Designation
from test_phase7b import fake_bank


class GuidedRecovery(TestCase):
    def setUp(self):
        self.role = Designation()
        bank = fake_bank()
        self.s = SimpleNamespace(raw=bytearray(), local=bank.model, ev=bank)

    def reply(self, n):
        a = len(self.s.raw) // 2
        self.s.raw.extend(bytes(2*n))
        self.role.consider(self.s, dict(sample_start=a, sample_end=a+n,
                                        boundary=dict(forced=False)))
        return self.role.status()

    def test_bad_first_freezes_and_discards_queued_speech(self):
        self.assertEqual(self.reply(24000), "retry")
        self.assertEqual(self.role.failed, 1)
        self.assertEqual(self.reply(64000), "retry")
        self.role.retry(self.s)
        self.assertEqual(self.role.floor, 88000)
        self.role.consider(self.s, dict(sample_start=0, sample_end=88000,
                                        boundary=dict(forced=False)))
        self.assertEqual(self.role.status(), "first")
        self.assertEqual(self.reply(64000), "second")
        self.assertEqual(self.role.intervals, [(88000, 152000)])

    def test_retry_only_weak_second_then_confirm_once(self):
        self.assertEqual(self.reply(64000), "second")
        first = self.role.pending.first
        self.assertEqual(self.reply(5000), "retry")
        self.assertEqual(self.role.failed, 2)
        self.role.retry(self.s)
        self.assertIs(self.role.pending.first, first)
        self.assertEqual(self.reply(24000), "confirm")
        self.assertIsNone(self.s.ev.sample)
        self.role.confirm(self.s)
        with self.assertRaises(ValueError):
            self.role.retry(self.s)
        self.assertEqual(self.reply(64000), "confirmed")
        self.assertEqual(self.s.ev.anchor_ids, (0, 69000))

    def test_conflict_invalidates_both(self):
        self.assertEqual(self.reply(64000), "second")
        self.s.ev.enc.consistent = lambda a, b: False
        self.assertEqual(self.reply(24000), "retry")
        self.role.retry(self.s)
        self.assertEqual(self.role.status(), "first")
        self.assertIsNone(self.role.pending.first)
        self.assertFalse(self.role.intervals)
