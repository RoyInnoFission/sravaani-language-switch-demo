"""Synthetic sample clock and speaker continuity tests for the office demo."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from playback.office_recovery import Recovery, clear_memory, PREROLL, GAP


class OfficeRecovery(TestCase):
    def setUp(self):
        self.recovery = Recovery()
        self.voice = np.ones(2, dtype=np.float32)
        self.pipe = NS(voice={"enroll_n": self.voice}, h=self.voice.copy(),
                       c=self.voice.copy(), buf=bytes(384), n_in=32000, n_out=31616)
        self.s = NS(activation=100, stream=NS(base=30000, open_turn=False),
                    raw=bytes(200000), routed=bytes(200000), cursor=200,
                    pipe=NS(stream=self.pipe), locked=Mock(), levels={},
                    preview_blocked=True, attempts=2, preview="stale")
        self.conflict = dict(display="conflict", status="overlap", words=4)

    def test_stale_background_cannot_extend_next_verification_interval(self):
        self.s.raw = np.full(32000, 1100, dtype="<i2").tobytes()
        self.recovery.update(self.s, [self.conflict], 31616)
        self.assertEqual(self.s.cursor, 30000-PREROLL)
        self.assertFalse(self.s.preview_blocked)
        self.assertEqual(self.s.preview, "")
        self.assertEqual(self.s.attempts, 0)
        self.assertTrue(self.recovery.pending)
        self.assertTrue(self.pipe.h.all())

    def test_only_quiet_after_conflict_resets_recurrence(self):
        self.recovery.update(self.s, [], 31616)
        self.assertTrue(self.pipe.h.all())
        self.s.stream.open_turn = True
        self.recovery.update(self.s, [self.conflict], 31616)
        self.assertTrue(self.pipe.h.all())
        self.s.stream.open_turn = False
        self.recovery.update(self.s, [], 32000)
        self.assertFalse(self.pipe.h.any())
        self.assertFalse(self.pipe.c.any())
        self.assertEqual(self.recovery.last_reset, 32000)
        self.assertIs(self.pipe.voice["enroll_n"], self.voice)
        self.assertTrue(self.voice.all())
        self.assertEqual(self.s.locked.check.call_count, 2)
        self.assertEqual(self.pipe.n_in-self.pipe.n_out, len(self.pipe.buf))
        self.pipe.c.fill(1)
        self.recovery.update(self.s, [self.conflict], 32000+GAP)
        self.assertTrue(self.pipe.c.all())

    def test_no_reset_over_routed_activity_or_after_good_reply(self):
        self.s.routed = np.full(32000, 800, dtype="<i2").tobytes()
        self.recovery.update(self.s, [self.conflict], 31616)
        self.assertTrue(self.recovery.pending)
        self.s.routed = bytes(200000)
        self.recovery.update(self.s, [dict(display="complete")], 50000)
        self.assertIsNone(self.recovery.last_reset)

    def test_suppression_requires_sustained_evidence_and_later_quiet(self):
        self.s.raw = np.full(48000, 800, dtype="<i2").tobytes()+bytes(64000)
        self.s.levels = dict(input=800, routed=1)
        self.recovery.update(self.s, [], 30000)
        self.assertFalse(self.recovery.pending)
        self.recovery.update(self.s, [], 46000)
        self.assertTrue(self.recovery.pending)
        self.s.levels = dict(input=0, routed=0)
        self.recovery.update(self.s, [], 64000)
        self.assertEqual(self.recovery.last_reset, 64000)

    def test_unknown_backend_and_aliased_voice_untouched(self):
        self.assertFalse(clear_memory(NS()))
        self.pipe.h = self.voice
        self.assertFalse(clear_memory(self.pipe))
        self.assertTrue(self.voice.all())
