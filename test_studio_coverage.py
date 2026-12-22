"""Display-only coverage checks. No speech data needed."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from playback.caller_review import classify, matching_fraction, preview_supported
from playback.studio import Studio, Protected
from playback.rehearsal import Rehearsal
from playback.caller_review import Designation
from test_phase7b import fake_bank


class ReviewCoverage(TestCase):
    def test_partial_never_becomes_a_complete_turn(self):
        clean = dict(start=0, end=16000, clean=True, match=True)
        rest = dict(start=16000, end=32000, overlap=True, clean=False)
        speaker = dict(status="overlap", probes=[clean, rest])
        card = dict(speaker=speaker, text="example", recognition="VoxLock")
        self.assertEqual(classify(card, 0, True), "partial")
        self.assertEqual(classify(card, 1, True), "unassigned")
        self.assertEqual(classify(card, 0, False), "unassigned")
        rest["end"] += 1
        self.assertEqual(classify(card, 0, True), "conflict")
        rest["end"] = 24000
        speaker["status"] = "incomplete_coverage"
        self.assertEqual(classify(card, 0, True), "partial")
        rest.update(clean=True, match=False)
        self.assertEqual(matching_fraction(speaker["probes"]), 0)
        self.assertEqual(classify(card, 0, True), "uncertain")
        self.assertEqual(matching_fraction([]), 0)

    def test_preview_counts_duration_including_tentative_speech(self):
        bank = fake_bank()
        bank.anchors = (object(), object())
        bank.enc.compare = Mock(return_value=({}, True))
        weak = dict(start=16000, end=32000, tentative=True)
        bank.model.speech_regions = lambda x: [dict(start=0, end=16000), weak]
        s = NS(ev=bank, local=bank.model, cursor=0, activation=0,
               routed=bytes(80000), raw=bytes(80000))
        self.assertTrue(preview_supported(s))
        weak["end"] += 1
        self.assertFalse(preview_supported(s))

    def test_aligned_levels_do_not_include_pre_enrollment_samples(self):
        s = Studio.__new__(Studio)
        s.role = Designation()
        s.role.confirmed = True
        s.activation = 1
        s.routed = bytes(6)
        s.raw = bytes([255, 127, 3, 0, 3, 0])
        s.dialogue = Rehearsal()
        with patch.object(Protected, "feed", return_value=dict(draft="", cards=[])):
            s.feed(b"", True)
        self.assertEqual(s.levels, {"input": 3., "routed": 0.})
