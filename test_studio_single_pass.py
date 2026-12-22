"""The office display uses one speaker decision. No enrollment or action authority."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from playback.caller_review import Designation, preview_supported
from playback.rehearsal import Rehearsal
from playback.studio import Protected, Studio
from playback.office_recovery import Recovery
from test_phase7b import fake_bank


class SinglePass(TestCase):
    def test_preview_requires_every_initial_window(self):
        bank = fake_bank()
        bank.anchors = (object(), object())
        s = NS(ev=bank, local=bank.model, cursor=0, activation=0,
               routed=bytes(128000), raw=bytes(128000))
        for last in (True, False):
            bank.enc.compare = Mock(side_effect=[({}, True), ({}, last)])
            self.assertEqual(preview_supported(s), last)
            self.assertEqual(bank.enc.compare.call_count, 2)

    def test_final_requires_presence_isolation_and_natural_end(self):
        s = Studio.__new__(Studio)
        s.role = Designation()
        s.role.confirmed = True
        s.stream = NS(open_turn=True, base=0)
        s.recovery = Recovery()
        s.activation = 100
        s.routed = bytes(100000)
        s.dialogue = Rehearsal()
        s.events = []
        for status, present, source, forced, expected in (
            ("all_windows_match", True, "VoxLock", False, "complete"),
            ("overlap", False, "VoxLock", False, "conflict"),
            ("speaker_conflict", False, "VoxLock", False, "conflict"),
            ("all_windows_match", False, "VoxLock", False, "uncertain"),
            ("all_windows_match", True, "raw", False, "uncertain"),
            ("all_windows_match", True, "VoxLock", True, "uncertain"),
        ):
            card = dict(text="example", sample_end=50000, recognition=source,
                        boundary=dict(offset=44000, forced=forced),
                        speaker=dict(status=status, presence=present,
                                     probes=[dict(start=100, end=44000)]))
            with patch.object(Protected, "feed", return_value=dict(draft="", cards=[card])):
                self.assertEqual(s.feed(b"")["cards"][0]["state"], expected)
