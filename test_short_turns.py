import unittest
from unittest.mock import Mock

from detector import RATE
from short_turns import refine_short_turns, replace_turn


def span(start, end, language="bn"):
    return {"type":"span", "language":language, "start_s":start, "end_s":end,
            "unconfirmed_change":False}


class ShortTurnTests(unittest.TestCase):
    def test_isolated_evidence_needs_both_phrase_support_and_a_return(self):
        lid = Mock()
        lid.speech_regions.return_value = [
            {"start":0, "end":2*RATE},
            {"start":3*RATE, "end":5*RATE},
            {"start":6*RATE, "end":8*RATE},
        ]
        votes = [(2*RATE, "bn"), (5*RATE, "hi"), (7*RATE, "bn")]
        for support, observations, expected in [(True, votes, 2), (False, votes, 0), (True, votes[:2], 0)]:
            events = [span(0, 4), span(4, 8)]
            lid.supports_phrase.return_value = support
            refine_short_turns(events, observations, 8*RATE, lambda a,b: bytes(2*(b-a)), lid)
            switches = [e for e in events if e["type"] == "switch"]
            self.assertEqual(len(switches), expected)
            if expected:
                self.assertEqual([e["boundary_s"] for e in switches], [2.9, 5.9])
                self.assertTrue(all(e["confirmed_at_s"] >= 7 for e in switches))
                spans = [e for e in events if e["type"] == "span"]
                self.assertEqual([(e["start_s"],e["end_s"]) for e in spans], [(0,2.9),(2.9,5.9),(5.9,8)])

    def test_protected_voiced_return_and_discarded_silence(self):
        events = [span(0,3.5), {"type":"switch","from":"bn","to":"hi","boundary_s":3.5,"confirmed_at_s":5},
                  span(3.5,5,"hi"), {"type":"switch","from":"hi","to":"bn","boundary_s":5,"confirmed_at_s":7},
                  span(5,9)]
        self.assertFalse(replace_turn(events,3,7,5.6,"bn","hi",8))
        self.assertFalse(replace_turn([span(0,4),span(5,8)],3,6,5.4,"bn","hi",7))


if __name__ == "__main__":
    unittest.main()
