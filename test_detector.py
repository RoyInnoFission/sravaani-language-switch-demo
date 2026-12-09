import unittest
from unittest.mock import Mock

from detector import Change, HOP, Observation, Span, route


class RouteTests(unittest.TestCase):
    def events(self, labels):
        packets = [bytes(HOP * 2) for _ in labels]
        votes = [Observation(True, label, .95, .8) for label in labels]
        return list(route(packets, Mock(side_effect=votes), "hi"))

    def test_switches_back_without_losing_speech(self):
        events = self.events(["hi", "hi", "bn", "bn", "bn", "hi", "hi"])
        switches = [event for event in events if isinstance(event, Change)]
        self.assertEqual([(s.previous, s.language) for s in switches], [("hi", "bn"), ("bn", "hi")])
        spans = [event for event in events if isinstance(event, Span)]
        self.assertEqual(spans[0].start, 0)
        self.assertEqual(spans[-1].end, 7 * HOP)
        self.assertEqual([s.end for s in spans[:-1]], [s.start for s in spans[1:]])
        for span in spans:
            self.assertEqual(len(span.pcm), (span.end - span.start) * 2)
        for switch in switches:
            self.assertLess(switch.boundary, switch.confirmed_at)

    def test_isolated_vote_does_not_switch(self):
        events = self.events(["hi", "bn", "hi"])
        self.assertFalse(any(isinstance(e, Change) for e in events))

    def test_trailing_unconfirmed_vote_is_visible(self):
        events = self.events(["hi", "hi", "bn"])
        self.assertTrue(events[-1].unconfirmed)
        self.assertEqual(events[-1].language, "hi")

    def test_silence_has_no_transcript(self):
        observe = Mock(return_value=Observation(False))
        self.assertEqual(list(route([bytes(2 * HOP)], observe, "hi")), [])


if __name__ == "__main__":
    unittest.main()
