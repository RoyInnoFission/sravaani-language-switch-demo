import unittest
from unittest.mock import Mock

from detector import Change, HOP, Observation, Span, language_cut, local_transition, route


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

    def test_short_insert_requires_two_local_votes_and_a_pause_at_the_bracket(self):
        hi, bn = (Observation(True, lang, .95, .8) for lang in ("hi", "bn"))
        votes = [hi, hi, hi, hi, bn, Observation(True)]
        packets = [i.to_bytes(2, "little") * HOP for i in range(len(votes))]
        for pause_start, expected in [(3.25, True), (2.0, False)]:
            regions = [{"start":0, "end":int(pause_start*HOP)},
                       {"start":int((pause_start+.5)*HOP), "end":6*HOP}]
            events = list(route(packets, Mock(side_effect=votes), "hi", speech_regions=lambda _: regions,
                                local_observe=Mock(side_effect=[bn, bn, hi])))
            switches = [e for e in events if isinstance(e, Change)]
            self.assertEqual(bool(switches), expected)
            if expected:
                self.assertEqual(switches, [Change("hi", "bn", int(3.5*HOP), 6*HOP)])
            self.assertEqual(b"".join(e.pcm for e in events if isinstance(e, Span)), b"".join(packets))

    def test_uncertain_window_cannot_authorize_a_switch_but_can_refine_an_existing_one(self):
        hi, bn = (Observation(True, lang, .95, .8) for lang in ("hi", "bn"))
        votes = [bn, Observation(True), bn, hi]
        pcm = bytes(12*HOP)
        for confirmed, expected in [(False, None), (True, int(4.0*HOP))]:
            point = local_transition(pcm, 6*HOP, "hi", "bn", Mock(side_effect=votes),
                                     3*HOP//2, confirmed=confirmed)
            self.assertEqual(point, expected)

    def test_trailing_unconfirmed_vote_is_visible(self):
        events = self.events(["hi", "hi", "bn"])
        self.assertTrue(events[-1].unconfirmed)
        self.assertEqual(events[-1].language, "hi")

    def test_silence_has_no_transcript(self):
        observe = Mock(return_value=Observation(False))
        self.assertEqual(list(route([bytes(2 * HOP)], observe, "hi")), [])

    def test_leading_silence_is_excluded_from_initial_transcript(self):
        observe = Mock(side_effect=[Observation(False), Observation(True, "hi", .95, .8)])
        span, = route([bytes(2 * HOP)] * 2, observe, "hi")
        self.assertEqual((span.start, span.end), (HOP, 2 * HOP))

    def test_short_pause_keeps_both_utterances_sample_exact(self):
        left, right = 18 * HOP // 10, 34 * HOP // 10
        pcm = b"\x01\x00" * left + bytes(2 * (right-left)) + b"\x02\x00" * (5 * HOP-right)
        regions = [{"start": 0, "end": left}, {"start": right, "end": 5 * HOP}]
        votes = [Observation(True, "hi", .9, .8)] * 2 + [Observation(False)]
        votes += [Observation(True, "bn", .9, .8)] * 2
        for packet_size in (2 * HOP, 1234):
            with self.subTest(packet_size=packet_size):
                packets = (pcm[i:i+packet_size] for i in range(0, len(pcm), packet_size))
                old, change, new = route(packets, Mock(side_effect=votes), "hi",
                                         speech_regions=lambda _: regions)
                boundary = (left + right) // 2
                self.assertEqual(change, Change("hi", "bn", boundary, 5 * HOP))
                self.assertEqual((old.end, new.start), (boundary, boundary))
                self.assertEqual(new.pcm, pcm[2*boundary:])
                self.assertEqual(old.pcm + new.pcm, pcm)

    def test_long_pause_preserves_warning_and_next_speech_onset(self):
        hi, bn = (Observation(True, lang, .95, .8) for lang in ("hi", "bn"))
        votes = [hi, bn] + [Observation(False)] * 4 + [bn, bn]
        old, change, new = route([bytes(2 * HOP)] * len(votes), Mock(side_effect=votes), "hi")
        self.assertEqual((old.end, old.unconfirmed), (2 * HOP, True))
        self.assertEqual((change.boundary, change.confirmed_at), (new.start, 8 * HOP))
        self.assertLessEqual(new.start, 6 * HOP)
        self.assertEqual((new.language, new.end), ("bn", 8 * HOP))

    def test_isolated_votes_separated_by_silence_do_not_confirm(self):
        other = Observation(True, "bn", .95, .8)
        votes = [other, Observation(False), other]
        events = list(route([bytes(2 * HOP)] * len(votes), Mock(side_effect=votes), "hi"))
        self.assertFalse(any(isinstance(event, Change) for event in events))

    def test_continuous_speech_without_a_pause_uses_provisional_center(self):
        pcm = b"\xff\x01" * (4 * HOP)
        self.assertEqual(language_cut(pcm, 2 * HOP, lambda _: [{"start": 0, "end": 4 * HOP}]),
                         2 * HOP)

    def test_pause_after_first_new_language_vote_cannot_move_boundary_forward(self):
        pcm = b"\xff\x01" * (5 * HOP)
        regions = [{"start": 0, "end": 2 * HOP}, {"start": 7 * HOP // 2, "end": 4 * HOP}]
        self.assertEqual(language_cut(pcm, HOP, lambda _: regions, first_vote_end=3 * HOP), HOP)

    def test_switch_after_buffer_trim_preserves_audio_and_absolute_time(self):
        packets = [i.to_bytes(2, "little") * HOP for i in range(25)]
        labels = ["hi"] * 23 + ["bn", "bn"]
        observe = Mock(side_effect=[Observation(True, label, .95, .8) for label in labels])
        events = list(route(packets, observe, "hi"))
        spans = [e for e in events if isinstance(e, Span)]
        change, = [e for e in events if isinstance(e, Change)]
        self.assertGreater(len(spans), 2)
        self.assertEqual(b"".join(e.pcm for e in spans), b"".join(packets))
        self.assertEqual((change.boundary, change.confirmed_at), (spans[-1].start, 25 * HOP))
        self.assertEqual(spans[-1].language, "bn")


if __name__ == "__main__":
    unittest.main()
