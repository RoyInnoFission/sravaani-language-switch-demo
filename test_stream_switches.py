"""A new language must never select a mask for an earlier speech span."""
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

from acoustic_classifier import decode_path
from playback.live_caption import LiveCaption
from playback.turn_routing import HOP, RATE, TurnStream, language_anchors, preview_supported, switch_cut


@patch.dict(os.environ, SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on")
class StreamingSwitchTests(unittest.TestCase):
    def setUp(self):
        self.languages = ("hi", "bn", "en")
        self.model = Mock(languages=self.languages)
        self.model.speech_regions.side_effect = lambda pcm: [dict(start=0, end=len(pcm))]
        self.model.asr.blank = 0
        self.model.asr.allowed = {lang: np.array([0, n]) for n, lang in enumerate(self.languages, 1)}
        self.model.asr.allowed["mixed"] = np.arange(4)
        self.model.asr.emissions.side_effect = lambda data: np.tile([0., 1., 1., 1.], (20, 1))
        self.model.asr.sp.decode.side_effect = lambda ids: self.phrases[ids[0]-1]
        self.phrases = ["और बताइए", "আমি আজ সকালে বাড়ি থেকে বের হলাম", "good morning"]

    def test_live_and_final_keep_each_span_even_when_reply_majority_differs(self):
        for order in [(2, 3, 1), (1, 2, 3), (3, 2, 3)]:
            with self.subTest(order=order):
                stream = TurnStream(self.model, browser_preview=True)
                spans = []
                stream.candidates = lambda pcm, regions, final: list(spans)
                previous = ""
                for i, n in enumerate(order):
                    lang, phrase = self.languages[n-1], self.phrases[n-1]
                    spans.append(dict(start=float(i), end=float(i+1), language=lang,
                                      text=phrase, alternate=phrase))
                    stream.preview_backlog = .6
                    result = stream.feed(np.full(RATE, n, dtype="<i2").tobytes())
                    caption = result["live_preview"]
                    self.assertEqual(caption["language"], lang)
                    self.assertEqual(caption["display_language"], lang)
                    self.assertGreaterEqual(caption["agreed_words"], len(previous.split()))
                    previous = (previous + " " + phrase).strip()
                    self.assertEqual(caption["text"], previous)
                    data = self.model.asr.emissions.call_args.args[0]
                    self.assertEqual(len(data), 2*RATE)
                    self.assertTrue(np.all(np.frombuffer(data, "<i2") == n))
                final = stream.feed(b"", final=True)
                self.assertEqual(final["turns"][0]["transcript"], previous)
                self.assertEqual([s["language"] for s in final["committed"]],
                                 [self.languages[n-1] for n in order])
                self.assertIsNone(final["live_preview"])
                self.assertIsNone(stream.caption.snapshot())

    def test_acknowledgement_keeps_live_badge_and_completed_route(self):
        stream = TurnStream(self.model, browser_preview=True)
        stream.previous_turn_language = "bn"
        self.phrases[0] = "हाँ जी नहीं"
        row = dict(start=0., end=1., language="hi", text=self.phrases[0], alternate=self.phrases[0])
        stream.candidates = lambda *args: [row]
        preview = stream.feed(np.ones(RATE, dtype="<i2").tobytes())
        self.assertEqual(preview["live_preview"]["text"], self.phrases[0])
        self.assertEqual(preview["live_preview"]["display_language"], "bn")
        self.assertEqual(preview["live_route"]["language"], "bn")
        result = stream.feed(b"", final=True)
        self.assertFalse(result["committed"][0]["switch_supported"])
        self.assertEqual(result["turns"][0]["language"], "bn")
        self.assertEqual(stream.previous_turn_language, "bn")

    def test_resume_after_prepared_pause_and_late_packet(self):
        caption = LiveCaption(self.model.asr)
        original = self.phrases[1]
        pcm = np.ones(2 * RATE, dtype="<i2")
        caption.update(pcm[:RATE], [dict(start=0, end=RATE)], prepared=original, fixed="", language="bn")
        waiting = caption.update(pcm[:RATE+500], [dict(start=0, end=RATE+500)], prepared=None,
                                 fixed=original, language="en", segment_start=RATE)
        self.assertEqual(waiting["text"], original)
        self.model.asr.emissions.assert_not_called()
        result = caption.update(pcm, [dict(start=0, end=len(pcm))], prepared=None,
                                fixed=original, language="en", segment_start=RATE, catching_up=True)
        self.assertEqual(result["text"], original + " good morning")
        self.assertEqual(len(self.model.asr.emissions.call_args.args[0]), 2*RATE)
        self.assertEqual(caption.missing_onset(len(pcm) + 1), result)

    def test_english_onset_after_hindi_does_not_flash_a_false_hindi_draft(self):
        stream = TurnStream(self.model, browser_preview=True)
        stream.previous_turn_language = "hi"
        span = dict(start=0., end=.48, language="hi", text="हम", alternate="हम")
        stream.candidates = lambda pcm, regions, final: [span]
        stream.cells = [(1., [2.4, -2.4, -7.6], {})]
        # One high-scoring crop cannot gain confidence by polling it.
        for packet in (RATE, RATE//6):
            result = stream.feed(bytes(2*packet))
            self.assertTrue(result["live_language_pending"])
            self.assertIsNone(result["live_preview"])
        self.model.asr.emissions.assert_not_called()
        stream.cells.append((1., [-.2, .2, 6.1], {}))
        span.update(language="en", text="good", alternate="good", end=.96)
        result = stream.feed(bytes(2*HOP))
        self.assertFalse(result["live_language_pending"])
        self.assertEqual(result["live_preview"]["language"], "en")
        self.assertEqual(result["live_preview"]["text"], "good morning")
        self.assertEqual(stream.previous_turn_language, "hi")
        self.assertFalse(result["turns"])

    def test_pause_does_not_replace_english_with_unmasked_hindi(self):
        stream = TurnStream(self.model, browser_preview=True)
        regions = [dict(start=0, end=RATE)]
        stream.caption.update(np.ones(RATE, "<i2"), regions, prepared="good morning", fixed="", language="en")
        stream.pause_key = ((0, RATE, False),)
        self.assertFalse(stream.caption_ready(dict(language="en"), regions, 0, "आरोबो लायथ"))
        self.assertFalse(stream.caption_ready(dict(language="hi"), regions, 0, "हम"))
        self.assertTrue(stream.caption_ready(dict(language="en"), regions, 0, "good morning"))

    def test_evidence_is_local_and_excludes_quiet_crops(self):
        regions = [dict(start=0, end=HOP), dict(start=2*HOP, end=4*HOP)]
        for lang, scores in [("hi", [2, -2, -5]), ("bn", [-2, 2, -4])]:
            cells = [(1., scores, {})]*4
            self.assertFalse(preview_supported(cells[:2], self.languages, regions, 0, lang))
            self.assertFalse(preview_supported(cells[:3], self.languages, regions, 2*HOP, lang))
            self.assertTrue(preview_supported(cells, self.languages, regions, 2*HOP, lang))
            self.assertTrue(preview_supported(cells[:1], self.languages, regions, 0, lang,
                                              corroborated=True))
        self.assertTrue(preview_supported([(1., [0, 0, 6], {})], self.languages, regions, 0, "en"))

    def test_third_language_does_not_erase_supported_middle_phrase(self):
        scores = np.array([[0, 5, -4]]*4 + [[0, 1, 5]]*3 + [[5, 0, -4]]*4)
        active = [True]*len(scores)
        penalty = np.array([[0, 2, 10], [2, 0, 10], [10, 10, 0]])
        scripts = [{"bn"}]*4 + [{"en"}]*3 + [{"hi"}]*4
        cells = [(1., row, {}) for row in scores]
        anchors = language_anchors(cells, active, self.languages, scripts)
        path = decode_path(scores, active, None, penalty, self.languages, anchors=anchors)
        self.assertEqual(path.tolist(), [1]*4 + [2]*3 + [0]*4)
        self.assertNotIn(2, decode_path(scores, active, None, penalty, self.languages))

    def test_silence_and_single_unconfirmed_fragment_do_not_lock_a_language(self):
        cells = [(1., [0, 0, 5], {})] * 3
        scripts = [{"en"}, set(), {"en"}]
        self.assertFalse(language_anchors(cells, [True, False, True], self.languages, scripts))
        self.assertFalse(language_anchors(cells, [True]*3, self.languages, [{"en"}, {"hi"}, {"hi"}]))

    def test_switch_uses_quiet_edge_without_cutting_twice(self):
        pcm = np.full(4*HOP, 1000, dtype="<i2")
        boundary = 2*HOP
        self.assertEqual(switch_cut(pcm, boundary), boundary)
        pcm[boundary+1600:boundary+3200] = 0
        cut = switch_cut(pcm, boundary)
        self.assertTrue(boundary + 1600 <= cut < boundary + 3200)
        self.assertEqual(switch_cut(pcm, 0), 0)
