"""Regression cases for wrong-script ASR and genuine language changes."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from playback.final_reading import verify_english
from playback.reply_preference import ReplyPreference
from playback.turn_routing import RATE, TurnStream, decide, smooth_indic_path


class ScriptConflictTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock(languages=("hi", "bn", "en"))
        self.model.speech_regions.return_value = [{"start": 0, "end": RATE}]
        self.audio = np.ones(RATE, dtype="<i2")
        self.raw = {"text": "চিপ কাফি সাপ", "token_ids": [2], "pieces": ["চিপ"]}
        self.row = dict(language="bn", text=self.raw["text"], alternate=self.raw["text"],
                        start=0., end=1., raw_ctc=self.raw)

    def stream(self, row, scores):
        stream = TurnStream(self.model)
        stream.candidates = Mock(return_value=[row])
        stream.cells = [(100., frame, {}) for frame in scores]
        return stream

    @patch("playback.turn_routing.verify_english", return_value="a cheap coffee shop")
    def test_weak_script_match_rechecked_in_both_modes(self, verify):
        for mode in ("on", "off"):
            with self.subTest(mode=mode), patch.dict(os.environ, SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE=mode):
                stream = self.stream(self.row, [[1, -1, -3], [-.3, .3, -.2], [-2, 2, -4]])
                result = stream.feed(self.audio.tobytes(), final=True)
                turn, = result["turns"]
                span, = result["committed"]
                self.assertEqual(turn["decoders"], ["en_verified"])
                self.assertEqual(turn["transcript"], "a cheap coffee shop")
                self.assertEqual(turn["counts"], dict(en=4, hi=0, bn=0, unknown=0))
                self.assertTrue(turn["decisive"])
                self.assertEqual((turn["language"], span["language"]), ("en", "en"))
                self.assertIsNone(span["roman_bangla"])
                self.assertEqual(turn["raw_ctc"], self.raw)
        self.assertEqual(verify.call_count, 2)

    @patch("playback.turn_routing.verify_english", return_value=None)
    def test_empty_english_alternative_cannot_force_a_switch(self, verify):
        stream = self.stream(dict(self.row, language="en", alternate=""), [[0, 0, 5]])
        stream.previous_turn_language = "en"
        with patch.object(stream, "bengali_reading", side_effect=lambda p, r, s, d: (s, d)):
            turn, = stream.feed(self.audio.tobytes(), final=True)["turns"]
        self.assertFalse(turn["decisive"])
        self.assertEqual(turn["language"], "en")
        self.assertEqual(turn["transcript"], self.row["text"])
        verify.assert_called_once()

    @patch.dict(os.environ, SRAVAANI_VERIFY_ENGLISH="0")
    def test_missing_verifier_holds_established_language_across_streams(self):
        stream = self.stream(self.row, [[1, -1, -3], [-.3, .3, -.2], [-2, 2, -4]])
        with patch.object(stream, "bengali_reading", side_effect=lambda p, r, s, d: (s, d)):
            turn, = stream.feed(self.audio.tobytes(), final=True)["turns"]
        self.assertFalse(turn["decisive"])
        preference = ReplyPreference()
        preference.established = True
        self.assertEqual(preference.accept(turn["transcript"], turn, "en")[2], "en")

    def test_protected_or_unambiguous_turns_skip_second_model(self):
        regions = self.model.speech_regions.return_value
        for change in [dict(text="আমি coffee চাই"), dict(text="আমি ২০ চাই"),
                       dict(context_terms=["coffee"]), dict(decoder="ctc-ws"), dict(text="আমি চাই না")]:
            row = dict(self.row, **change)
            stream = self.stream(row, [[0, 0, 5]])
            self.assertIsNone(stream.english_probe(regions, [row], decide([row])))
        stream = self.stream(self.row, [[-2, 2, -4], [-2, 2, -4]])
        self.assertIsNone(stream.english_probe(regions, [self.row], decide([self.row])))
        stream.field = "phone"
        stream.cells = [(100., [0, 0, 5], {})]
        self.assertIsNone(stream.english_probe(regions, [self.row], decide([self.row])))

    @patch("playback.turn_routing.verify_english", return_value="do not book")
    def test_repair_cannot_introduce_negation(self, verify):
        stream = self.stream(self.row, [[0, 0, 5]])
        with patch.object(stream, "bengali_reading", side_effect=lambda p, r, s, d: (s, d)):
            turn, = stream.feed(self.audio.tobytes(), final=True)["turns"]
        self.assertEqual(turn["transcript"], self.row["text"])
        verify.assert_called_once()

    @patch.dict(os.environ, SRAVAANI_VERIFY_ENGLISH="1")
    @patch("pathlib.Path.is_file", return_value=True)
    @patch("playback.final_reading.english_model")
    def test_requires_independent_language_and_clean_segments(self, model, exists):
        segment = SimpleNamespace(sequences_ids=[[1, 2]], scores=[-.2], no_speech_prob=.9)
        model.return_value.feature_extractor.return_value = np.zeros((80, 1000))
        backend = model.return_value.model
        backend.generate.return_value = [segment]
        backend.detect_language.return_value = [[("<|bn|>", .99)]]
        self.assertIsNone(verify_english(self.audio))
        backend.detect_language.return_value = [[("<|en|>", .55)]]
        self.assertIsNone(verify_english(self.audio, strong_probe=True))
        backend.generate.assert_not_called()
        backend.detect_language.return_value = [[("<|en|>", .97)]]
        with patch("faster_whisper.tokenizer.Tokenizer") as tokenizer, \
                patch("faster_whisper.transcribe.get_suppressed_tokens", return_value=[]):
            tokenizer.return_value.sot_sequence = [7, 8]
            tokenizer.return_value.decode.return_value = "Coffee shop."
            self.assertIsNone(verify_english(self.audio))
            segment.no_speech_prob = .1
            self.assertEqual(verify_english(self.audio), "coffee shop")
            self.assertIs(backend.generate.call_args.args[0], backend.detect_language.call_args.args[0])
            tokenizer.return_value.decode.return_value = "Coffee shop. Coffee shop."
            self.assertIsNone(verify_english(self.audio))
            tokenizer.return_value.decode.return_value = "Hello."
            self.assertIsNone(verify_english(self.audio))
            self.assertEqual(verify_english(self.audio, fragment=True), "hello")
            tokenizer.return_value.decode.return_value = "Cancel."
            self.assertIsNone(verify_english(self.audio, fragment=True))
            backend.detect_language.return_value = [[("<|en|>", .50)]]
            tokenizer.return_value.decode.return_value = "Greek restaurant."
            self.assertIsNone(verify_english(self.audio, fragment=True))
            self.assertEqual(verify_english(self.audio, fragment=True, strong_probe=True), "greek restaurant")
            segment.no_speech_prob = .3
            self.assertIsNone(verify_english(self.audio, fragment=True, strong_probe=True))
            exists.return_value = False
            self.assertIsNone(verify_english(self.audio))

    def test_weak_indic_islands_in_both_directions(self):
        for languages in [("hi", "bn", "en"), ("bn", "hi", "en")]:
            path = [0, 0, 1, 1, 0, 0]
            cells = [(0, [2, -2, -4], {})] * 6
            cells[2:4] = [(0, [-1, 1, -4], {})] * 2
            self.assertEqual(smooth_indic_path(path, languages, cells, [True]*6), [0]*6)
            cells[2:4] = [(0, [-2, 2, -4], {})] * 2
            self.assertEqual(smooth_indic_path(path, languages, cells, [True]*6), path)
            for real in [[0, 0, 1, 1, 1, 1], [0, 0, 2, 2, 0, 0], [0, 0, 1, 1, 1, 0], [0, 0, 1, 0, 0, 0]]:
                self.assertEqual(smooth_indic_path(real, languages, cells, [True]*6), real)

    @patch.dict(os.environ, SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on")
    def test_matching_mode_preserves_one_word_with_surrounding_context(self):
        for lang, other, text, alt in [("hi", "bn", "के", "কে"), ("bn", "hi", "কে", "के")]:
            stream = TurnStream(self.model)
            outer = dict(language=lang, text=text, alternate=text, start=0., end=1.)
            inner = dict(language=other, text=text, alternate=alt, start=1., end=1.8)
            selected, route = stream.select([outer, inner, dict(outer, start=1.8, end=3.)])
            self.assertEqual([s["text"] for s in selected], [text]*3)
            self.assertEqual(route["language"], lang)
            stream.previous_turn_language = other
            self.assertEqual(stream.select([outer])[1]["language"], other)

    def test_laughter_is_not_a_decisive_change(self):
        for text in ("हा हा हा", "হা হা হা", "ha ha ha"):
            self.assertFalse(decide([{"text": text}])["decisive"])

    @patch("playback.turn_routing.verify_english", return_value="hello")
    def test_conflicting_one_word_is_checked_without_forcing_reply_language(self, verify):
        stream = self.stream(dict(self.row, text="बबर", alternate=""), [[-2, 2, 1.9]])
        stream.previous_turn_language = "hi"
        result = stream.feed(self.audio.tobytes(), final=True)
        self.assertTrue(verify.call_args.kwargs["fragment"])
        self.assertEqual(result["committed"][0]["language"], "en")
        turn, = result["turns"]
        self.assertEqual((turn["transcript"], turn["leader"]), ("hello", "en"))
        self.assertFalse(turn["decisive"])
        self.assertEqual(turn["language"], "hi")
