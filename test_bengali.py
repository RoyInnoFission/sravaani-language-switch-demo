import unittest
from unittest.mock import Mock, patch

import numpy as np

from playback import bengali
from playback.live_caption import LiveCaption
from playback.turn_routing import RATE, TurnStream


class BengaliSearchTests(unittest.TestCase):
    def setUp(self):
        self.asr = Mock(blank=0, allowed={"mixed": np.arange(5), "bn": np.arange(5)})
        pieces = ["", "▁আমি", "▁খমঝফ", "▁আছি", "▁আচ্ছা"]
        self.asr.sp.id_to_piece.side_effect = pieces.__getitem__
        self.asr.sp.decode.side_effect = lambda path: "".join(pieces[i] for i in path).replace("▁", " ").strip()
        self.scores = np.log(np.array([[1e-9, .999, 1e-9, 1e-9, 1e-9],
                                       [1e-9, 1e-9, .55, .45, 1e-9]]))

    def test_acoustically_close_word_can_win_but_clear_rare_word_survives(self):
        self.assertEqual(bengali.rescore(self.asr, self.scores, "আমি খমঝফ"), "আমি আছি")
        self.scores[1, 3] = -25.
        self.assertEqual(bengali.rescore(self.asr, self.scores, "আমি খমঝফ"), "আমি খমঝফ")

    def test_do_not_penalize_unfinished_live_word(self):
        self.assertEqual(bengali.rescore(self.asr, self.scores, "আমি খমঝফ", live=True), "আমি খমঝফ")

    def test_early_script_guess_does_not_override_english_preview(self):
        view = LiveCaption(self.asr)
        self.asr.emissions.return_value = self.scores
        with patch("playback.bengali.rescore", return_value="আমি আছি") as search:
            for samples in [2 * RATE, 3 * RATE]:
                view.update(np.ones(samples, "<i2"), [{"start": RATE, "end": samples}],
                            language="en", prepared=None, fixed="")
            search.assert_not_called()
            self.assertEqual(view.start, RATE - RATE // 8)
            view.update(np.ones(4 * RATE, "<i2"), [{"start": RATE, "end": 4 * RATE}],
                        language="bn", prepared=None, fixed="")
            search.assert_called_once()
            self.assertLess(view.start, RATE - RATE // 8)

    def test_mixed_language_digits_and_standalone_words_abstain(self):
        for text in ("আমি এখন meeting এ", "হ্যাঁ আমি ठीक हूँ", "বলুন ১২ টাকা", "বলুন 12 টাকা",
                     "সোমবার", "अच्छा ठीक है", "hello there", "मैं ठीक हूँ", ""):
            with self.subTest(text=text):
                self.assertEqual(bengali.rescore(self.asr, self.scores, text), text)
        self.asr.sp.decode.assert_not_called()

    def test_greeting_requires_matching_audio_and_unchanged_suffix(self):
        scores = np.log(np.eye(5)[[4, 1, 3]] + 1e-12)
        self.assertEqual(bengali.rescore(self.asr, scores, "अच्छा আমি আছি"), "আচ্ছা আমি আছি")
        for text in ("हाँ আমি আছি", "अच्छा আমি যাব"):
            self.assertEqual(bengali.rescore(self.asr, scores, text), text)

    def test_context_never_crosses_span_and_cached_result_keeps_raw_evidence(self):
        stream = TurnStream(Mock(languages=["bn", "hi", "en"], asr=self.asr))
        pcm = np.ones(2 * RATE, dtype="<i2")
        pcm[:RATE] = 9
        self.asr.emissions.return_value = self.scores
        row = {"start": 1., "end": 2., "text": "আমি খমঝফ", "language": "bn",
               "raw_ctc": {"text": "unchanged"}, "decoder": "multilingual"}
        regions = [{"start": RATE + RATE // 2, "end": 2 * RATE}]
        with patch("playback.turn_routing.roman_bangla", return_value="ami achhi"):
            for _ in range(2):
                rows, decision = stream.bengali_reading(pcm, regions, [row], {})
                self.assertEqual(rows[0]["text"], "আমি আছি")
                self.assertEqual(rows[0]["roman_bangla"], "ami achhi")
                self.assertEqual(rows[0]["raw_ctc"]["text"], "unchanged")
                self.assertEqual(decision["counts"]["bn"], 2)
        self.assertEqual(row["text"], "আমি খমঝফ")
        self.asr.emissions.assert_called_once()
        self.assertNotIn(9, np.frombuffer(self.asr.emissions.call_args.args[0], dtype="<i2"))

    def test_custom_terms_and_tentative_speech_bypass_search(self):
        stream = TurnStream(Mock(languages=["bn", "hi", "en"], asr=self.asr))
        for decoder, tentative in (("ctc-ws", False), ("multilingual", True)):
            row = {"start": 0., "end": 1., "text": "আমি আছি", "decoder": decoder}
            regions = [{"start": RATE // 2, "end": RATE, "tentative": tentative}]
            rows, _ = stream.bengali_reading(np.ones(RATE, "<i2"), regions, [row], {})
            self.assertIs(rows[0], row)
        self.asr.emissions.assert_not_called()
