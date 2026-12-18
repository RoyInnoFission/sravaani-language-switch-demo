import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
from playback import bengali_final as bn
from playback.ctc_search import prefix_decode
from playback.turn_routing import TurnStream, RATE


class PrecisionTests(unittest.TestCase):
    def test_context_tracks_last_completed_word_even_across_blank(self):
        ids = np.array([[1], [1], [2], [3], [4]])
        weights = np.array([[0., 1.], [1., 0.], [0., 1.], [0., 1.], [0., 1.]])
        weight = Mock(return_value=1.)
        prefix_decode(ids, weights, pieces={1:"▁কল", 2:"কাতা", 3:"▁থেকে", 4:"▁বলছি"},
                      width=1, render=str, context_weight=weight)
        weight.assert_any_call("কলকাতা", "থেকে")
        weight.assert_any_call("থেকে", "বলছি")

    def test_context_is_bounded_with_unseen_or_non_bengali_words(self):
        ctx = bn.Context(Path(__file__).parent / "assets/bn-context.npz")
        self.assertTrue(0 < ctx.weight("আমি", "অআঈউক") < 1)
        self.assertEqual(ctx.weight("এখন", "report"), 1.)
        self.assertEqual(ctx.weight("এখন", "৯"), 1.)
        self.assertGreater(ctx.weight("বাংলাদেশের", "রাজধানী"), ctx.weight("", "রাজধানী"))

    def test_eligibility_keeps_script_switches_numbers_and_custom_vocabulary(self):
        for text in ["আমি যাব meeting এ", "আমি যাব তুমি कहाँ", "আমি ৩ দিন", "আজ 5 দিন",
                     "अच्छा फिर क्या हुआ", "hello there", "আজ কি चलो घर", ""]:
            self.assertFalse(bn.eligible([dict(text=text)]))
        self.assertFalse(bn.eligible([dict(text="দেব সেন", decoder="ctc-ws")]))
        self.assertTrue(bn.eligible([dict(text="আমি কলকাতা থেকে বলছি")]))
        self.assertTrue(bn.eligible([dict(text="अच्छा আমাকে বলতে হবে")]))

    def test_unavailable_or_failed_encoder_returns_control_to_previous_decoder(self):
        audio = np.ones(RATE, "<i2")
        with patch.object(bn, "prepare", return_value=None):
            self.assertIsNone(bn.recognize(audio, "আমার নাম"))
        model = Mock()
        model.emissions.side_effect = RuntimeError()
        with patch.object(bn, "prepare", return_value=(model, None, None)), self.assertLogs(bn.__name__):
            self.assertIsNone(bn.recognize(audio, "আমার নাম"))

    def test_final_gate_and_preservation_of_raw_transcript(self):
        class Model:
            languages = ["bn", "hi", "en"]
            bengali_precision = Mock(return_value="আমি আসছি")
        stream = TurnStream(Model())
        audio = np.ones(RATE, "<i2")
        raw = {"text":"আগের", "token_ids":[1], "pieces":["আগের"]}
        row = dict(text="আমি আসি", start=0., end=1., language="bn", raw_ctc=raw)
        region = dict(start=0, end=RATE)
        with patch.dict(os.environ, SRAVAANI_BENGALI_PRECISION="0"):
            self.assertIsNone(stream.final_bengali_reading(audio,[region],[row],{}))
        self.assertIsNone(stream.final_bengali_reading(audio,[dict(region,tentative=True)],[row],{}))
        Model.bengali_precision.assert_not_called()
        with patch.dict(os.environ, SRAVAANI_BENGALI_PRECISION="1"), patch(
                "playback.turn_routing.roman_bangla", return_value="ami aschhi"):
            rows, decision = stream.final_bengali_reading(audio,[region],[row],{})
        self.assertEqual(rows[0]["text"],"আমি আসছি")
        self.assertEqual(rows[0]["raw_ctc"],raw)
        self.assertEqual(rows[0]["roman_bangla"],"ami aschhi")
        self.assertEqual(decision["counts"]["bn"],2)
