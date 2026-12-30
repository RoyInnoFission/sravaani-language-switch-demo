"""Controlled CTC checks. Set SRAVAANI_TEST_TOKENIZER to override the 1.0 model path."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import sentencepiece as spm

from playback.number_ctc import profiles
from voicebot_worker import transcribe


class WorkerTests(unittest.TestCase):
    def test_input_and_silence(self):
        model = SimpleNamespace(languages=("hi", "en", "bn"))
        for language, size in (("auto", 3200), ("bn", 96002), ("en", 3198), ("hi", 3201)):
            with self.assertRaises(ValueError):
                transcribe(model, bytes(size), language, "number")
        result = transcribe(model, bytes(3200), "en", "number")
        self.assertEqual(result["status"], "no_speech")
        self.assertIsNone(result["value"])

    def test_tdt_dispatch(self):
        class TDT:
            languages = ("hi", "en", "bn")
            utterance = Mock(return_value={"value": 4})
        pcm = bytes(3200)
        self.assertEqual(transcribe(TDT(), pcm, "hi", "number")["value"], 4)
        TDT.utterance.assert_called_once_with(pcm, "hi", "number")


class DecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(os.getenv("SRAVAANI_TEST_TOKENIZER", "models/sravaani_onnx/tokenizer.model"))
        if not path.exists():
            raise unittest.SkipTest("Install the SraVaani 1.0 tokenizer for controlled checks")
        cls.sp = spm.SentencePieceProcessor(model_file=str(path))
        cls.asr = SimpleNamespace(sp=cls.sp)
        cls.model = SimpleNamespace(asr=cls.asr, languages=tuple(profiles()), speech_regions=lambda x: [1])

    def evidence(self, text):
        blank = self.sp.get_piece_size()
        ids = [blank]
        for token in self.sp.encode(text):
            ids.extend((token, blank))
        scores = np.full((len(ids), blank + 1), -30, dtype=np.float32)
        scores[np.arange(len(ids)), ids] = 0
        return scores

    def decode(self, lang, text, alternate=None):
        pcm = b"\x01\x00" * 1600
        scores = self.evidence(text)
        self.asr.emissions = Mock(side_effect=[scores, self.evidence(alternate) if alternate else scores])
        result = transcribe(self.model, pcm, lang, "number")
        if self.asr.emissions.call_count == 2:
            self.asr.emissions.assert_called_with(bytes(640) + pcm)
        return result

    def test_all_values(self):
        for lang, profile in profiles().items():
            self.assertEqual(len(profile["words"]), 101)
            for n, word in enumerate(profile["words"]):
                with self.subTest(lang=lang, value=n):
                    r = self.decode(lang, word)
                    self.assertEqual(r["status"], "ok" if n else "outside_range")
                    self.assertEqual(r["value"], n or None)
                    self.assertEqual(r["text"], word if n else "")
                    self.assertEqual(self.asr.emissions.call_count, 2)

    def test_conflict_blank_and_multiple_numbers(self):
        for text, second in (("one", "two"), ("", None), ("one two three", None)):
            r = self.decode("en", text, second)
            self.assertEqual((r["status"], r["text"], r["value"]), ("uncertain", "", None))

    def test_cross_script_bengali(self):
        for text, n in (("सोलो", 16), ("સાતાસ", 27), ("एकचल्लीस", 41), ("একासी", 81)):
            with self.subTest(text=text):
                self.assertNotIn(self.sp.unk_id(), self.sp.encode(text))
                result = self.decode("bn", text)
                self.assertEqual(result["value"], n)
                self.assertEqual(result["text"], profiles()["bn"]["words"][n])

    def test_reject_conflicting_numbers_and_multiple_words(self):
        for first, second in (("सोलो", "সাত"), ("এক দুই", "এক দুই"),
                              ("সাত", "আট"), ("सोलो", "एकचल्लीस")):
            with self.subTest(first=first, second=second):
                result = self.decode("bn", first, second)
                self.assertEqual(result["status"], "uncertain")
                self.assertIsNone(result["value"])

    def test_ambiguous_pronunciation_needs_acoustic_evidence(self):
        from playback.bengali_number_paths import BengaliPaths
        search = BengaliPaths(self.sp, profiles()["bn"])
        # Seven and sixty share a simplified sound path.
        self.assertIsNone(search.evidence(self.evidence("সাত")))
        self.assertEqual(self.decode("bn", "সাত")["value"], 7)
        self.assertEqual(self.decode("bn", "ষাট")["value"], 60)

    def test_recheck_short_suffix_with_padding(self):
        from playback.bengali_number_paths import BengaliPaths
        search = BengaliPaths(self.sp, profiles()["bn"])
        first = self.evidence("উনসত্তর")
        second = self.evidence("")
        extra = Mock(return_value=self.evidence("ঊনসত্তর"))
        # The original search agreed on the shorter suffix. An uncertain
        # second alignment needs another independent whole-word match.
        reading = lambda text: None
        self.assertEqual(search.verify(first, second, extra, reading, agreed=70), 69)
        extra.assert_called_once_with()
        self.assertIsNone(search.verify(first, second, None, reading, agreed=70))
        self.assertIsNone(search.verify(first, second, lambda: self.evidence("সত্তর"),
                                        reading, agreed=70))
