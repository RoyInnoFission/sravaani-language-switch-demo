"""Offline contract checks for number profiles. No recorded or synthesized speech."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import unittest
import numpy as np
from .speech_router import (
    PROFILES,
    READINGS,
    Recognizer,
    decide,
    excluded,
    reading_index,
)
from .number_search import pieces


class Languages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Recognizer()

    def test_all_candidates_and_canonical_output(self):
        # Exercise the actual TDT alignment and ranking with deliberately
        # constructed token scores. This checks reachability, not ASR accuracy.
        for lang, p in PROFILES.items():
            search = self.engine.prepare(lang)
            self.assertEqual(set(search.values), set(range(101)))
            masked = set(excluded(lang))
            self.assertEqual(len(search.pred), len(search.paths))
            cols = {token: j for j, token in enumerate(search.tokens)}
            rows = {seq: j for j, seq in enumerate(search.paths)}
            for n, word in zip(search.values, search.variants):
                with self.subTest(lang=lang, word=word):
                    seq = pieces(word)
                    self.assertTrue(masked.isdisjoint(seq))
                    scores = np.full(
                        (len(seq), len(rows), len(cols) + 5), -40.0, np.float32
                    )
                    scores[:, :, cols[16384]] = 0.0
                    scores[:, :, -4] = 0.0  # time advance of one
                    for t, token in enumerate(seq):
                        scores[t, rows[seq[:t]], cols[token]] = 40.0
                    from unittest.mock import patch

                    with patch.object(search, "logits", return_value=scores):
                        rank = search.rank(None)
                    self.assertEqual(rank[0], n)
                    self.assertEqual(search.words[rank[0]], p["words"][n])
                    if lang in READINGS:
                        self.assertEqual(
                            decide(lang, rank, word), "ok" if n else "outside_range"
                        )
            self.assertEqual(
                self.engine.decode(np.zeros(16000, "float32"), lang)["status"],
                "no_speech",
            )

    def test_confirmations_and_conflicts(self):
        for lang in ["en", "hi"]:
            for word, n in READINGS[lang].items():
                if n:
                    self.assertEqual(
                        decide(lang, (n, -5, 1, -9), word), "ok", (lang, word)
                    )
                self.assertEqual(
                    decide(lang, (1 + n % 100, 2, 5, -8), word), "conflicting_number"
                )
        for lang, n, text in [
            ("en", 21, "Twenty-One!"),
            ("en", 21, "TWENTY    ONE"),
            ("en", 21, "twentyone"),
            ("en", 21, "ट्वेंटी वन"),
            ("en", 100, "a hundred"),
            ("hi", 100, "एक सौ।"),
            ("hi", 5, "पांच"),
            ("hi", 5, "पाँच"),
            ("hi", 6, "छः"),
            ("hi", 23, "२३"),
        ]:
            self.assertEqual(decide(lang, (n, -5, 1, -8), text), "ok", text)
            self.assertEqual(decide(lang, (n, 0, 0.1, -8), text), "uncertain", text)
        for lang, n, text in [
            ("en", 1, "one two"),
            ("hi", 2, "दो तीन"),
            ("en", 20, "twenty-two"),
            ("hi", 5, "६"),
            ("en", 1, "1.2"),
            ("en", 1, "-1"),
            ("en", 13, "thirty"),
        ]:
            self.assertNotEqual(decide(lang, (n, 2, 8, -9), text), "ok", text)
        self.assertEqual(decide("bn", (21, 1, 3, -9), "এ"), "ok")
        self.assertEqual(decide("bn", (21, 1, 3, -9), "একুশ বাইশ"), "multiple_words")

    def test_reject_bad_configuration(self):
        with self.assertRaises(ValueError):
            reading_index(dict(PROFILES["en"], aliases={"2": ["one"]}))
        with self.assertRaises(ValueError):
            self.engine.prepare("unknown")


if __name__ == "__main__":
    unittest.main()
