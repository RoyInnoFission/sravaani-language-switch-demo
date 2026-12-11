import unittest
import numpy as np

from playback.ctc_search import compact_frames, prefix_decode
from playback.english_spellings import mixed_orthography


class PrefixSearchTests(unittest.TestCase):
    def test_two_weaker_paths_support_one_word(self):
        scores = np.log([[.01, .40, .31, .28]])
        frames = compact_frames(scores, np.arange(4), 0)
        words = ["", "other", "document", "डॉक्यूमेंट"]
        self.assertEqual(prefix_decode(*frames, render=lambda ids: mixed_orthography(
            " ".join(words[i] for i in ids))), "document")

    def test_repeated_tokens_require_blank(self):
        scores = np.log([[.001,.999],[.001,.999],[.999,.001],[.001,.999]])
        self.assertEqual(prefix_decode(*compact_frames(scores, np.arange(2), 0)), [1,1])

    def test_ambiguous_spelling_and_dose_preserved(self):
        self.assertEqual(mixed_orthography("ব্রিজ 650 mg डॉक्यूमेंट"), "ব্রিজ 650 mg document")
