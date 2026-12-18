import tempfile
import unittest
from pathlib import Path

import numpy as np

from nemo_ctc_ws import WordSpotter


class Tokenizer:
    pieces = ("<unk>", "▁cat", "▁cap", "▁the", "▁today")

    def encode(self, text):
        vocab = {piece[1:]: i for i, piece in enumerate(self.pieces)}
        return [vocab.get(word, 0) for word in text.split()]

    def decode(self, ids):
        return " ".join(self.pieces[i][1:] for i in ids)

    def get_piece_size(self):
        return len(self.pieces)

    def unk_id(self):
        return 0

    def id_to_piece(self, idx):
        return self.pieces[idx]


class SpotterTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "terms.txt"
        self.path.write_text("cap\n", encoding="utf-8-sig")
        self.spotter = WordSpotter.load(self.path, Tokenizer())

    def test_close_competitor_and_clear_competitor(self):
        frames = np.full((3, 6), -20.)
        frames[0, 3] = frames[2, 4] = frames[1, 1] = 0.
        frames[1, 2] = -.2
        self.assertEqual(self.spotter.decode_match(frames, np.arange(6)), "the cap today")
        frames[1, 2] = -4
        self.assertIsNone(self.spotter.decode_match(frames, np.arange(6)))
        frames[:, 5] = 20
        self.assertIsNone(self.spotter.decode_match(frames, np.arange(6)))

    def test_phrase_prefix_and_empty_file(self):
        self.path.write_text("cap today\ncap\n", encoding="utf8")
        spotter = WordSpotter.load(self.path, Tokenizer())
        scores = np.full((2, 6), -20.)
        scores[0, 2] = scores[1, 4] = 0
        self.assertEqual(spotter.decode_match(scores, np.arange(6)), "cap today")
        self.path.write_text("# pending\n", encoding="utf8")
        self.assertIsNone(WordSpotter.load(self.path, Tokenizer()))
