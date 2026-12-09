import unittest
from unittest.mock import Mock
import numpy as np

from detector import RATE
from sravaani import SraVaani


class ContextDecodeTests(unittest.TestCase):
    def test_trailing_context_can_revise_only_the_first_word(self):
        model = object.__new__(SraVaani)
        model.blank = 3
        model.allowed = {"hi": np.arange(4)}
        model.sp = Mock()
        model.sp.id_to_piece.side_effect = ["▁one","▁two","▁three"].__getitem__
        original = np.array([[5,4,0,0], [0,0,0,6], [0,6,0,0]])
        extended = np.array([[0,0,12,0], [0,0,0,6], [9,0,0,0], [0,0,0,6]])
        model.emissions = Mock(side_effect=[original,extended])
        pieces = model.timed_pieces(bytes(4800),"hi",tail_context=bytes(1600))
        self.assertEqual([token for _,token in pieces], [2,1])

    def test_only_whole_words_in_the_missing_prefix_are_restored(self):
        model = object.__new__(SraVaani)
        model.sp = Mock()
        model.sp.id_to_piece.side_effect = {1:"▁old", 2:"tail", 3:"▁new", 4:"end", 5:"▁next"}.__getitem__
        model.sp.decode.side_effect = lambda ids: ids
        contextual = [(RATE-800, 1), (RATE+100, 2), (RATE+1200, 3), (RATE+2000, 4), (2*RATE, 5)]
        model.timed_pieces = Mock(side_effect=[[(RATE, 5)], contextual])
        self.assertEqual(model.transcribe(bytes(4*RATE), "bn", lead_in=bytes(2*RATE)), [3, 4, 5])

    def test_prompt_first_emission_keeps_the_original_decode(self):
        model = object.__new__(SraVaani)
        model.sp = Mock()
        model.sp.decode.side_effect = lambda ids: ids
        model.timed_pieces = Mock(return_value=[(RATE//5, 12)])
        self.assertEqual(model.transcribe(bytes(2*RATE), "bn", lead_in=bytes(2*RATE)), [12])
        model.timed_pieces.assert_called_once()


if __name__ == "__main__":
    unittest.main()
