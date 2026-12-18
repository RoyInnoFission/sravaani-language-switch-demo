import unittest
from unittest.mock import Mock, patch

import numpy as np

from playback import bengali_consensus as consensus, bengali_final


class ConsensusTests(unittest.TestCase):
    def setUp(self):
        self.pcm = np.zeros(16000, dtype=np.int16)
        self.first = "আমি কাল যাব"
        self.addCleanup(consensus.configure)

    def test_both_must_agree_on_a_substitution(self):
        self.assertEqual(consensus.vote(self.first, "আমি আজ যাব", "আমি আজ যাব"), "আমি আজ যাব")
        self.assertEqual(consensus.vote(self.first, "আমি আজ যাব", "আমি এখন যাব"), self.first)

    def test_no_insertion_or_deletion(self):
        for candidate in ("আমি যাব", "আমি কাল রাতে যাব", "আমি কাল কাল যাব"):
            self.assertEqual(consensus.vote(self.first, candidate, candidate), self.first)

    def test_disabled_missing_or_wrong_script(self):
        self.assertEqual(consensus.refine(self.pcm, self.first), self.first)
        for bad in ("", "আমি ৫ যাব", "আমি 5 যাব", "मैं आज", "আমি next যাব"):
            consensus.configure(Mock(return_value=(bad, bad)))
            self.assertEqual(consensus.refine(self.pcm, self.first), self.first)
        consensus.configure(Mock(side_effect=RuntimeError()))
        with self.assertLogs(consensus.__name__):
            self.assertEqual(consensus.refine(self.pcm, self.first), self.first)

    def test_preserve_disputed_opening(self):
        pair = Mock(return_value=("আজ আমি যাব", "আজ আমি যাব"))
        consensus.configure(pair)
        with patch.object(bengali_final, "prepare", return_value=(Mock(), None, Mock())), \
             patch.object(bengali_final, "compact_frames", return_value=(np.array([]), None)), \
             patch.object(bengali_final, "prefix_decode", return_value="আচ্ছা আমি যাব"):
            self.assertEqual(bengali_final.recognize(self.pcm, "अच्छा আমি যাব"), "আচ্ছা আমি যাব")
        pair.assert_called_once()
