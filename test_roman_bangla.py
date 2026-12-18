import unittest

from playback.roman_bangla import roman_bangla


class RomanBanglaTests(unittest.TestCase):
    def test_final_clip_reading(self):
        self.assertEqual(roman_bangla("আচ্ছা আচ্ছা ঠিক আছে ধন্যবাদ"), "achchha achchha thik achhe dhonnobad")

    def test_mixed_scripts_numbers_and_punctuation(self):
        self.assertEqual(roman_bangla("আমি, doctor ১২।  हिन्दी 13!"), "ami, doctor ১২।  हिन्दी 13!")
        self.assertIsNone(roman_bangla("English हिन्दी ১২"))

    def test_independent_conjunct_and_word_boundary(self):
        self.assertEqual(roman_bangla("অন্য কথা"), "onno kotha")

    def test_final_iye_in_both_unicode_spellings(self):
        self.assertEqual(roman_bangla("নি\u09dfে, নিয়ে! দিয়ে আমি"), "niye, niye! diye ami")
