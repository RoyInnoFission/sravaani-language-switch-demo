import unittest
from unittest.mock import Mock, patch

from playback.doctor_names import directory, doctor_text
from playback.roman_bangla import roman_bangla


class DoctorTests(unittest.TestCase):
    def test_live_span_boundary_keeps_raw_name_in_gateway_text(self):
        from playback.turn_routing import TurnStream
        from voicebot_worker import final_result
        import time
        stream = TurnStream(Mock(languages=('bn', 'hi', 'en')))
        rows = [{'text':text, 'alternate':text, 'language':'bn'}
                for text in ('ডাক্তার তিনাকী', 'মুখার্জিকে দেখাবো')]
        spans, decision = stream.select(rows)
        self.assertEqual([row['text'] for row in spans], ['ডাক্তার তিনাকী', 'মুখার্জিকে দেখাবো'])
        payload = final_result(spans, [], 32000, time.monotonic())
        self.assertEqual(payload['text'], 'ডাক্তার তিনাকী মুখার্জিকে দেখাবো')
        self.assertFalse(any(row.get('name_corrections') for row in spans))
        self.assertEqual(decision['words'], 4)

    def test_reference_review_preserves_exact_input_and_never_corrects(self):
        result = doctor_text("ডাক্তার তিনাকী মুখার্জিকে দেখাবো")
        self.assertEqual(result['text'], "ডাক্তার তিনাকী মুখার্জিকে দেখাবো")
        self.assertEqual(result['raw_text'], "ডাক্তার তিনাকী মুখার্জিকে দেখাবো")
        self.assertEqual(result['doctor_matches'], [])
        self.assertEqual(result['name_corrections'], [])
        self.assertEqual(doctor_text(result['text'])['name_corrections'], [])

    def test_reference_matching_reports_recognized_alias_only(self):
        result = doctor_text("ওই ডটর শঙ্করপসাদ সাহার অ্যাপয়েন্টমেন্ট আছে")
        self.assertIn("শঙ্করপসাদ সাহার", result['text'])
        self.assertEqual(result['doctor_matches'], [])
        exact = doctor_text("ডাক্তার পিনাকী মুখার্জিকে দেখাবো")
        self.assertEqual(exact['doctor_matches'][0]['doctor'], 'Pinaki Mukherjee')
        self.assertEqual(exact['doctor_matches'][0]['method'], 'reference_alias')
        self.assertEqual(exact['name_corrections'], [])

    def test_recognition_is_independent_of_reference_directory(self):
        from playback.turn_routing import TurnStream
        stream = TurnStream(Mock(languages=('bn', 'hi', 'en')))
        text = 'ডাক্তার শঙ্করপসাদ সাহার কাছে যাব'
        with patch('playback.doctor_names.directory', side_effect=RuntimeError('Reference unavailable')):
            spans, _ = stream.select([{'text':text, 'alternate':text, 'language':'bn'}])
        self.assertEqual(spans[0]['text'], text)

    def test_offline_review_uses_raw_text_and_preserves_saved_pronunciation(self):
        from review_doctor_reference import review_row
        row = dict(id='sample',raw_bangla='ডাক্তার তিনাকী মুখার্জি',
                   bangla='ডাক্তার পিনাকী মুখার্জি',roman_bangla='daktar pinaki mukharji')
        original = dict(row)
        reviewed = review_row(row)
        self.assertEqual(row, original)
        self.assertEqual(reviewed['raw_bangla'], row['raw_bangla'])
        self.assertIn('tinaki', reviewed['roman_from_raw'])
        self.assertEqual(reviewed['saved_roman_bangla'], row['roman_bangla'])
        self.assertFalse(reviewed['saved_roman_matches_raw_rendering'])

    def test_ambiguous_unlisted_and_patient_names_are_preserved(self):
        for text in ("রায় চৌধুরীর কাছে যাব", "সঞ্জয় দাস", "ডাক্তার সৌরভ মজুমদার",
                     "আমার নাম তিনাকী মুখার্জি", "ডাক্তার পিনাকী নন তিনাকী মুখার্জি",
                     "ডাক্তার তিনাকী মুখার্জিদের", "ডাক্তার বরুণ স্যার", "English हिन्दी 123"):
            self.assertEqual(doctor_text(text)['text'], text)
            self.assertEqual(doctor_text(text)['name_corrections'], [])

    def test_directory_and_readable_pronunciations(self):
        self.assertGreaterEqual(len(directory()), 93)
        self.assertEqual(roman_bangla("প্রিয়াঙ্কা ঘোষ"), 'priyangka ghosh')
        self.assertEqual(roman_bangla("সাড়ে বাড়ি গাড়ি হয়ে পেয়ে পাওয়া নেওয়া দেওয়া বিষয়ে"),
                         'sare bari gari hoye peye pawa newa dewa bishoye')
        self.assertEqual(roman_bangla("ময়ূর পূর্ণিয়া উ ন শ"), 'moyur purniya u no sho')
        self.assertEqual(roman_bangla("র ল শ ষ স হ"), 'ro lo sho sho so ho')
        reading = roman_bangla("নূৰজাহান ৰিপোৰ্ট ওৱান")
        self.assertNotIn('ৰ', reading)
        self.assertNotIn('ৱ', reading)


if __name__ == '__main__':
    unittest.main()
