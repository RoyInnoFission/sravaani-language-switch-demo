import unittest
from unittest.mock import Mock

from playback.doctor_names import directory, doctor_text
from playback.roman_bangla import roman_bangla


class DoctorTests(unittest.TestCase):
    def test_live_span_boundary_keeps_names_and_gateway_text_consistent(self):
        from playback.turn_routing import TurnStream
        from voicebot_worker import final_result
        import time
        stream = TurnStream(Mock(languages=('bn', 'hi', 'en')))
        rows = [{'text':text, 'alternate':text, 'language':'bn'}
                for text in ('ডাক্তার তিনাকী', 'মুখার্জিকে দেখাবো')]
        spans, decision = stream.select(rows)
        self.assertEqual([row['text'] for row in spans], ['ডাক্তার পিনাকী', 'মুখার্জিকে দেখাবো'])
        payload = final_result(spans, [], 32000, time.monotonic())
        self.assertEqual(payload['text'], 'ডাক্তার পিনাকী মুখার্জিকে দেখাবো')
        self.assertEqual(spans[0]['name_corrections'][0]['doctor'], 'Pinaki Mukherjee')
        self.assertEqual(decision['words'], 4)

    def test_contextual_correction_and_provenance(self):
        result = doctor_text("ডাক্তার তিনাকী মুখার্জিকে দেখাবো")
        self.assertEqual(result['text'], "ডাক্তার পিনাকী মুখার্জিকে দেখাবো")
        self.assertEqual(result['raw_text'], "ডাক্তার তিনাকী মুখার্জিকে দেখাবো")
        self.assertEqual(result['doctor_matches'][0]['doctor'], 'Pinaki Mukherjee')
        self.assertEqual(len(result['name_corrections']), 1)
        self.assertEqual(doctor_text(result['text'])['name_corrections'], [])

    def test_suffix_and_joined_name(self):
        result = doctor_text("ওই ডটর শঙ্করপসাদ সাহার অ্যাপয়েন্টমেন্ট আছে")
        self.assertIn("শঙ্করপ্রসাদ সাহার", result['text'])
        self.assertEqual(len(result['text'].split()), len(result['raw_text'].split()))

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
