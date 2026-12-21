import unittest
from unittest.mock import patch
from playback.turn_routing import TurnStream


class WordingTests(unittest.TestCase):
    def select(self, mixed, alternate, classic="on"):
        stream = object.__new__(TurnStream)
        stream.detect_language = True
        stream.field = stream.route = stream.previous_turn_language = None
        stream.roman_readings = {}
        stream.caption = True
        row = dict(start=1., end=3., language="bn", text=mixed, alternate=alternate)
        with patch.dict("os.environ", SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on",
                        SRAVAANI_CLASSIC_MIC=classic):
            return stream.select([row])[0][0]

    def test_short_script_mask(self):
        phrase = "we need another appointment today"
        self.assertEqual(self.select(phrase, "ক খ")["text"], phrase)
        self.assertEqual(self.select(phrase, "ক খ", "off")["text"], "ক খ")

    def test_normal_correction_still_applies(self):
        self.assertEqual(self.select("এক দুই তিন", "এক দুই চার")["text"], "এক দুই চার")
