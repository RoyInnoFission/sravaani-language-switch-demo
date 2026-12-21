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
        self.assertEqual(self.select("we need another appointment today", "ক খ")["text"], "ক খ")
