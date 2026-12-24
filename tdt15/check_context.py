import unittest
from unittest.mock import Mock
import numpy as np
from .speech_router import ROOT, OpenDecoder, PROFILES
from .context_bias import context, roster_spacing
from .number_search import pieces


class ContextTest(unittest.TestCase):
    def test_files(self):
        numbers = set((ROOT / "numbers-0-100.txt").read_text("utf8").splitlines())
        lines = (ROOT / "names-and-numbers.txt").read_text("utf8").splitlines()
        self.assertTrue(numbers.issubset(lines))
        for p in PROFILES.values():
            self.assertTrue(set(p["words"]).issubset(numbers))
        self.assertTrue(
            all(line.isdecimal() or line in context().coverage for line in lines)
        )

    def test_prefix(self):
        ids = pieces("অভিক রায়")
        scores = np.zeros(16385)
        context().apply(scores, ids[:-1])
        self.assertGreater(scores[ids[-1]], 0)
        self.assertEqual(
            roster_spacing("ডাক্তার শঙ্করপ্রসাদ সাহা আসবেন"), "ডাক্তার শঙ্কর প্রসাদ সাহা আসবেন"
        )
        self.assertEqual(roster_spacing("শঙ্কর আসবেন"), "শঙ্কর আসবেন")

    def test_stream_pace_preserves_partial_blocks_and_ignores_gaps(self):
        from .adapter import Stream15
        from test_speaking_pace import model, audio, phrases

        for gap in (80, 320):
            stream = Stream15(model(0.98))
            phrases(stream, "please change", "please change the date")
            stream.feed(audio(-200, 691, -gap, 809, -200))
            (turn,) = stream.feed(audio(-1500), final=True)["turns"]
            self.assertEqual(turn["voice_activity_ms"], 1500)
            self.assertEqual(turn["speech_wpm"], 160)
            self.assertEqual(turn["silence_ms"], turn["total_duration_ms"] - 1500)

    def test_57(self):
        d = OpenDecoder()
        z = np.zeros((15, 1))
        search = Mock()
        search.words = PROFILES["bn"]["words"]
        for lang in ("hi", "en"):
            other = Mock()
            other.rank.return_value = (0, -12, 0, -10)
            d.number_search[lang] = other
        d.number_search["bn"] = search
        search.rank.return_value = (57, -1, 3, -7)
        self.assertEqual(d._short_number(z, "সাটা নটা", "bn"), "সাতান্ন")
        self.assertEqual(d._short_number(z, "सतानू", None), "সাতান্ন")
        search.rank.return_value = (57, -10, 0.1, -9)
        self.assertEqual(d._short_number(z, "সাটা নটা", "bn"), "সাটা নটা")
        self.assertEqual(d._short_number(z, "আজ সাটা নটা হবে", "bn"), "আজ সাটা নটা হবে")


if __name__ == "__main__":
    unittest.main()
