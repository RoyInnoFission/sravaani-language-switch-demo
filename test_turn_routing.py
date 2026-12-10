import unittest
from unittest.mock import Mock, patch

import numpy as np

from acoustic_classifier import decode_path
from playback.turn_routing import LANGUAGES, MAX_CELLS, HOP, RATE, TurnStream, decide
from voicebot_worker import WorkerStreams


class RoutingTests(unittest.TestCase):
    def test_counts_and_dynamic_threshold(self):
        text = "আমি বাংলা বলি,hello friend 2026। नमस्ते"
        d = decide([{"text": text}])
        self.assertEqual(d["counts"], {"bn": 3, "hi": 1, "en": 2, "unknown": 1})
        self.assertAlmostEqual(sum(d["percent"].values()), 100, places=1)
        def score(words):
            return decide([{"text": words}], "bn")
        short = score("হ্যাঁ yes yes")
        long = score("হ্যাঁ yes yes " * 12)
        self.assertEqual(short["language"], "bn")
        self.assertEqual(long["language"], "en")
        self.assertGreater(short["threshold_pct"], long["threshold_pct"])
        self.assertIsNone(score("42 !")["language"])
        self.assertEqual(score("hi বাংলা")["language"], "bn")
        near = decide([{"text":"I can speak আমি বলি"}], "bn")
        self.assertEqual((near["leader"], near["language"], near["decisive"]), ("en","bn",False))
        self.assertEqual(decide([{"text":"I can speak clearly আমি বলি"}], "bn")["language"], "en")

    def test_no_initial_language_bias(self):
        for index in range(3):
            scores = np.eye(3)[[index]] * 5
            self.assertEqual(decode_path(scores, [True], None, 20, LANGUAGES).tolist(), [index])

    def setUp(self):
        self.model = Mock(languages=LANGUAGES)
        def regions(pcm):
            edges = np.diff(np.r_[False, pcm != 0, False].astype(int))
            return [{"start":int(a), "end":int(b)} for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))]
        self.model.speech_regions.side_effect = regions
        self.stream = TurnStream(self.model)
        def candidates(pcm, regions, final):
            if not regions:
                return []
            return [{"text":"আমি hello world", "alternate":"ami hello world", "language":"en",
                     "start":self.stream.base/RATE, "end":(self.stream.base+len(pcm))/RATE}]
        self.stream.candidates = candidates

    def test_one_second_boundary_and_two_turns_in_one_packet(self):
        self.stream.feed(np.ones(RATE,"<i2").tobytes())
        self.assertFalse(self.stream.feed(bytes(2*(RATE-1)))["turns"])
        y = self.stream.feed(np.r_[0,np.ones(RATE),np.zeros(RATE)].astype("<i2").tobytes())
        self.assertEqual([t["id"] for t in y["turns"]], [1, 2])
        self.assertEqual([t["endpoint_s"] for t in y["turns"]], [2., 4.])
        self.assertEqual(y["turns"][0]["transcript"], "আমি hello world")
        self.assertFalse(self.stream.feed(b"", final=True)["turns"])

    def test_short_pause_and_buffer_limit_preserve_turn(self):
        chunk = np.ones(MAX_CELLS*HOP,"<i2")
        self.assertFalse(self.stream.feed(chunk.tobytes())["turns"])
        data = np.r_[np.zeros(RATE-1), np.ones(RATE//3)]
        y = self.stream.feed(data.astype("<i2").tobytes(), final=True)
        self.assertEqual(len(y["turns"]), 1)
        self.assertEqual(y["turns"][0]["words"], 6)
        self.assertEqual(y["turns"][0]["reason"], "stop")

    def test_stream_retry_and_final_are_idempotent(self):
        sessions = WorkerStreams()
        with patch("voicebot_worker.TurnStream", return_value=self.stream):
            piece = np.ones(RATE,"<i2").tobytes()
            first = sessions.feed(self.model, "one", 0, piece, False)
            self.assertEqual(sessions.feed(self.model, "one", 0, piece, False), first)
            end = sessions.feed(self.model, "one", 1, b"", True)
            self.assertEqual(sessions.feed(self.model, "one", 1, b"", True), end)
            self.assertEqual(end["turn_route"]["counts"]["en"], 2)
