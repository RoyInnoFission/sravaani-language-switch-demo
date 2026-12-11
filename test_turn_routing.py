import unittest
from unittest.mock import Mock, patch
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from acoustic_classifier import decode_path
from playback.turn_routing import BLOCK_SAMPLES, CONTEXT, CORE, LANGUAGES, RATE, TurnStream, decide
from voicebot_worker import WorkerStreams, final_result
from sravaani import encoder_identity, streaming_encoder


class RoutingTests(unittest.TestCase):
    def test_batched_turns_keep_acoustic_evidence_for_llm_routing(self):
        spans = [{"text": "we are home", "language": "en", "start": 0., "end": 1.},
                 {"text": "আমি আছি", "language": "bn", "start": 1., "end": 3.},
                 {"text": "जी", "language": "hi", "start": 4., "end": 4.2}]
        result = final_result(spans, [{}, {}], 160000, 0.)
        route = result["turn_route"]
        self.assertFalse(route["decisive"])
        self.assertEqual(route["counts"], {"en": 3, "bn": 2, "hi": 1, "unknown": 0})
        self.assertEqual(route["acoustic_language"], "bn")

    def test_english_spellings_vote_in_both_scripts_without_editing_transcript(self):
        rows = [{"text": "एक डॉक्यूमेंट এবং কোল্ড ব্রিজ ৫"}]
        self.assertEqual(decide(rows)["counts"], {"bn":1, "hi":1, "en":3, "unknown":1})

    def test_single_word_cannot_replace_the_previous_turn_language(self):
        self.stream.previous_turn_language = "bn"
        _, vote = self.stream.select([{"text":"सेबा", "alternate":"सेबा", "language":"hi"}])
        self.assertEqual((vote["leader"], vote["language"], vote["decisive"]), ("hi","bn",False))

    def test_prepared_encoder_requires_matching_source_and_complete_weights(self):
        with TemporaryDirectory() as directory:
            base = Path(directory) / "encoder-sravaani.onnx"
            base.write_bytes(b"base")
            prepared = base.parent / "stream-int8"
            prepared.mkdir()
            graph = prepared / "encoder.onnx"
            graph.touch()
            (prepared / "source.json").write_text(json.dumps(encoder_identity(base)))
            self.assertEqual(streaming_encoder(base), base)
            (prepared / "encoder.onnx.data").touch()
            self.assertEqual(streaming_encoder(base), graph)
            base.write_bytes(b"replacement")
            self.assertEqual(streaming_encoder(base), base)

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
        self.model.same_pause.return_value = False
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
        chunk = np.ones(BLOCK_SAMPLES,"<i2")
        self.assertFalse(self.stream.feed(chunk.tobytes())["turns"])
        data = np.r_[np.zeros(RATE-1), np.ones(RATE//3)]
        y = self.stream.feed(data.astype("<i2").tobytes(), final=True)
        self.assertEqual(len(y["turns"]), 1)
        self.assertEqual(y["turns"][0]["words"], 6)
        self.assertEqual(y["turns"][0]["reason"], "stop")

    def test_pause_prepares_words_and_score_before_commit_without_redecoding(self):
        self.stream.candidates = Mock(wraps=self.stream.candidates)
        self.stream.feed(np.ones(RATE,"<i2").tobytes())
        preview = self.stream.feed(bytes(RATE))  # 500 ms, still reversible
        self.assertFalse(preview["turns"])
        self.assertEqual(preview["samples_to_endpoint"], RATE//2)
        before = self.stream.candidates.call_count
        end = self.stream.feed(bytes(RATE))
        self.assertEqual(before, self.stream.candidates.call_count)
        self.assertEqual(end["committed"], preview["partial"])
        for key in ("counts", "score_pct", "threshold_pct", "language"):
            self.assertEqual(end["turns"][0][key], preview["live_route"][key])

    def test_resumed_speech_invalidates_prepared_ending(self):
        def rows(pcm, regions, final):
            return [{"text":"hello" if len(regions) == 1 else "hello আমি বলি",
                     "alternate":"hello", "language":"en", "start":0, "end":len(pcm)/RATE}]
        self.stream.candidates = rows
        self.stream.feed(np.ones(RATE,"<i2").tobytes())
        self.assertFalse(self.stream.feed(bytes(int(.9*RATE)*2))["turns"])
        self.assertFalse(self.stream.feed(np.ones(RATE//2,"<i2").tobytes())["turns"])
        result = self.stream.feed(bytes(2*RATE))
        self.assertEqual([t["transcript"] for t in result["turns"]], ["hello আমি বলি"])
        self.assertEqual(result["turns"][0]["endpoint_s"], 3.4)

    def test_refinement_reuses_streamed_windows_and_collapses_seam_once(self):
        # Keep one piece across both context seams; a new piece in the tail
        # must survive the final window even if the acoustic route stays fixed.
        signal = np.ones(3*CORE + 320, dtype="<i2")
        signal[CORE+640:2*CORE-640] = 2
        signal[-640:] = 3
        self.model.asr.allowed = {"mixed": np.arange(4), "en": np.arange(4)}
        self.model.asr.blank = 0
        self.model.asr.sp.decode.side_effect = lambda ids: " ".join(map(str, ids))
        lengths = []
        def emissions(raw):
            pcm = np.frombuffer(raw, dtype="<i2")
            lengths.append(len(pcm))
            return np.eye(4)[pcm[160::320]]
        self.model.asr.emissions.side_effect = emissions
        self.stream.refine_span(signal, 0, len(signal)-320, "en", False)
        warmed = len(lengths)
        result = self.stream.refine_span(signal, 0, len(signal), "en", True)
        self.assertEqual(result, ["1 2 1 3", "1 2 1 3"])
        self.assertEqual(len(lengths)-warmed, 1)
        self.assertLessEqual(max(lengths), CORE+2*CONTEXT)

    def test_stream_retry_and_final_are_idempotent(self):
        sessions = WorkerStreams()
        with patch("voicebot_worker.TurnStream", return_value=self.stream):
            piece = np.ones(RATE,"<i2").tobytes()
            first = sessions.feed(self.model, "one", 0, piece, False)
            self.assertEqual(sessions.feed(self.model, "one", 0, piece, False), first)
            end = sessions.feed(self.model, "one", 1, b"", True)
            self.assertEqual(sessions.feed(self.model, "one", 1, b"", True), end)
            self.assertEqual(end["turn_route"]["counts"]["en"], 2)
            self.assertTrue(end["speech_detected"])

    def test_worker_reports_no_speech_for_entire_quiet_stream(self):
        sessions = WorkerStreams()
        sessions.feed(self.model, "quiet", 0, bytes(2*RATE), False)
        end = sessions.feed(self.model, "quiet", 1, b"", True)
        self.assertFalse(end["speech_detected"])
        self.assertEqual(end["text"], "")
