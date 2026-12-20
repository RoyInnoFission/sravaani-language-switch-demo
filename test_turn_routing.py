import unittest
from unittest.mock import Mock, patch
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from acoustic_classifier import decode_path
from playback.turn_routing import (BLOCK_SAMPLES, CONTEXT, CORE, HOP, LANGUAGES, RATE, TurnStream, decide,
                                   turn_speech_regions)
from playback.turn_endpoint import endpoint_pause_ms, shared_pause_ms
from voicebot_worker import WorkerStreams, final_result
from sravaani import encoder_identity, streaming_encoder


class RoutingTests(unittest.TestCase):
    def test_weak_vad_requires_sustained_support_and_marks_tentative_regions(self):
        trace = np.array([.01, .03, .20, .19, .15, .10, .08, .08, .07, .07, .01])
        self.assertEqual(turn_speech_regions(trace, len(trace) * 512),
                         [{"start": 1024, "end": 5120, "tentative": True}])
        trace[3:5] = .06
        self.assertEqual(turn_speech_regions(trace, len(trace) * 512), [])

    def test_short_resumption_at_packet_edge_keeps_an_active_turn(self):
        trace = np.array([.01, .7, .8, .8, .8, .1, .1, .1, .1, .1, .1, .7])
        self.assertEqual(turn_speech_regions(trace, len(trace) * 512),
                         [{"start": 512, "end": 2560}, {"start": 5632, "end": 6144}])
    def test_confident_ctc_tail_keeps_the_normal_endpoint_deadline(self):
        self.assertEqual(shared_pause_ms(1000, words=12, speech_ms=6400, trailing_blanks=3, token_margin=5.0), 1000)

    def test_weak_short_resumption_keeps_the_turn_open(self):
        scores = dict(words=3, speech_ms=1184, trailing_blanks=10, token_margin=2.1)
        self.assertEqual(shared_pause_ms(1000, **scores, last_burst_ms=128), 1540)
        self.assertEqual(shared_pause_ms(1000, **scores, last_burst_ms=480), 1000)

    def test_later_vad_revision_does_not_split_a_resumed_turn(self):
        self.stream.pause_samples = RATE * 3 // 2
        self.stream.pause_key = ((0, RATE, False), (RATE + RATE//4, RATE + RATE//3, False))
        self.stream.paused_candidates = Mock()
        pcm = np.zeros(4 * RATE, dtype="<i2")
        resumed_at = RATE * 11 // 4
        regions = [{"start": 0, "end": RATE}, {"start": resumed_at, "end": 4 * RATE}]
        self.assertEqual(self.stream.pause_boundary(pcm, regions), (4 * RATE, None))
        self.stream.pause_key = None
        self.assertEqual(self.stream.pause_boundary(pcm, regions), (4 * RATE, None))

    def test_wait_request_and_slow_delivery_do_not_extend_every_reply(self):
        for words in ("my order number is hold on", "একটু দাঁড়ান", "ऑर्डर नंबर है ये रुकी है"):
            with self.subTest(words=words):
                self.assertEqual(endpoint_pause_ms([{"text": words}]), 2000)
        self.assertEqual(endpoint_pause_ms([{"text": "Thursday is fine"}], internal_pauses_ms=[800]), 1000)
        self.assertEqual(endpoint_pause_ms([{"text": "Thursday is fine"}], internal_pauses_ms=[680, 800]), 1340)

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
        self.assertEqual(long["language"], "bn")
        self.assertFalse(long["decisive"])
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
        initial = self.stream.feed(np.ones(RATE,"<i2").tobytes())
        self.assertEqual(initial["partial"][0]["roman_bangla"], "ami hello world")
        self.assertFalse(self.stream.feed(bytes(2*(RATE-1)))["turns"])
        y = self.stream.feed(np.r_[0,np.ones(RATE),np.zeros(RATE)].astype("<i2").tobytes())
        self.assertEqual([t["id"] for t in y["turns"]], [1, 2])
        self.assertEqual([t["endpoint_s"] for t in y["turns"]], [2., 4.])
        self.assertEqual(y["turns"][0]["transcript"], "আমি hello world")
        self.assertEqual(y["turns"][0]["roman_bangla"], "ami hello world")
        self.assertEqual(y["committed"][0]["roman_bangla"], "ami hello world")
        self.assertFalse(self.stream.feed(b"", final=True)["turns"])

    def test_asr_only_keeps_transcript_without_classification_or_switches(self):
        self.stream.detect_language = False
        with patch("playback.turn_routing.span_decision", side_effect=AssertionError("Language vote ran")):
            data = np.r_[np.ones(RATE), np.zeros(RATE)].astype("<i2").tobytes()
            result = self.stream.feed(data)
        turn = result["turns"][0]
        self.assertEqual(turn["transcript"], "আমি hello world")
        self.assertIsNone(turn["language"])
        self.assertFalse(turn["language_detection_enabled"])

    def test_senior_clip_is_staged_with_final_transcript(self):
        sink = Mock()
        self.stream.senior_events = sink
        candidates = self.stream.candidates
        with patch("playback.senior_voice.capture_estimate_clip", return_value="insufficient_speech") as schedule:
            def after_schedule(pcm, regions, final):
                schedule.assert_called_once()
                self.assertEqual(len(schedule.call_args.args[0]), 3 * RATE)
                return candidates(pcm, regions, final)

            self.stream.candidates = after_schedule
            result = self.stream.feed(np.ones(3 * RATE, dtype="<i2").tobytes(), final=True)
        sink.stage_senior.assert_called_once_with(1, "insufficient_speech", 0)
        self.assertEqual(result["turns"][0]["transcript"], "আমি hello world")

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

    def test_cached_ctc_tail_can_keep_a_fragment_open_without_an_encoder_call(self):
        self.model.asr.blank = 0

        def candidates(pcm, regions, final):
            if not regions:
                return []
            self.stream.refined[(0, len(pcm), "emissions")] = np.array([[2., 0.], [0., 1.], [2., 0.]])
            text = "okay" if len(regions) == 1 else "okay next week is fine"
            return [{"text": text, "alternate": text, "language": "en", "start": 0, "end": len(pcm)/RATE}]

        self.stream.candidates = candidates
        self.stream.feed(np.ones(RATE // 2, dtype="<i2").tobytes())
        self.assertFalse(self.stream.feed(bytes(2 * RATE))["turns"])
        audio = np.r_[np.zeros(RATE // 10), np.ones(RATE), np.zeros(RATE)]
        result = self.stream.feed(audio.astype("<i2").tobytes())
        self.assertEqual([turn["transcript"] for turn in result["turns"]], ["okay next week is fine"])
        self.model.asr.emissions.assert_not_called()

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

    def test_incomplete_multilingual_draft_survives_pause_in_a_backlogged_packet(self):
        for unfinished in ("I called because", "ডাক্তার দেখাব কিন্তু", "मैं आऊँगा लेकिन"):
            with self.subTest(unfinished=unfinished):
                stream = TurnStream(self.model)
                stream.candidates = lambda pcm, regions, final: [{
                    "text": unfinished if len(regions) == 1 else unfinished + " next week",
                    "alternate": "", "language": "en", "start": 0, "end": len(pcm)/RATE}]
                data = np.r_[np.ones(RATE), np.zeros(int(1.2*RATE)), np.ones(RATE), np.zeros(RATE)]
                result = stream.feed(data.astype("<i2").tobytes())
                self.assertEqual([turn["transcript"] for turn in result["turns"]], [unfinished + " next week"])
                self.assertEqual(result["turns"][0]["endpoint_s"], 4.2)

    def test_expected_confirmation_uses_550ms_but_structured_detail_does_not(self):
        for text in ("yes", "হ্যাঁ", "हाँ"):
            for field, wait in ((None, 550), ("phone", 1500)):
                with self.subTest(text=text, field=field):
                    stream = TurnStream(self.model, expecting_short=True, field=field)
                    stream.candidates = lambda pcm, regions, final: [{
                        "text": text, "alternate": "", "language": "en", "start": 0, "end": len(pcm)/RATE}]
                    stream.feed(np.ones(RATE, dtype="<i2").tobytes())
                    preview = stream.feed(bytes(RATE//2))
                    self.assertEqual(preview["samples_to_endpoint"], (wait-250)*RATE//1000)
                    final = stream.feed(bytes(2*(wait-250)*RATE//1000))
                    self.assertEqual(final["turns"][0]["endpoint_s"], 1+wait/1000)

    def test_rejected_candidate_releases_no_transcript_and_does_not_train_the_route(self):
        guard = Mock()
        guard.decision.return_value = {"accepted": False, "status": "other_speaker"}
        self.stream.speaker_guard = guard
        self.assertFalse(self.stream.feed(np.ones(RATE, dtype="<i2").tobytes())["partial"])
        guard.decision.assert_not_called()
        result = self.stream.feed(bytes(2*RATE))
        self.assertFalse(result["committed"])
        self.assertFalse(result["turns"])
        self.assertEqual(result["rejected_turns"][0]["endpoint_s"], 2)
        self.assertEqual(result["rejected_turns"][0]["speaker"]["status"], "other_speaker")
        self.assertIsNone(self.stream.previous_turn_language)

    def test_first_guarded_turn_streams_words_only_to_the_browser_before_a_pause(self):
        guard = Mock()
        guard.decision.return_value = {"accepted": False, "status": "other_speaker"}
        self.stream = TurnStream(self.model, speaker_guard=guard, browser_preview=True)
        self.model.asr.allowed = {"mixed": np.array([0, 1])}
        self.model.asr.blank = 0
        self.model.asr.emissions.side_effect = lambda data: np.eye(2)[[1, 0] * (len(data) // (2 * RATE))]
        self.model.asr.sp.decode.side_effect = lambda ids: " ".join("hello" for _ in ids)
        self.stream.candidates = lambda pcm, regions, final: [{
            "text": "hello " * (len(pcm) // RATE), "alternate": "", "language": "en",
            "start": 0, "end": len(pcm)/RATE}]
        audio = np.ones(RATE, dtype="<i2").tobytes()
        for text in ("hello", "hello hello"):
            preview = self.stream.feed(audio)
            self.assertEqual(preview["live_preview"]["text"], text)
            self.assertFalse(preview["partial"])
            self.assertFalse(preview["committed"])
        guard.decision.assert_not_called()
        final = self.stream.feed(bytes(2*RATE))
        self.assertIsNone(final["live_preview"])
        self.assertFalse(final["turns"])
        self.assertEqual(len(final["rejected_turns"]), 1)

    def test_identical_pause_crops_reuse_predictions_and_changed_context_is_decoded(self):
        self.model.analyze.side_effect = lambda crops: [int(crop[-1]) for crop in crops]
        original = np.zeros(32, dtype="<i2")
        changed = original.copy()
        changed[-1] = 1
        self.assertEqual(list(self.stream.crop_predictions([original])), [0])
        self.assertEqual(list(self.stream.crop_predictions([original.copy(), changed])), [0, 1])
        self.assertEqual(self.model.analyze.call_count, 2)
        np.testing.assert_array_equal(self.model.analyze.call_args.args[0], [changed])

    def test_worker_confirms_a_rejected_endpoint_without_any_words_for_the_gateway(self):
        guard = Mock()
        guard.decision.return_value = {"accepted": False, "status": "other_speaker"}
        self.stream.speaker_guard = guard
        sessions = WorkerStreams()
        with patch("voicebot_worker.TurnStream", return_value=self.stream):
            sessions.feed(self.model, "guard", 0, np.ones(RATE, dtype="<i2").tobytes(), False)
            result = sessions.feed(self.model, "guard", 1, bytes(2*RATE), False)
            self.assertEqual(result["endpoint_s"], 2)
            self.assertFalse(result["endpoint_result"]["speaker"]["accepted"])
            self.assertEqual(result["endpoint_result"]["text"], "")
            final = sessions.feed(self.model, "guard", 2, b"", True)
            self.assertFalse(final["speech_detected"])
            self.assertFalse(final["speaker"]["accepted"])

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

    def test_raw_ctc_uses_the_same_scores_before_term_bias_and_language_mask(self):
        self.stream.candidates = TurnStream.candidates.__get__(self.stream)
        self.stream.extend = Mock()
        self.stream.cells = [(1., np.array([0., 0., 1.]), {})]
        self.model.asr.blank = 0
        self.model.asr.allowed = {"mixed": np.array([0, 1])}
        self.model.asr.emissions.return_value = np.eye(3)[[2, 2, 0, 2, 1]]
        self.model.asr.word_spotter.decode_match.return_value = "preferred name"
        self.model.asr.sp.decode.return_value = "raw wording"
        self.model.asr.sp.id_to_piece.side_effect = {1: "ing", 2: "▁raw"}.get
        with patch("playback.turn_routing.decode_path", return_value=[2]):
            rows = self.stream.candidates(np.ones(HOP, dtype="<i2"), [{"start": 0, "end": HOP}], True)
        self.assertEqual(rows[0]["text"], "preferred name")
        self.assertEqual(rows[0]["raw_ctc"], {"text": "raw wording", "token_ids": [2, 2, 1],
                                             "pieces": ["▁raw", "▁raw", "ing"]})
        self.model.asr.emissions.assert_called_once()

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
