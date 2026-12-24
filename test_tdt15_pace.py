"""Offline speed contract checks, no model weights needed."""

import unittest
from unittest.mock import Mock
import numpy as np
from playback.turn_routing import TurnModel
from playback.asr_events import AsrEvents
from playback.live_server import Engine
from tdt15.pace import PaceTotals, active_samples, metrics, speed_fields
from voicebot_worker import final_result, WorkerStreams


class ActivityModel:
    measure_activity = True
    speech_regions = TurnModel.speech_regions


class PaceTests(unittest.TestCase):
    def test_merged_pause_partial_frame_and_cutoff(self):
        model = ActivityModel()
        scores = np.r_[np.ones(16), np.zeros(3), np.ones(16)]
        model.turn_vad = lambda x: scores
        n = len(scores) * 512 - 80
        regions = model.speech_regions(np.ones(n, dtype=np.int16))
        self.assertEqual(len(regions), 1)
        self.assertEqual(active_samples(regions, 17 * 512), 16 * 512)
        self.assertEqual(active_samples(regions, n), 32 * 512 - 80)

    def test_weighted_conversation_and_silence(self):
        totals = PaceTotals()
        for seconds in (8, 10, 13, 20):
            t = metrics("word " * 20, 128000, seconds * 16000)
            self.assertEqual(t["speech_wpm"], 150)
            self.assertEqual(t["silence_ms"], (seconds - 8) * 1000)
        totals.add(t)
        second = metrics("one two three", 32000, 48000)
        totals.add(second)
        self.assertEqual(second["speech_wpm"], 90)
        self.assertEqual(second["average_speech_wpm"], 138)
        self.assertIsNone(metrics("", 0, 16000)["speech_wpm"])
        self.assertFalse(speed_fields({"speech_ms": 1234}))

    def test_delivery(self):
        text = "please change the date"
        t = dict(
            id=1,
            transcript=text,
            language="en",
            decisive=True,
            **metrics(text, 24000, 48000),
        )
        for payload in (
            final_result([], [t], 96000, 0),
            AsrEvents("test").metadata(t, 10, 3000),
            Engine().dialogue(
                "mic", 0, {"text": text, "route": t, "preview_only": True}
            )["current_turn_asr"],
        ):
            self.assertEqual(speed_fields(payload), speed_fields(t))

    def test_average_across_captures_and_retry(self):
        class Stub:
            previous_turn_language = None
            heard_speech = True

            def __init__(self, model, **kwargs):
                self.model = model

            def feed(self, pcm, final):
                text = self.model.text
                t = dict(
                    id=1,
                    transcript=text,
                    language="en",
                    decisive=True,
                    **metrics(text, 16000, 16000),
                )
                return dict(
                    turns=[t],
                    committed=[{"text": text}],
                    partial=[],
                    silence={},
                    live_route=None,
                    language_detection_enabled=False,
                )

        class Model:
            stream_class = Stub

        m = Model()
        worker = WorkerStreams()
        worker.adaptive = worker.strict = False
        worker.caller_guard = Mock(return_value=None)

        def capture(key, call, text):
            m.text = text
            result = worker.feed(
                m, key, 0, bytes(32000), True, call=call, detect_language=False
            )
            return result["average_speech_wpm"]

        self.assertEqual(capture("a", "first", "one two"), 120)
        self.assertEqual(capture("a", "first", "one two"), 120)
        self.assertEqual(capture("b", "first", "please change the date"), 180)
        self.assertEqual(capture("c", "other", "please change the date"), 240)
