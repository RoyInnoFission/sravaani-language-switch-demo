import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np

from playback.asr_events import AsrEvents
from playback.final_reading import rescore, single_script
from playback.speech_check import CallerIdentity, SpeakerGuard
from playback.turn_endpoint import endpoint_pause_ms
from voicebot_worker import warm_final_models


class FinalReadingTests(unittest.TestCase):
    def setUp(self):
        self.stream = SimpleNamespace(field=None, fixed=[], detect_language=True)
        self.pcm = np.ones(24000, dtype="<i2")
        self.row = dict(text="i need help", decoder="multilingual", language="en",
                        start=0., end=1.5, raw_ctc={"text":"raw"})

    def run_reading(self):
        return rescore(self.stream, self.pcm, [dict(start=0,end=len(self.pcm))],
                       [self.row], {"language":"en","language_detection_enabled":True})

    @patch.dict(os.environ, SRAVAANI_EN_FINAL="whisper")
    @patch("playback.final_reading.english_model")
    def test_custom_terms_fields_and_switches_keep_original(self, model):
        for t in ("मैं need help", "i need 5", "আমি আসছি"):
            self.row["text"] = t
            self.assertEqual(self.run_reading()[0][0], self.row)
        self.row.update(text="i need help", context_terms=["help"])
        self.run_reading()
        self.row.pop("context_terms")
        self.stream.field = "patient_name"
        self.run_reading()
        model.assert_not_called()
        self.assertFalse(single_script("अभी ५","hi"))
        self.assertTrue(single_script("मैं बात कर रहा हूँ","hi"))

    @patch.dict(os.environ, SRAVAANI_EN_FINAL="whisper")
    @patch("playback.final_reading.english_model")
    def test_final_preserves_raw_tokens_and_rejects_low_confidence(self, model):
        segment = SimpleNamespace(no_speech_prob=.1, avg_logprob=-.2, compression_ratio=1.,
                                  text="I need some help.")
        model.return_value.transcribe.return_value = ([segment], None)
        rows, decision = self.run_reading()
        self.assertEqual(rows[0]["text"], "i need some help")
        self.assertEqual(decision["words"], 4)
        self.assertEqual(rows[0]["raw_ctc"], self.row["raw_ctc"])
        segment.no_speech_prob = .95
        self.assertEqual(self.run_reading()[0][0], self.row)

    def test_explicit_closing_and_unfinished_turn(self):
        def wait(text, **kw):
            return endpoint_pause_ms([{"text":text}], **kw)
        self.assertEqual(wait("thank you very much"), 800)
        self.assertEqual(wait("जी धन्यवाद"), 800)
        self.assertEqual(wait("thank you very much", field="address"), 1500)
        self.assertEqual(wait("you know that is all", internal_pauses_ms=[710]), 1000)
        self.assertEqual(wait("could you"), 1500)
        self.assertEqual(wait("हाँ मुझे"), 1500)
        self.assertEqual(wait("hello hello can you hear me"), 1350)
        self.assertEqual(wait("hello hello can you hear me clearly over there"), 1000)

    def test_strict_enrollment_and_playback_never_accept_unknown(self):
        identity = CallerIdentity(isolate_caller=False)
        guard = SpeakerGuard(None,identity,require_match=True)
        for i in (1,2):
            guard.reset_turn()
            guard.turn=i
            guard.evidence=[(np.array([1.,0.]),0.,.95,24000,0.,False)]
            self.assertTrue(guard.suppress_preview())
            self.assertEqual(guard.decision(i)["accepted"], i==2)
        guard.reset_turn()
        self.assertFalse(guard.decision(3)["accepted"])
        guard.during_playback=True
        self.assertFalse(guard.decision(4)["accepted"])

    def test_endpoint_metadata_is_audio_time_only(self):
        info=AsrEvents.endpoint_info(dict(last_speech_s=1.2,endpoint_s=2.,reason="pause"))
        self.assertEqual(info["audio_after_speech_ms"],800)
        self.assertEqual(info["clock"],"input_audio")
        self.assertIsNone(AsrEvents.endpoint_info({})["audio_after_speech_ms"])

    @patch("playback.bengali_final.prepare")
    @patch("playback.final_reading.english_model")
    def test_optional_startup(self, english, shared):
        with patch.dict(os.environ, SRAVAANI_PREWARM="0"):
            warm_final_models()
        english.assert_not_called()
        shared.assert_not_called()
        with patch.dict(os.environ, SRAVAANI_PREWARM="1", SRAVAANI_EN_FINAL="whisper",
                        SRAVAANI_HI_FINAL="precision"):
            warm_final_models()
        shared.assert_called_once()
        english.assert_called_once()
