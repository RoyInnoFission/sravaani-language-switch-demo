import unittest
from unittest.mock import Mock

import numpy as np

from playback.speech_check import CallerIdentity, SpeakerGuard, interference_reason
from playback.turn_routing import TurnStream
from test_speaking_pace import audio, model, phrases


class ConversationTiming(unittest.TestCase):
    def stream(self, text, context="faq", **options):
        stream = TurnStream(model(.98), endpoint_context=context, **options)
        phrases(stream, text, "please change the date")
        return stream

    def test_exact_targets_on_audio_clock(self):
        for text, context, ms in [
                ("yes", "confirmation", 200), ("না", "confirmation", 200),
                ("नहीं", "confirmation", 200), ("yes yes", "confirmation", 200),
                ("doctor Sen", "doctor", 800), ("I have a cough", "symptoms", 1000),
                ("when do you open", "faq", 450)]:
            with self.subTest(text=text):
                stream = self.stream(text, context, expecting_short=context == "confirmation")
                response = stream.feed(audio(1200, 1-ms))
                self.assertFalse(response["turns"])
                self.assertEqual(response["samples_to_endpoint"], 16)
                turn, = stream.feed(audio(-1))["turns"]
                self.assertEqual(turn["pause_policy"]["wait_ms"], ms)
                self.assertEqual(turn["endpoint_s"], (1200 + ms) / 1000)

    def test_correction_resumption_and_field_safety(self):
        for text, context, field in [("no but", "confirmation", None), ("doctor", "doctor", None),
                                     ("yes", "confirmation", "phone"), ("yes", "confirmation", "address"),
                                     ("yes", "confirmation", "whatsapp_number"),
                                     ("yes", "confirmation", "patient_name")]:
            stream = self.stream(text, context, field=field, expecting_short=True)
            self.assertFalse(stream.feed(audio(800, -850))["turns"], text)
            turns = stream.feed(audio(600, -2000))["turns"]
            self.assertEqual([t["transcript"] for t in turns], ["please change the date"])

    def test_custom_target_and_onset_across_packets(self):
        stream = self.stream("yes", "confirmation", endpoint_target_ms=320)
        self.assertEqual(stream.feed(audio(500, -200))["samples_to_endpoint"], 120*16)
        self.assertFalse(stream.feed(audio(450))["turns"])
        self.assertEqual(stream.feed(audio(-1700))["turns"][0]["transcript"], "please change the date")
        for options in ({"endpoint_context": "bad"}, {"endpoint_context": "doctor", "endpoint_target_ms": 10}):
            with self.assertRaises(ValueError):
                TurnStream(model(.9), **options)

    def test_verified_playback_signal_does_not_publish_or_enroll(self):
        for text, verified, expected in [("please wait", True, True), ("wait", True, True),
                                         ("হুম হুম", True, False), ("please stop", False, False)]:
            guard = Mock(during_playback=True, detect_changes=False)
            guard.verified_interruption.return_value = verified
            stream = self.stream(text, speaker_guard=guard)
            result = stream.feed(audio(1200))
            self.assertEqual(result.get("verified_interruption", False), expected)
            self.assertFalse(result["partial"] or result["turns"] or result["committed"])
            guard.decision.assert_not_called()

    def test_proof_requires_clean_matching_voice_on_same_turn(self):
        identity = CallerIdentity(isolate_caller=False)
        guard = SpeakerGuard(None, identity, during_playback=True)
        guard.turn = 1
        v = np.array([1., 0.])
        guard.evidence = [(v, 0., .8, 16000, 0., False)]
        self.assertFalse(guard.verified_interruption(1))
        identity.reference = identity.confirmation = v
        self.assertTrue(guard.verified_interruption(1))
        self.assertFalse(guard.verified_interruption(2))
        guard.evidence.append((v, .29, .8, 16000, .2, False))
        self.assertFalse(guard.verified_interruption(1))
        guard.evidence = [(v[::-1], 0., .8, 16000, 0., False)]
        self.assertFalse(guard.verified_interruption(1))

    def test_click_and_broadband_noise_are_not_speech(self):
        click = np.zeros(3200, dtype="<i2")
        click[360] = 20000
        self.assertEqual(interference_reason(click), "non_speech")
        noise = np.random.default_rng(42).normal(0, 1200, 24000).astype("<i2")
        self.assertEqual(interference_reason(noise), "non_speech")
        self.assertIsNone(interference_reason(np.full(3200, 75, dtype="<i2")))

    def test_sustained_tones_do_not_seed_enrollment(self):
        t = np.arange(32000) / 16000
        music = sum(1700 * np.sin(2*np.pi*f*t) for f in (178, 355, 532, 710)).astype("<i2")
        self.assertEqual(interference_reason(music, enrolling=True), "background_noise")

    def test_question_type_changes_only_between_turns(self):
        from playback.live_server import Engine
        import time
        engine = Engine()
        engine.owner, engine.touched = "call", time.monotonic()
        engine.stream = self.stream("yes")
        for seq, (data, context) in enumerate([(audio(500), "confirmation"), (audio(-220), "doctor"),
                                                (audio(600, -810), "doctor")]):
            response = engine.request("audio", "call", seq, data, None, endpoint_context=context)
            if seq:
                self.assertEqual(response["turns"][0]["pause_policy"]["wait_ms"], [0, 200, 800][seq])
