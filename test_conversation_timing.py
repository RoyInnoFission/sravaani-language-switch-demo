import unittest
from unittest.mock import Mock

import numpy as np

from playback.speech_check import CallerIdentity, SpeakerGuard, interference_reason
from playback.speaking_pace import SpeakingPace, held_sound
from playback.turn_routing import TurnStream
from test_speaking_pace import audio, model, phrases


class ConversationTiming(unittest.TestCase):
    def stream(self, text, context="faq", **options):
        stream = TurnStream(model(.98), endpoint_context=context, **options)
        phrases(stream, text, "please change the date")
        return stream

    def test_first_short_sound_can_be_mistranscribed_before_pace_is_known(self):
        for step in (5120, 999999):
            stream = self.stream("आज")
            stream.model.completion_model.side_effect = [.03, .99]
            data = audio(320, -3000, 1400, -1250)
            turns = []
            for i in range(0, len(data), step):
                result = stream.feed(data[i:i+step])
                turns.extend(result["turns"])
                if result.get("live_pause") and i < 3200*32:
                    self.assertIsNone(result["live_pause"]["speech_wpm"])
            self.assertEqual([(t["id"], t["transcript"]) for t in turns], [(1, "please change the date")])
            self.assertEqual(stream.model.completion_model.call_count, 2)
            self.assertLessEqual(turns[0]["pause_policy"]["wait_ms"], 1000)

    def test_extended_filler_spellings_survive_without_the_completion_model(self):
        for text in ("uhhhh", "I want ummmm", "hmmmm", "আমি উম্ম্ম", "হুম্ম", "मुझे हम्म्म", "अम्म"):
            with self.subTest(text=text):
                stream = self.stream(text)
                stream.model.completion_model = None
                result = stream.feed(audio(320, -3100))
                self.assertFalse(result["turns"])
                self.assertEqual(result["live_pause"]["cue"], "hesitation")
                self.assertEqual(len(stream.feed(audio(-1000))["turns"]), 1)

    def test_short_hum_can_hold_an_empty_draft_without_creating_a_word(self):
        t = np.arange(5120)/16000
        hum = (2000*np.sin(2*np.pi*170*t) + 800*np.sin(2*np.pi*340*t)
               + 300*np.sin(2*np.pi*510*t)).astype("<i2")
        self.assertEqual(held_sound(hum), "hum")
        stream = self.stream("", browser_preview=True)
        result = stream.feed((hum + 1).tobytes() + audio(-2700))
        self.assertTrue(result["waiting_for_more"])
        self.assertFalse(result["committed"] or result["turns"] or result["live_preview"])
        self.assertFalse(stream.feed(b"", final=True)["turns"])
        noise = np.random.default_rng(0).normal(0, 900, 5120)
        for x in (np.zeros(5120), noise, 2000*np.sin(2*np.pi*170*t)):
            self.assertIsNone(held_sound(x))

    def test_speed_and_previous_resumption_change_the_next_uncertain_deadline(self):
        def wait(pace, text="my appointment", score=.5):
            return pace.policy([{"text": text}], 700, [], 1000, score, last_burst_ms=700)["wait_ms"]
        slow, fast = SpeakingPace(), SpeakingPace()
        slow.learn(90, [])
        fast.learn(210, [])
        self.assertGreater(wait(slow), wait(fast))
        initial = wait(fast)
        fast.learn(None, [2850])
        self.assertGreaterEqual(wait(fast), 3200)
        self.assertEqual(wait(fast, "that works for me", .99), 720)
        for _ in range(8):
            fast.learn(210, [])
        self.assertEqual(wait(fast), initial)

    def test_short_confirmation_skips_completion_and_ignores_prior_hesitation(self):
        for text in ("yes", "না", "हाँ"):
            stream = self.stream(text, context="confirmation")
            stream.pace.learn(80, [2950])
            turn, = stream.feed(audio(320, -200))["turns"]
            self.assertEqual(turn["pause_policy"]["wait_ms"], 200)
            stream.model.completion_model.assert_not_called()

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

    def test_microphone_does_not_shorten_thinking_or_incomplete_phrases(self):
        # Even a high audio completion score should not override an open clause.
        for text, gap in [("actually I was thinking", 3100), ("একটু ভাবি", 3000),
                          ("सोच रहा हूं", 3100), ("I need to", 2000), ("আমি যদি কাল", 2000),
                          ("मुझे", 2000), ("um", 2400), ("মানে", 2400), ("मतलब", 2400)]:
            for context in ("faq", "symptoms", "confirmation"):
                with self.subTest(text=text, context=context):
                    stream = self.stream(text, context)
                    first = stream.feed(audio(1200, -gap))
                    self.assertFalse(first["turns"] or first["committed"])
                    self.assertGreater(first["samples_to_endpoint"], 0)
                    turn, = stream.feed(audio(1300, -1600))["turns"]
                    self.assertEqual((turn["id"], turn["transcript"]), (1, "please change the date"))

    def test_repeated_silent_pauses_adapt_without_a_spoken_filler(self):
        for step in (5120, 999999):
            stream = TurnStream(model(.03), endpoint_context="faq")
            drafts = ["we should probably", "we should probably book",
                      "we should probably book tomorrow"]
            def read(pcm, regions, final):
                if not regions:
                    return []
                text = drafts[len(regions)-1]
                return [dict(start=0., end=len(pcm)/16000, language="en", text=text, alternate=text)]
            stream.candidates = read
            # After the first resumption the duration of that pause protects
            # the second pause even when the completion score is ambiguous.
            stream.model.completion_model.side_effect = [.03, .78, .99]
            data = audio(1400, -2050, 900, -2250, 800, -1900)
            turns = []
            for offset in range(0, len(data), step):
                result = stream.feed(data[offset:offset+step])
                turns.extend(result["turns"])
            self.assertEqual([(t["id"], t["transcript"]) for t in turns], [(1, drafts[-1])])
            self.assertEqual(stream.model.completion_model.call_count, 3)

    def test_guarded_preview_shows_wait_without_publishing_private_evidence(self):
        guard = Mock(during_playback=False, detect_changes=False)
        guard.interference.return_value = None
        guard.decision.return_value = dict(accepted=True, status="caller_match", voice_match=True)
        stream = self.stream("let me think", speaker_guard=guard, browser_preview=True)
        draft = stream.feed(audio(1400, -2200))
        self.assertTrue(draft["waiting_for_more"])
        self.assertNotIn("live_pause", draft)
        self.assertFalse(draft["partial"] or draft["turns"] or draft["committed"])
        guard.decision.assert_not_called()
        final = stream.feed(audio(1000, -1600))
        self.assertFalse(final["waiting_for_more"])
        self.assertEqual([t["id"] for t in final["turns"]], [1])
        guard.decision.assert_called_once()

    def test_thinking_has_a_bound_and_stop_still_finishes_immediately(self):
        stream = self.stream("let me think")
        draft = stream.feed(audio(1000, -3200))
        self.assertFalse(draft["turns"])
        self.assertLessEqual(draft["live_pause"]["wait_ms"], 4000)
        turn, = stream.feed(audio(-900))["turns"]
        self.assertEqual(turn["reason"], "pause")
        stream = self.stream("let me think")
        self.assertFalse(stream.feed(audio(1000, -600))["turns"])
        turn, = stream.feed(b"", final=True)["turns"]
        self.assertEqual(turn["reason"], "stop")

    def test_bengali_uncertainty_depends_on_audio_and_previous_pauses(self):
        from playback.turn_endpoint import contextual_policy
        def wait(score, gaps):
            policy = dict(cue="bn_uncertain", pace_wpm=130, completion_score=score, wait_ms=2250)
            return contextual_policy(policy, [{"text": "আগামী মাসের প্রথম সপ্তাহ"}],
                                     "faq", gaps=gaps)["wait_ms"]
        self.assertEqual(wait(.85, []), 1000)
        self.assertEqual(wait(.2, []), 2250)
        self.assertEqual(wait(.85, [1700]), 2250)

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
            guard.interference.return_value = None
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
