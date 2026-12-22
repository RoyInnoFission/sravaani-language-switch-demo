"""Regression tests for short responses, phonetic scripts and call state."""
from types import SimpleNamespace
import json
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

from playback.live_server import Engine
from playback.asr_events import AsrEvents
from playback.reply_preference import ReplyPreference
from playback.switch_evidence import decide, phonetic_match
from playback.turn_routing import RATE, TurnStream
from voicebot_worker import final_result


class SwitchEvidenceTests(unittest.TestCase):
    @patch("playback.live_server.urlopen")
    def test_mic_preview_uses_same_json_without_calling_model(self, send):
        engine = Engine()
        def preview(seq, text):
            return engine.dialogue("mic", seq, {"text": text, "preview_only": True})
        first = preview(0, "मुझे पानी चाहिए")
        self.assertEqual(first["current_turn_asr"]["total_words"], 3)
        self.assertIsNone(first["reply"])
        command = preview(1, "Switch to English")
        self.assertEqual(command["action"], "confirm")
        self.assertEqual(command["current_turn_asr"]["reply_language"], "en")
        next_turn = preview(2, "আমি কাল আসব")["current_turn_asr"]
        self.assertEqual((next_turn["previous_language"], next_turn["detected_language"]), ("hi", "bn"))
        self.assertEqual(next_turn["reply_language"], "en")
        self.assertTrue(next_turn["language_changed"])
        send.assert_not_called()

    @patch("playback.live_server.urlopen")
    def test_model_receives_word_mix_and_independent_language_changes(self, send):
        engine = Engine()
        send.return_value.__enter__.return_value.read.return_value = json.dumps({
            "choices": [{"message": {"content": json.dumps({"intent": "other"})}}]})

        def ask(seq, text, route=None):
            result = engine.dialogue("one", seq, {"text": text, "route": route})
            messages = json.loads(send.call_args.args[0].data)["messages"]
            self.assertEqual(messages[-1], {"role": "user", "content": result["content"]})
            mix = json.loads(messages[0]["content"].splitlines()[-1])["current_turn_asr"]
            self.assertEqual(result["current_turn_asr"], mix)
            return mix

        text = "मुझे कल सुबह अपने पिता के लिए एक अच्छे चिकित्सक से मिलने का समय चाहिए कृपया बताइए কখন আসব please"
        first = ask(0, text, {"speaker": {"voice_match": True}, "receipt": "private"})
        self.assertEqual(first["total_words"], 20)
        self.assertEqual(first["word_counts"], {"hi": 17, "bn": 2, "en": 1, "unknown": 0})
        self.assertEqual(first["word_percent"], {"hi": 85, "bn": 10, "en": 5, "unknown": 0})
        self.assertEqual((first["score_pct"], first["detected_language"]), (85, "hi"))
        self.assertFalse(first["language_changed"])
        self.assertFalse(first["reply_language_changed"])
        self.assertNotIn("speaker", first)
        self.assertNotIn("receipt", first)

        held = ask(1, "I need help", {"decisive": False, "switch_reason": "audio_conflict"})
        self.assertFalse(held["language_changed"])
        self.assertEqual((held["leader"], held["detected_language"]), ("en", "hi"))
        self.assertEqual(held["switch_reason"], "audio_conflict")
        changed = ask(2, "আমি কাল কখন আসব")
        self.assertEqual((changed["previous_language"], changed["detected_language"]), ("hi", "bn"))
        self.assertTrue(changed["language_changed"])
        self.assertTrue(changed["reply_language_changed"])

        self.assertEqual(engine.dialogue("one", 3, {"text": "Please switch to English"})["action"], "confirm")
        self.assertEqual(send.call_count, 3)
        override = ask(4, "আমি কাল কখন আসব 123")
        self.assertEqual(override["word_percent"]["unknown"], 20)
        self.assertFalse(override["language_changed"])
        self.assertTrue(override["reply_language_changed"])
        self.assertEqual((override["detected_language"], override["reply_language"]), ("bn", "en"))
        self.assertEqual(override["preferred_reply_language"], "en")

        # A fresh conversation has no previous language. A clarification
        # selects a reply without replacing the mixed request's word counts.
        original = "আমি কাল আসব will you come"
        question = engine.dialogue("two", 0, {"text": original})
        self.assertEqual(question["action"], "ask")
        self.assertEqual(send.call_count, 4)
        resumed = engine.dialogue("two", 1, {"text": "Hindi"})
        self.assertEqual(resumed["content"], original)
        context = resumed["current_turn_asr"]
        self.assertEqual(context["total_words"], 6)
        self.assertIsNone(context["previous_language"])
        self.assertIsNone(context["detected_language"])
        self.assertEqual(context["reply_language"], "hi")
        self.assertFalse(context["language_changed"])
        self.assertEqual(send.call_count, 5)

    def test_stream_metadata_includes_counts_with_change_flag(self):
        stream = AsrEvents("call")
        for i, text in enumerate(("मैं कल आऊंगा", "আমি কাল আসব please"), 1):
            stream.publish({"turns": [dict(decide([{"text": text}]), id=i, transcript=text)]}, 5, 1500)
        info = stream.events[-1][2]
        self.assertTrue(info["language_changed"])
        self.assertEqual((info["previous_language"], info["language"]), ("hi", "bn"))
        self.assertEqual(info["total_words"], 4)
        self.assertEqual(info["word_counts"]["bn"], 3)
        self.assertEqual(info["language_mix_pct"]["bn"], 75)

    def test_acknowledgements_never_vote_or_consume_a_request(self):
        for phrase in ("Haa, naa. Haan ji!", "হ্যাঁ না হ্যাঁ", "हाँ जी नहीं।", "হ্যা হ্যাঁ জি",
                       "हां हाँजी ना", "yes yes NO ok", "ठीक है ठीक है", "ঠিক আছে",
                       "um hmm uh", "yeah হ্যাঁ जी", "यस यस यस", "না না ১২৩", "হ্যাঁ না"):
            with self.subTest(phrase=phrase):
                rows = [{"text": phrase}]
                self.assertIsNone(decide(rows)["language"])
                for prior in ("bn", "en", "hi"):
                    route = decide(rows, prior)
                    self.assertEqual((route["language"], route["switch_words"], route["decisive"]), (prior, 0, False))
                    self.assertEqual(ReplyPreference().accept(phrase, route, prior)[:3], ("answer", phrase, prior))

    def test_repetitions_and_duration(self):
        for words in ("या या या", "क्या क्या क्या", "o o o", "okang o kang o kang", "yes yes doctor"):
            self.assertFalse(decide([{"text": words}], "bn", speech_ms=2200)["decisive"])
        for text, duration, expected, minimum in (
                ("good morning", 520, "hi", 3), ("good morning", 1050, "en", 2),
                ("I need help", 780, "en", 3), ("हाँ हाँ हाँ हाँ good morning", 1200, "en", 2),
                ("I speak বাংলা", 1500, "hi", 3)):
            result = decide([{"text": text}], "hi", speech_ms=duration)
            self.assertEqual((result["language"], result["switch_min_words"]), (expected, minimum))

    def test_explicit_choice_takes_priority(self):
        for words in ("Hindi", "speak Hindi", "हिंदी में बोलिए"):
            route = decide([{"text": words}], "bn", speech_ms=450)
            self.assertEqual(ReplyPreference().accept(words, route, "bn")[2], "hi")

    def test_phonetics_in_both_directions(self):
        for src, target, original, native in (
                ("bn", "hi", "মুঝে পানি চাহিয়ে", "मुझे पानी चाहिए"),
                ("bn", "hi", "আপকা বচ্চা ময়ূর হামারি ক্লাস মে পড়তা হ্যায়", "आपका बच्चा मयूर हमारी क्लास में पढ़ता है"),
                ("bn", "hi", "হাঁ বিলকুল আপ ইসি নম্বর পর মুঝে কল করে", "हाँ बिल्कुल आप इसी नंबर पर मुझे कॉल करें"),
                ("hi", "bn", "आमि भात चाइ", "আমি ভাত চাই")):
            self.assertEqual(phonetic_match(original)[0], target)
            self.assertEqual(decide([{"text": original}], "en")["language"], "en")
            for mode in ("on", "off"):
                with patch.dict(os.environ, SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE=mode):
                    stream = TurnStream(Mock(languages=("hi", "bn", "en")))
                    raw = {"text": original}
                    row = dict(text=original, alternate=native, language=target, raw_ctc=raw, start=0., end=2.)
                    stream.check_indic_reading(row, 0, RATE)
                    selected, vote = stream.select([row])
                    self.assertEqual((selected[0]["text"], vote["language"]), (native, target))
                    self.assertEqual(selected[0]["decoder"], "indic_verified")
                    self.assertIs(selected[0]["raw_ctc"], raw)
                    self.assertEqual(raw["text"], original)

    def test_cached_ctc_matches_across_scripts_no_extra_encoder(self):
        model = Mock(languages=("hi", "bn", "en"))
        model.asr.blank = 0
        model.asr.allowed = {"hi": np.array([0, 1, 2])}
        model.asr.sp.decode.return_value = "आप कैसे"
        stream = TurnStream(model)
        original = "আপ কাইসে"
        row = dict(text=original, alternate=original, language="bn")
        stream.refined[(0, RATE, "emissions")] = np.eye(4)[[0, 1, 1, 0, 2]]
        stream.check_indic_reading(row, 0, RATE)
        model.asr.sp.decode.assert_called_once_with([1, 2])
        model.asr.emissions.assert_not_called()
        self.assertEqual((row["language"], row["text"]), ("hi", "आप कैसे"))

    def test_no_blind_rewriting(self):
        self.assertIsNone(phonetic_match("মেরা বাংলা গান"))
        self.assertIsNone(phonetic_match("মুঝে পানি চাহিয়ে tomorrow"))
        stream = TurnStream(Mock(languages=("hi", "bn", "en")))
        for original, alternate in (("মুঝে পানি চাহিয়ে", "यह गलत है"), ("মুঝে পানি চাহিয়ে", ""),
                                    ("তো আভি আপ কহিঁ বাহার হ্যাঁ ক্যা", "तो अभी आप कहीं बाहर हैं क्या"),
                                    ("মুঝে ৭ চাহিয়ে", "मुझे ८ चाहिए"), ("মুঝে নেহি চাহিয়ে", "मुझे नहीं चाहिए"),
                                    ("মেরা নাম রাম হ্যায়", "मेरा नाम श्याम है")):
            row = dict(text=original, alternate=alternate, language="hi")
            stream.check_indic_reading(row, 0, RATE)
            self.assertEqual((row["text"], row["alternate"]), (original, original))
            self.assertTrue(row["phonetic_conflict"])

    def test_new_stream_inherits_only_confirmed_call_language(self):
        model = Mock(languages=("bn", "hi", "en"))
        guard = SimpleNamespace(identity=SimpleNamespace(turn_language="bn"))
        self.assertEqual(TurnStream(model, speaker_guard=guard).previous_turn_language, "bn")
        self.assertIsNone(TurnStream(model, speaker_guard=guard, detect_language=False).previous_turn_language)
        self.assertIsNone(TurnStream(model).previous_turn_language)

    def test_worker_cannot_recombine_short_answers_into_a_switch(self):
        spans = [dict(text=w, language="en", start=i, end=i+1) for i, w in enumerate(("tomorrow", "morning"))]
        turns = [decide([row], "bn") for row in spans]
        result = final_result(spans, turns, 64000, 0.)
        self.assertEqual(result["language"], "bn")
        self.assertFalse(result["turn_route"]["decisive"])

    @patch("playback.live_server.urlopen")
    @patch("playback.live_server.json.load", return_value={"choices": [{"message": {"content": "{}"}}]})
    @patch("playback.appointment_preview.render", return_value="ok")
    def test_dialogue_recount_preserves_audio_veto(self, *_):
        engine = Engine()
        reply = engine.dialogue("one", 0, {"text": "আমি বাংলা বলি"})
        self.assertEqual(reply["language"], "bn")
        for i, reason in enumerate(("insufficient_words", "audio_conflict", "phonetic_conflict"), 1):
            route = dict(language="hi", decisive=False, switch_reason=reason)
            reply = engine.dialogue("one", i, {"text": "मुझे पानी चाहिए", "route": route})
            self.assertEqual(reply["language"], "bn")
            self.assertFalse(reply["evidence"]["decisive"])
