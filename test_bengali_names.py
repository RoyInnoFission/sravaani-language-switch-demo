"""Bengali name review with deterministic alternate ASR readings."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

import prepare_tdt15
from playback import bengali_patient as bn
from playback.bn_name_grammar import joins
from playback.reply_preference import ReplyPreference
from voicebot_worker import transcribe


class Names(unittest.TestCase):
    def check_name(self, text, *readings):
        model = Mock()
        model.asr.transcribe.side_effect = readings
        return bn.review(text, np.zeros(16000, dtype="<i2"), model, field="patient_name")

    def test_default_is_ctc_even_with_tdt_installed(self):
        with TemporaryDirectory() as folder, patch.object(prepare_tdt15, "ROOT", Path(folder)), patch.dict(os.environ):
            (Path(folder) / "models/sravaani15").mkdir(parents=True)
            os.environ.pop("SRAVAANI_VERSION", None)
            self.assertFalse(prepare_tdt15.use_tdt())
            os.environ["SRAVAANI_VERSION"] = "1.5"
            self.assertTrue(prepare_tdt15.use_tdt())

    def test_boundary_requires_clarification(self):
        self.assertEqual(len(joins()), 58)
        for joined, parts in [("সঞ্জয়", "সম্ জয়"), ("উজ্জ্বল", "উৎ জ্বল"),
                              ("দেবেন্দ্র", "দেব ইন্দ্র"), ("সচ্চিদানন্দ", "সৎ চিৎ আনন্দ")]:
            with self.subTest(joined=joined):
                result = self.check_name(joined + " সেন", parts + " সেন")
                self.assertEqual(result["clarify"], bn.BOUNDARY_RETRY)
                self.assertNotIn("name", result)

    def test_literal_sound_and_surname(self):
        original = "আমার নাম শঙ্কর সেন"
        result = self.check_name(original, "শংকর সেন")
        self.assertEqual(result["name"], "শঙ্কর সেন")
        self.assertEqual(self.check_name(original, "শঙ্কর শেন")["reason"], "surname_conflict")
        self.assertEqual(self.check_name("যতীন সেন", "জতীন সেন")["reason"], "phonetic_variant")
        self.assertEqual(self.check_name("মী সেন", "মি সেন")["reason"], "spelling_conflict")

    def test_narrow_grammar_replay(self):
        text = "আমার নাম সোমদীপ রায়"
        other = "আমার নাম সোন্দীপ রায়"
        self.assertEqual(self.check_name(text, other, text)["status"], "grammar_corroborated")
        self.assertEqual(self.check_name(text, other, TimeoutError())["status"], "clarify")

    def test_mixed_token_needs_anchor_and_two_replays(self):
        text = "সোmদীপ সেন"
        other = "সোমদীপ সেন"
        self.assertEqual(self.check_name(text, other, other)["name"], other)
        self.assertEqual(self.check_name(text, other, "সোমদীপ দাস")["status"], "clarify")
        self.assertEqual(self.check_name(text, "সোমদীপ দাস")["status"], "clarify")

    def test_no_replay_outside_name_scope(self):
        model = Mock()
        for text, field in [("আমি কলকাতা থেকে বলছি", None), ("সোমদীপ সেন", None),
                            ("আমার নাম সোমদীপ সেন", "doctor_name"), ("John Doe", "caller_name")]:
            self.assertIsNone(bn.review(text, np.zeros(16000), model, field=field))
        model.asr.transcribe.assert_not_called()

    @patch("voicebot_worker.Stream")
    def test_standalone_preserves_transcript(self, stream):
        model = Mock(languages=("bn",))
        text = "আমার নাম দেবেন্দ্র সেন"
        stream.return_value.feed.return_value = dict(committed=[dict(text=text)])
        model.asr.transcribe.return_value = "দেব ইন্দ্র সেন"
        result = transcribe(model, bytes(32000), "bn", "patient_name")
        self.assertEqual(result["text"], text)
        self.assertEqual(result["bengali_name"]["reason"], "compound_boundary")
        turn = dict(transcript=text, bengali_name=result["bengali_name"],
                    speaker=dict(accepted=True, voice_match=True, reference_ready=True))
        ReplyPreference().annotate(turn)
        self.assertEqual(turn["reply_decision"]["action"], "clarify")
