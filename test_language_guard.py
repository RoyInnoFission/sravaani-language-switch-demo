"""Conversation-level language switching with real receipt checks and a fake clock."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from playback.language_guard import directive, grammar, retry_command
from playback.live_server import Engine, ClientError
from playback.reply_preference import ReplyPreference



BN = "আমি কখন আসব"
HI = "मुझे कब आना चाहिए"
MATCH = dict(accepted=True, voice_match=True, reference_ready=True)


class SwitchingTests(unittest.TestCase):
    def setUp(self):
        self.clock = patch("time.monotonic", return_value=100).start()
        self.addCleanup(patch.stopall)
        self.engine = Engine()
        self.engine.adaptive = True
        self.seq = 0

    def say(self, text, ms=1000, **fields):
        turn = dict(transcript=text, speaker=MATCH, voice_activity_ms=ms,
                    id=self.seq + 1, **fields)
        self.engine.authorize(turn)
        result = self.engine.dialogue("mic", self.seq, dict(
            text=text, route=turn, preview_only=True))
        self.seq += 1
        return result["action"], result["language"], result["content"]

    def test_grammar_not_names_or_script(self):
        for text in ("I am", "Dr Sen Monday", "রাহুল সেন", "हिन्दी 123", BN + " " + HI):
            self.assertIsNone(grammar(text))
        for text, target in ((BN, "bn"), (HI, "hi"), ("When can I come", "en")):
            self.assertEqual(grammar(text), target)

    def test_receipt_required_and_two_cues(self):
        self.say("When can I come")
        with self.assertRaises(ClientError):
            self.engine.dialogue("mic", 1, dict(text=BN, route=dict(speaker=MATCH)))
        self.assertEqual(self.say(BN)[:2], ("answer", "en"))
        self.assertEqual(self.say(BN, 500)[:2], ("answer", "en"))
        self.assertEqual(self.say(BN)[:2], ("answer", "en"))
        self.assertEqual(self.say(BN)[:2], ("ask", "en"))
        self.assertEqual(self.say("হ্যাঁ", 450), ("answer", "bn", BN))

    def test_missing_microphone_turn_breaks_streak(self):
        self.say("When can I come")
        self.say(HI)
        turn = dict(transcript=HI, id=4, speaker=MATCH, speech_ms=800)
        self.engine.authorize(turn)
        result = self.engine.dialogue("mic", self.seq, dict(
            text=HI, route=turn, preview_only=True))
        self.assertEqual(result["action"], "answer")

    def test_cooldown_keeps_evidence_and_waits_for_fresh_turn(self):
        self.say("Speak English")
        self.clock.return_value = 112
        self.assertEqual(self.say(HI)[0], "answer")
        self.clock.return_value = 114.9
        self.assertEqual(self.say(HI)[0], "answer")
        self.clock.return_value = 115
        self.assertEqual(self.say(HI)[0], "ask")
        self.assertEqual(self.say("no", 350), ("answer", "en", HI))
        self.assertEqual(self.say("Speak Hindi")[:2], ("confirm", "hi"))

    def test_one_clarification_then_resume(self):
        self.say("When can I come")
        self.say(BN)
        self.assertEqual(self.say(BN)[0], "ask")
        self.assertIn("clearly", self.say("hmm", 350)[2])
        self.assertEqual(self.say("hmm", 350), ("answer", "en", BN))

    def test_commands_in_other_scripts_take_priority(self):
        self.say("Speak English")
        self.assertEqual(self.say("আই উড লাইক টু স্পিক ইন হিন্দি")[:2], ("confirm", "hi"))
        self.assertEqual(self.say("कैन यू स्पीक इन इंग्लिश, after Tuesday"),
                         ("answer", "en", "after Tuesday"))
        self.assertEqual(directive("প্লিজ সুইচ টু ইংলিশ")[0], "en")
        self.assertEqual(directive("स्विच टू हिंदी")[0], "hi")
        for text in ("I teach Hindi", "Don't speak Hindi", "Speak Hindi, speak Bengali", "No, Hindi"):
            self.assertIsNone(directive(text)[0])

    def test_worker_streak_breaks_on_unverified_turn(self):
        policy = ReplyPreference()
        def send(text, verified=True):
            turn = dict(transcript=text, language="en", speech_ms=900,
                        speaker=MATCH if verified else {})
            policy.annotate(turn)
            return turn.get("reply_decision")
        send("When can I come")
        send(HI)
        self.assertIsNone(send(HI, False))
        self.assertEqual(send(HI)["action"], "answer")
        self.assertEqual(send(HI)["action"], "ask")
        self.assertEqual(send("yes"), dict(action="answer", language="hi", content=HI))

    def test_audio_retry_uses_english_mask_once(self):
        with patch.dict('sys.modules', {'tdt15.speech_router': Mock()}):
            from tdt15.adapter import Stream15
        stream = Stream15.__new__(Stream15)
        stream.model = Mock(task="speech")
        decoder = stream.model.reader.open.decode
        decoder.return_value = "I would like to speak in English"
        audio = np.full(16000, 800, dtype=np.int16)
        bad = "I would লাইক speak ইং"
        target = retry_command(bad, audio, stream.decode_command)
        self.assertEqual(target, "en")
        self.assertEqual(decoder.call_args.args[1], "en")
        self.assertEqual(self.say(bad, recovered_command=target)[:2], ("confirm", "en"))
        for text in ("please speak to ডাক্তার", "please do not speak বাংলা", "hello"):
            self.assertIsNone(retry_command(text, audio, stream.decode_command))
        self.assertIsNone(retry_command(bad, np.tile(audio, 7), stream.decode_command))
        self.assertIsNone(retry_command(bad, audio * 0, stream.decode_command))
        decoder.assert_called_once()
        decoder.return_value = "Speak Hindi, book a visit"
        self.assertIsNone(retry_command(bad, audio, stream.decode_command))
        decoder.side_effect = RuntimeError()
        self.assertIsNone(retry_command(bad, audio, stream.decode_command))
