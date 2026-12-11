import unittest

from playback.reply_preference import ReplyPreference
from playback.appointment_preview import render


class PreferenceTests(unittest.TestCase):
    def test_resume_then_retain_then_change(self):
        state = ReplyPreference()
        route = {"language":"en", "leader":"bn", "decisive":False, "words":21,
                 "counts":{"bn":8, "en":7, "hi":6}}
        action, _, lang, _ = state.accept("Which doctor is available?", route, "en")
        self.assertEqual((action, lang), ("ask", "bn"))
        result = state.accept("হিন্দি", {"words":1,"language":"bn"}, lang)
        self.assertEqual(result, ("answer", "Which doctor is available?", "hi", route))
        self.assertEqual(state.accept("Next week?", {"language":"en","decisive":True}, "hi")[2], "hi")
        self.assertEqual(state.accept("Please answer in English.", {}, "hi")[2], "en")

    def test_language_mention_and_one_word_do_not_set_a_preference(self):
        state = ReplyPreference()
        self.assertEqual(state.accept("I teach Hindi", {"language":"en","decisive":True}, "bn")[0], "answer")
        self.assertIsNone(state.preferred)
        self.assertEqual(state.accept("हाँ", {"words":1,"language":"hi"}, "en")[2], "en")

    def test_clarification_can_include_a_new_constraint(self):
        state = ReplyPreference()
        state.pending = ("Book a visit.", {"language":"bn"})
        result = state.accept("Hindi, after Tuesday.", {}, "bn")
        self.assertEqual(result[:3], ("answer", "Book a visit.\nafter Tuesday", "hi"))

    def test_unclear_word_does_not_consume_original_or_repeat_question(self):
        state = ReplyPreference()
        state.pending = ("Book a visit.", {"language":"bn"})
        self.assertEqual(state.accept("hmm", {}, "bn")[0], "waiting")
        self.assertEqual(state.accept("हिंदी", {}, "bn")[:3], ("answer", "Book a visit.", "hi"))

    def test_isolated_microphone_variant_only_resolves_a_pending_choice(self):
        state = ReplyPreference()
        state.accept("हेदी", {"words":1}, "bn")
        self.assertIsNone(state.preferred)
        state.pending = ("When is a doctor available?", {})
        self.assertEqual(state.accept("हेदी", {}, "bn")[:3], ("answer", "When is a doctor available?", "hi"))

    def test_calendar_preview_only_mentions_dates_from_request(self):
        plan = {"intent":"check_availability", "date_phrase":"twelve and thirteen"}
        reply = render(plan, "avoid twelve and thirteen of this month", "hi")
        self.assertIn("12 और 13", reply)
        self.assertIn("पुष्टि नहीं", reply)
        self.assertNotIn("12", render(plan, "another day please", "hi"))
