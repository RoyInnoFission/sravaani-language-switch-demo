"""Pause decisions and final-only handoff, including packet boundaries."""
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

from playback.asr_events import AsrEvents
from playback.smart_turn import verified
from playback.speaking_pace import SpeakingPace, pace_wpm
from playback.speech_check import CallerIdentity
from playback.turn_routing import LANGUAGES, RATE, TurnStream
from voicebot_worker import WorkerStreams


def audio(*durations):
    # Positive milliseconds are speech, negative milliseconds are silence.
    return np.concatenate([np.full(abs(ms)*16, int(ms > 0), dtype="<i2") for ms in durations]).tobytes()


def model(score):
    def regions(x):
        edges = np.diff(np.r_[False, x != 0, False].astype(int))
        return [{"start": int(a), "end": int(b)}
                for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]
    m = Mock(languages=LANGUAGES, completion_model=Mock(return_value=score))
    m.asr.word_spotter = None
    m.speech_regions.side_effect = regions
    m.same_pause.return_value = False
    return m


def phrases(stream, first, second):
    def candidates(pcm, regions, final):
        text = first if len(regions) == 1 else second
        return [dict(text=text, language="en", alternate=text, start=stream.base/RATE,
                     end=(stream.base+len(pcm))/RATE)] if regions else []
    stream.candidates = candidates


class TimingTests(unittest.TestCase):
    def test_bengali_verb_closes_but_linker_and_conditional_stay_open(self):
        for text in ("আমি জানি যে উত্তর পাবো", "এই বাস এখানে চলে", "কাল ফোন আসবে"):
            self.assertLess(SpeakingPace().policy([{"text": text}], 1900, [], 1000, .88)["wait_ms"], 1000)
        for text in ("আমি যদি উত্তর পাই", "আমার বলতে হবে অনেক", "আমি জানি যে",
                     "আমি বাসায় গেলে", "কাল সময় হলে", "তারপর ওরা আবার"):
            self.assertGreater(SpeakingPace().policy([{"text": text}], 1900, [], 1000, .99)["wait_ms"], 2000)

    def test_bengali_thinking_cutoff_rechecks_new_audio(self):
        m = model(.94)
        m.speech_regions.side_effect = lambda x: [{"start": 0, "end": 16000}]
        s = TurnStream(m)
        s.candidates = lambda pcm, regions, final: [dict(text="আমি যদি কাল", language="bn",
            alternate="আমি যদি কাল", start=0., end=len(pcm)/RATE)] if regions else []
        wait = s.feed(audio(1000, -400))["samples_to_endpoint"]
        onset = np.r_[np.zeros(wait-512, "<i2"), np.full(512, 1000, "<i2")]
        draft = s.feed(onset.tobytes())
        self.assertEqual(draft["live_pause"]["cue"], "bn_possible_onset")
        self.assertEqual(draft["samples_to_endpoint"], 2048)
        self.assertEqual(len(s.feed(audio(-150))["turns"]), 1)

    def test_bengali_last_frame_onset_gets_only_one_bounded_recheck(self):
        m = model(.99)
        # Simulate a detector which needs several frames to confirm the onset.
        m.speech_regions.side_effect = lambda x: [{"start": 0, "end": 16000}]
        def stream():
            s = TurnStream(m)
            s.candidates = lambda pcm, regions, final: [dict(text="আমি এখন ভালো আছি", language="bn",
                alternate="আমি এখন ভালো আছি", start=0., end=len(pcm)/RATE)] if regions else []
            return s
        s = stream()
        burst = np.full(512, 3000, "<i2").tobytes()
        check = s.feed(audio(1000, -608) + burst)
        self.assertFalse(check["turns"])
        self.assertEqual(check["live_pause"]["cue"], "bn_possible_onset")
        self.assertEqual(check["samples_to_endpoint"], 2048)
        final = s.feed(burst * 4)
        self.assertEqual(final["turns"][0]["endpoint_s"], 1.768)
        # Steady loud background and a quiet tail both retain the fast deadline.
        for tail in (burst * 20, audio(-640)):
            self.assertEqual(stream().feed(audio(1000) + tail)["turns"][0]["endpoint_s"], 1.64)

    def test_bengali_word_order_and_nested_conditionals(self):
        def wait(text):
            return SpeakingPace().policy([{"text": text}], 1750, [], 1000, .98)["wait_ms"]
        for text in ("তাহলে যদি বৃষ্টি হয়", "আমি যদি যাই তাহলে আমার", "দুটো প্রশ্নের মধ্যে",
                     "আমরা বিভিন্ন জেলায়", "কীভাবে হয় দেখো", "আমি আজ ওনাকে"):
            self.assertGreater(wait(text), 2000, text)
        for text in ("গান শুনি আমরা", "আমি যদি যাই তাহলে আপনি যাবেন", "এখন বাজে কয়টা"):
            self.assertLess(wait(text), 1000, text)

    def test_bengali_short_reply_needs_strong_completion_and_no_field(self):
        for text in ("হ্যাঁ", "ঠিক আছে", "অনেক ধন্যবাদ", "কী হচ্ছে"):
            pace = SpeakingPace()
            rows = [{"text": text}]
            self.assertLess(pace.policy(rows, 950, [], 1000, .97)["wait_ms"], 1000)
            self.assertGreaterEqual(pace.policy(rows, 950, [], 1000, .1)["wait_ms"], 1000)
            self.assertEqual(pace.policy(rows, 950, [], 1500, .97, field="address")["wait_ms"], 1500)
        self.assertEqual(SpeakingPace().policy([{"text": "না"}], 800, [], 550, .99)["wait_ms"], 550)

    def test_bengali_preparation_with_prior_route_is_private_and_validated(self):
        from playback import bengali_final
        m = model(.98)
        type(m).bengali_precision = staticmethod(bengali_final.recognize)
        s = TurnStream(m)
        s.route = "bn"
        s.candidates = lambda pcm, regions, final: [dict(text="আমি ভালো আছি", language="bn",
            alternate="আমি ভালো আছি", start=0., end=len(pcm)/RATE)] if regions else []
        with patch.object(bengali_final, "decode", return_value="this is not Bengali") as read:
            draft = s.feed(audio(3100, -220))
            self.assertFalse(draft["turns"])
            self.assertIsNotNone(s.proposal_pcm)
            self.assertEqual(len(s.proposal_pcm), (3100+640)*16)
            final = s.feed(audio(-500))
            self.assertEqual(final["turns"][0]["transcript"], "আমি ভালো আছি")
            self.assertIsNone(s.proposal_pcm)
            read.assert_called_once()

    def test_bengali_preparation_discarded_on_hold_or_route_change(self):
        from playback import bengali_final
        for lang, phrase in (("bn", "আমি একটু ভাবছি"), ("hi", "मैं सोच रहा हूँ")):
            m = model(.99)
            type(m).bengali_precision = staticmethod(bengali_final.recognize)
            s = TurnStream(m)
            s.route = "bn"
            s.candidates = lambda pcm, regions, final: [dict(text=phrase, language=lang,
                alternate=phrase, start=0., end=len(pcm)/RATE)] if regions else []
            with patch.object(bengali_final, "decode", return_value="ভুল কথা"):
                draft = s.feed(audio(3100, -450))
                self.assertFalse(draft["turns"])
                self.assertIsNone(s.proposal_pcm)
                self.assertIsNone(s.early_bengali)

    def test_bengali_clause_position_can_override_acoustic_confidence(self):
        def cue(text, score):
            return SpeakingPace().policy([{"text": text}], 1500, [], 1000, score)
        for text in ("আমি যদি কাল যাই", "তারপর ওনাকে", "আজ ওটা খুব", "আচ্ছা আমাদের একটা"):
            self.assertGreater(cue(text, .98)["wait_ms"], 2000)
        self.assertEqual(cue("আমি আজ বাড়িতে আছি", .98)["wait_ms"], 640)
        self.assertGreater(cue("এখানে আবার সমস্যা", .65)["wait_ms"], 2000)
        self.assertEqual(cue("please come tomorrow", .98)["wait_ms"], 720)
        self.assertEqual(cue("मुझे ठीक लगता है", .98)["wait_ms"], 720)

    @patch.dict(os.environ, SRAVAANI_BENGALI_PRECISION="1")
    def test_early_bengali_reading_is_private_until_confirmed(self):
        m = model(.98)
        read = Mock(return_value="আমি এখন ভালো আছি")
        type(m).bengali_precision = read
        s = TurnStream(m)
        s.candidates = lambda pcm, regions, final: [dict(text="আমি ভালো আছি", language="bn",
            alternate="আমি ভালো আছি", start=0., end=len(pcm)/RATE)] if regions else []
        partial = s.feed(audio(1500,-250))
        self.assertFalse(partial["committed"])
        self.assertIsNotNone(s.early_bengali)
        end = s.feed(audio(-500))
        self.assertEqual(end["turns"][0]["transcript"], "আমি এখন ভালো আছি")
        self.assertEqual(end["turns"][0]["endpoint_s"], 2.14)
        read.assert_called_once()
        self.assertIsNone(s.early_bengali)

    @patch.dict(os.environ, SRAVAANI_BENGALI_PRECISION="1")
    def test_bengali_resume_invalidates_prepared_output_and_guard_blocks_it(self):
        m = model(.99)
        read = Mock(side_effect=["ভুল শেষ", "এখন আমি বাড়িতে আছি"])
        type(m).bengali_precision = read
        s = TurnStream(m)
        s.candidates = lambda pcm, regions, final: [dict(text="আমি ভালো আছি", language="bn",
            alternate="আমি ভালো আছি", start=0., end=len(pcm)/RATE)] if regions else []
        s.feed(audio(1300,-300))
        s.early_bengali.result(timeout=2)
        self.assertFalse(s.feed(audio(600))["turns"])
        self.assertIsNone(s.early_bengali)
        result = s.feed(audio(-900))
        self.assertEqual(result["turns"][0]["transcript"], "এখন আমি বাড়িতে আছি")
        guard = Mock(identity=CallerIdentity(isolate_caller=False), during_playback=False)
        guard.decision.return_value = dict(accepted=False, status="other_speaker")
        guarded = TurnStream(m, speaker_guard=guard)
        guarded.candidates = s.candidates
        guarded.feed(audio(1500,-250))
        self.assertIsNone(guarded.early_bengali)
        self.assertFalse(guarded.feed(audio(-750))["turns"])
        self.assertEqual(read.call_count, 2)

    def test_bengali_question_and_emphasis(self):
        def timing(text, score):
            return SpeakingPace().policy([{"text": text}], 1450, [], 1000, score)
        self.assertEqual(timing("আপনি কখন আসবেন", .25)["wait_ms"], 800)
        self.assertGreater(timing("আপনি কখন আসবেন আর", .9)["wait_ms"], 2000)
        self.assertEqual(timing("ফুলগুলো বড় বড়", .85)["wait_ms"], 1000)
        self.assertEqual(timing("আমি এখন বাড়িতে যেতে চাই না কারণ কাজ আছে", .25)["wait_ms"], 1200)
        self.assertGreater(timing("আমার মনে হয়", .25)["wait_ms"], 2000)
        self.assertGreater(timing("আমি মানে মানে", .95)["wait_ms"], 2000)
        self.assertGreater(timing("I really want th", .96)["wait_ms"], 1500)
    def test_history_is_bounded_and_clear_endings_are_fast(self):
        fast, slow = SpeakingPace(), SpeakingPace()
        for _ in range(5):
            fast.learn(220, [180])
            slow.learn(90, [1800])
        def wait(history, text, score):
            return history.policy([dict(text=text)], 1000, [], 1000, score)["wait_ms"]
        self.assertGreater(wait(slow, "I need", .5), wait(fast, "I need", .5))
        self.assertEqual(wait(fast, "that works for me", .99), wait(slow, "that works for me", .99))
        self.assertLessEqual(wait(slow, "let me think", .99), 4000)
        self.assertEqual(pace_wpm(4, 2000), 120)
        for n, ms in ((1, 100), (5, 200), (20, 1000), (3, 0)):
            self.assertIsNone(pace_wpm(n, ms))

    def test_multilingual_hesitation_resumes_in_same_turn(self):
        for first, second, gap in (
                ("let me think", "let me think next Friday works", 3000),
                ("একটু ভাবি", "একটু ভাবি কাল সকালে যাব", 3000),
                ("एक मिनट", "एक मिनट कल सुबह आऊंगा", 3000),
                ("then then then", "then then then we can start", 2400),
                ("আমার", "আমার একটা প্রশ্ন আছে", 2000),
                ("मुझे", "मुझे एक टिकट चाहिए", 2000),
                ("I need to", "I need to book a visit", 2000)):
            for packet in (True, False):
                with self.subTest(first=first, packet=packet):
                    stream = TurnStream(model(.99))
                    phrases(stream, first, second)
                    data = audio(1100, -gap, 1400, -1100)
                    step = len(data) if packet else 5120
                    turns = []
                    for i in range(0, len(data), step):
                        turns.extend(stream.feed(data[i:i+step])["turns"])
                    self.assertEqual([t["transcript"] for t in turns], [second])

    def test_completion_cache_stop_and_metadata(self):
        m = model(.03)
        s = TurnStream(m)
        phrases(s, "we should probably", "we should probably leave")
        for data in (audio(1300, -200), audio(-800), audio(-700)):
            result = s.feed(data)
            self.assertFalse(result["committed"])
            self.assertFalse(result["turns"])
        self.assertEqual(result["live_pause"]["cue"], "likely_unfinished")
        m.completion_model.assert_called_once()
        turn, = s.feed(b"", final=True)["turns"]
        self.assertEqual(turn["reason"], "stop")
        self.assertIsNone(turn["pause_policy"])
        self.assertEqual(AsrEvents.endpoint_info(turn)["speech_wpm"], 138)
        self.assertIsNone(s.pause_policy)

    def test_fast_end_in_backlog_separates_two_finished_requests(self):
        s = TurnStream(model(.985))
        phrases(s, "the date works", "merged by mistake")
        result = s.feed(audio(1000, -800, 1000, -800))
        self.assertEqual([t["id"] for t in result["turns"]], [1, 2])
        self.assertEqual(result["turns"][0]["endpoint_s"], 1.72)
        self.assertEqual(AsrEvents.endpoint_info(result["turns"][0])["pause_policy"]["wait_ms"], 720)

    @patch.dict(os.environ, SRAVAANI_EN_FINAL="whisper")
    @patch("playback.final_reading.english_reading")
    def test_early_reading_commits_once_only_for_unchanged_audio(self, read):
        read.side_effect = lambda pcm, text: text + " please"
        s = TurnStream(model(.97))
        phrases(s, "open the door", "open the door tomorrow")
        start = s.feed(audio(1200, -360))
        self.assertFalse(start["committed"])
        self.assertIsNotNone(s.early_reading)
        end = s.feed(audio(-400))
        self.assertEqual(end["turns"][0]["transcript"], "open the door please")
        read.assert_called_once()
        self.assertEqual(len(read.call_args.args[0]), 1200*16+4000)
        self.assertIsNone(s.early_reading)

        s = TurnStream(model(.97))
        phrases(s, "open the door", "open the door tomorrow")
        s.feed(audio(1200, -360))
        s.early_reading.result(timeout=2)
        self.assertFalse(s.feed(audio(1000))["turns"])
        self.assertIsNone(s.early_reading)
        end = s.feed(audio(-1000))
        self.assertEqual([t["transcript"] for t in end["turns"]], ["open the door tomorrow please"])

    @patch.dict(os.environ, SRAVAANI_EN_FINAL="whisper")
    @patch("playback.final_reading.english_reading")
    def test_no_early_decoding_for_guarded_speech(self, read):
        guard = Mock(identity=CallerIdentity(isolate_caller=False), during_playback=False)
        guard.decision.return_value = dict(accepted=False, status="other_speaker")
        s = TurnStream(model(.97), speaker_guard=guard)
        phrases(s, "open the door", "open the door tomorrow")
        s.feed(audio(1200, -360))
        self.assertIsNone(s.early_reading)
        s.feed(audio(-1000))
        read.assert_not_called()

    @patch.dict(os.environ, SRAVAANI_EN_FINAL="whisper")
    @patch("playback.final_reading.english_reading")
    def test_verified_caller_can_prepare_but_never_publish_before_acceptance(self, read):
        read.side_effect = lambda pcm, text: text + " please"
        for accepted in (True, False):
            with self.subTest(accepted=accepted):
                read.reset_mock()
                guard = Mock(identity=CallerIdentity(isolate_caller=False), during_playback=False,
                             detect_changes=False, evidence=[object()])
                guard.suppress_preview.return_value = False
                guard.corroborated.return_value = True
                guard.interference.return_value = None
                guard.decision.return_value = dict(accepted=accepted, status="caller_match" if accepted else "overlap")
                s = TurnStream(model(.97), speaker_guard=guard, endpoint_context="faq")
                phrases(s, "open the door", "open the door tomorrow")
                s.feed(audio(1200, -200))
                self.assertIsNone(s.early_reading)  # Whisper needs 250 ms of real right context.
                draft = s.feed(audio(-120))
                self.assertFalse(draft["turns"] or draft["committed"] or draft["partial"])
                s.early_reading.result(timeout=2)
                end = s.feed(audio(-200))
                read.assert_called_once()
                self.assertEqual(len(read.call_args.args[0]), 1450 * 16)
                if accepted:
                    self.assertEqual(end["turns"][0]["transcript"], "open the door please")
                    self.assertEqual(end["turns"][0]["endpoint_s"], 1.65)
                else:
                    self.assertFalse(end["turns"] or end["committed"])
                    self.assertEqual(end["rejected_turns"][0]["speaker"]["status"], "overlap")

    @patch.dict(os.environ, SRAVAANI_EN_FINAL="whisper")
    @patch("playback.final_reading.english_reading")
    def test_skip_speculation_during_playback_enrollment_and_unconfirmed_voice(self, read):
        for playback, suppress, evidence, confirmed in (
                (True, False, [1], True), (False, True, [1], True),
                (False, False, [], True), (False, False, [1], False)):
            guard = Mock(identity=CallerIdentity(isolate_caller=False), during_playback=playback,
                         detect_changes=False, evidence=evidence)
            guard.suppress_preview.return_value = suppress
            guard.corroborated.return_value = confirmed
            s = TurnStream(model(.97), speaker_guard=guard, endpoint_context="faq")
            phrases(s, "open the door", "open the door tomorrow")
            s.feed(audio(1200, -320))
            self.assertIsNone(s.early_reading)
        read.assert_not_called()

    @patch.dict(os.environ, SRAVAANI_BENGALI_PRECISION="1")
    def test_long_bengali_wait_reuses_only_real_context(self):
        m = model(.10)
        read = Mock(return_value="আমি এখনও অপেক্ষা করছি")
        type(m).bengali_precision = read
        s = TurnStream(m, endpoint_context="faq")
        text = "আমি এখন অপেক্ষা করছি"
        s.candidates = lambda pcm, regions, final: [dict(text=text, language="bn", alternate=text,
                                                         start=0., end=len(pcm)/RATE)] if regions else []
        s.feed(audio(1500, -300))
        self.assertGreater(s.pause_samples, RATE)
        self.assertIsNone(s.early_bengali)
        wait_ms = s.pause_samples // 16
        # Real background samples distinguish the captured tail from zero padding.
        tail = np.full((wait_ms - 200) * 16, 3, dtype="<i2")
        m.speech_regions.side_effect = lambda pcm: [dict(start=0, end=1500*16)]
        s.feed(tail[300*16:].tobytes())
        s.early_bengali.result(timeout=2)
        end = s.feed(audio(-250))
        self.assertEqual(end["turns"][0]["transcript"], "আমি এখনও অপেক্ষা করছি")
        read.assert_called_once()
        samples = read.call_args.args[0]
        self.assertEqual(len(samples), (1500 + 800)*16)
        self.assertTrue(np.all(samples[-500*16:] == 3))

    @patch("playback.turn_routing.english_verifier_available", return_value=True)
    @patch("playback.turn_routing.verify_english", return_value="a coffee shop")
    def test_conflict_check_needs_same_window_at_commit(self, verify, available):
        for changed in (False, True):
            with self.subTest(changed=changed):
                verify.reset_mock()
                s = TurnStream(model(.96), endpoint_context="doctor")
                text = "কফি শপ"
                s.candidates = lambda pcm, regions, final: [dict(text=text, language="bn", alternate=text,
                                                                 start=0., end=len(pcm)/RATE)] if regions else []
                s.english_probe = Mock(return_value=False)
                result = s.feed(audio(1200, -600))
                self.assertFalse(result["turns"])
                s.early_verify[1].result(timeout=2)
                self.assertEqual(len(verify.call_args.args[0]), 1700*16)
                s.english_probe.return_value = changed
                result = s.feed(audio(-800))
                self.assertEqual(result["turns"][0]["transcript"], "a coffee shop")
                self.assertEqual(verify.call_count, 2 if changed else 1)
                self.assertIsNone(s.early_verify)

    def test_no_model_and_indefinite_silence(self):
        m = model(None)
        m.completion_model = None
        s = TurnStream(m)
        phrases(s, "let me think", "finished")
        result = s.feed(audio(1100, -4100))
        self.assertEqual(len(result["turns"]), 1)
        self.assertEqual(result["turns"][0]["reason"], "pause")
        self.assertFalse(s.feed(audio(-5000))["turns"])
        with self.assertRaises(ValueError):
            verified(b"invalid")

    @patch("playback.turn_routing.BLOCK_SAMPLES", 4 * RATE)
    def test_thinking_at_buffer_rollover(self):
        s = TurnStream(model(.98))
        phrases(s, "let me think", "finished")
        self.assertFalse(s.feed(audio(4000))["turns"])
        result = s.feed(audio(-2700))
        self.assertFalse(result["turns"])
        self.assertEqual(result["live_pause"]["cue"], "thinking")
        phrases(s, "tomorrow works", "finished")
        result = s.feed(audio(900), final=True)
        self.assertEqual([t["transcript"] for t in result["turns"]], ["let me think tomorrow works"])

    def test_rejected_audio_does_not_teach_pace_or_leak_a_draft(self):
        guard = Mock(identity=CallerIdentity(isolate_caller=False), during_playback=False)
        guard.decision.return_value = dict(accepted=False, status="other_speaker")
        m = model(.95)
        s = TurnStream(m, speaker_guard=guard)
        phrases(s, "the date works", "finished")
        self.assertNotIn("live_pause", s.feed(audio(1500, -350)))
        self.assertEqual(len(s.feed(audio(-900))["rejected_turns"]), 1)
        self.assertIsNone(s.pace.wpm)
        self.assertIs(s.pace, TurnStream(m, speaker_guard=guard).pace)
        self.assertIsNot(s.pace, TurnStream(m).pace)

    def test_worker_waits_for_continuation_before_returning_final_text(self):
        worker = WorkerStreams()
        m = model(.97)
        worker.feed(m, "stream", 0, b"", False, detect_language=False)
        s = worker.sessions["stream"]["stream"]
        phrases(s, "let me think", "let me think tomorrow works")
        partial = worker.feed(m, "stream", 1, audio(1200, -2600), False)
        self.assertNotIn("endpoint_result", partial)
        self.assertGreater(partial["samples_to_endpoint"], 0)
        final = worker.feed(m, "stream", 2, audio(1200, -1200), False)
        self.assertEqual(final["endpoint_result"]["text"], "let me think tomorrow works")
        self.assertEqual(len(final["endpoint_result"]["turns"]), 1)
        worker.discard("stream")
