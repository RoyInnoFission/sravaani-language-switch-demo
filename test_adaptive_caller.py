from concurrent.futures import Future
from pathlib import Path
from time import monotonic
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from playback.live_server import ClientError, Engine
from playback.render_echo import RenderEcho
from playback.speaker_tracks import EMPTY, track
from playback.speech_check import CallerIdentity, SpeakerGuard
from run_live_test import build_page
from test_caller_fusion import sample
from voicebot_worker import verified_output, WorkerStreams


@patch.dict(os.environ, SRAVAANI_ADAPTIVE_CALLER="on", SRAVAANI_TARGET_ONLY="off",
            SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_SEGMENT_GATE="on",
            SRAVAANI_FIRST_REPLY="on", SRAVAANI_CALLER_FUSION="wideband")
class AdaptiveTests(unittest.TestCase):
    def guard(self):
        return SpeakerGuard(Mock(), CallerIdentity(isolate_caller=False))

    def decide(self, guard, turn, voice):
        guard.turn = turn
        return guard.gate.decision([(voice, 0., .95, 16000, 0., False)], True)

    def test_long_session_corroborates_independent_weak_matches(self):
        g = self.guard()
        g.gate.opening = False
        weak = sample(.30, .30, telephone=False)
        third = sample(.31, .31, telephone=False)
        self.assertFalse(self.decide(g, 1, sample(1, 1, telephone=False))["voice_match"])
        self.assertFalse(self.decide(g, 2, weak)["voice_match"])
        self.assertFalse(self.decide(g, 2, third)["voice_match"])
        self.assertTrue(self.decide(g, 3, third)["voice_match"])
        for turn in range(4, 13):
            self.assertTrue(self.decide(g, turn, weak)["voice_match"])
        self.assertFalse(self.decide(g, 13, sample(.01, .01, axis=2, telephone=False))["accepted"])

    def test_supplementary_match_alone_can_only_caption(self):
        g = self.guard()
        g.gate.opening = False
        first = sample(1, 1, telephone=False)
        self.decide(g, 1, first)
        self.decide(g, 2, sample(.30, .30, telephone=False))
        for turn in range(3, 8):
            result = self.decide(g, turn, sample(.17, .17, telephone=False))
            self.assertTrue(result["accepted"])
            self.assertFalse(result["voice_match"])
            self.assertIsNone(g.identity.reference)
            self.assertIs(g.identity.provisional, first)
        self.assertFalse(self.decide(g, 8, sample(.02, .02, axis=2, telephone=False))["accepted"])

    def test_long_opening_grows_profile_without_self_confirmation(self):
        g = self.guard()
        g.turn = 1
        first = sample(1, 1, telephone=False)
        same = sample(.42, .45, telephone=False)
        other = sample(.01, .02, axis=2, telephone=False)
        jobs = []
        for voice, overlap in [(first, 0.), (same, 0.), (other, 0.), (same, .3)]:
            job = Future()
            job.set_result((voice, overlap, .95, 0., False, None))
            jobs.append(job)
        g.checks.inspect_async.side_effect = jobs
        pcm = np.repeat(np.arange(4, dtype="<i2"), 24000)
        for end in range(24000, len(pcm)+1, 24000):
            g.gate.observe_opening(pcm[:end], [dict(start=0, end=end)], 0)
        self.assertTrue(g.gate.finish_opening(True)["accepted"])
        self.assertEqual([c.args[0] for c in g.checks.inspect_async.call_args_list],
                         [part.tobytes() for part in np.split(pcm, 4)])
        self.assertIs(g.identity.provisional, first)
        self.assertEqual(list(g.gate.opening_examples), [same])
        self.assertIsNone(g.identity.reference)
        weak = sample(.20, .24, telephone=False)
        self.assertFalse(g.gate.supports(first, weak, 16000))
        self.assertTrue(g.gate.evaluate(weak, 16000, True, .95)[0])
        result = self.decide(g, 2, weak)
        self.assertTrue(result["accepted"])
        self.assertFalse(result["voice_match"])
        self.assertEqual(result["model_scores"], [dict(ecapa=.2, wespeaker=.24, combined=.224)])
        self.assertFalse(self.decide(g, 3, other)["accepted"])
        self.assertTrue(self.decide(g, 4, same)["voice_match"])
        self.assertIs(g.identity.reference, first)

    def test_extra_probe_does_not_delay_opening_or_replace_reference(self):
        g = self.guard()
        first = g.identity.provisional = sample(1, 1, telephone=False)
        job = Future()
        g.gate.extra_job = (job, first, 24000)
        result = g.gate.finish_opening(True)
        self.assertTrue(result["accepted"])
        self.assertFalse(result["voice_match"])
        self.assertFalse(job.done())
        g.identity.provisional = None
        job.set_result((first, 0., .99, 0., False, None))
        g.gate.collect_extra()
        self.assertFalse(g.gate.opening_examples)

    def test_filtered_voice_has_separate_diagnostics(self):
        g = self.guard()
        g.gate.opening = False
        self.decide(g, 1, sample(1, 1, telephone=False))
        job = Future()
        job.set_result((sample(.03, .08, telephone=False), 0., .95, 0., False, None))
        g.checks.inspect_async.return_value = job
        pcm = np.ones(16000, dtype="<i2")
        out = g.gate.feed(pcm.tobytes(), lambda x: [dict(start=0, end=len(x))], 2, True)
        self.assertEqual(out, bytes(pcm.nbytes))
        self.assertEqual(g.gate.latest_comparison, dict(ecapa=.03, wespeaker=.08, combined=.06,
                                                       kept=False, end_ms=1000))

    def test_first_quarter_second_can_anchor_without_waiting(self):
        g = self.guard()
        voice = sample(1, 1, telephone=False)
        job = Future()
        job.set_result((voice, 0., .95, 0., False, None))
        g.checks.inspect_async.return_value = job
        pcm = np.ones(4000, dtype="<i2")
        g.turn = 1
        g.gate.observe_opening(pcm, [dict(start=0, end=len(pcm))], 0, final=True)
        self.assertTrue(g.gate.finish_opening(True)["accepted"])
        self.assertIs(g.identity.provisional, voice)
        self.assertTrue(g.gate.evaluate(voice, 4000, True, .95)[0])
        self.assertFalse(self.decide(g, 2, voice)["voice_match"])
        self.assertTrue(self.decide(g, 3, voice)["voice_match"])

    def test_return_after_crowd_and_continuous_caller_learning(self):
        g = self.guard()
        g.gate.opening = False
        first = g.identity.reference = sample(1, 1, telephone=False)
        second = g.identity.confirmation = sample(.45, .45, axis=2, telephone=False)
        learned = sample(.81, .81, telephone=False)
        phrase = sample(.30, .30, telephone=False)
        self.assertFalse(g.gate.evaluate(phrase, 16000, True, .95)[0])
        for turn in range(3, 12):
            self.assertTrue(self.decide(g, turn, learned)["voice_match"])
        self.assertEqual(len(g.gate.voice_examples), 6)
        for _ in range(12):
            self.assertFalse(g.gate.evaluate(sample(.01, .01, axis=3, telephone=False),
                                             16000, True, .95)[0])
            g.gate.cursor += 16000
        returning = sample(.49, .49, axis=2, telephone=False)
        returning.original[2] *= -1
        returning.joint[2] *= -1
        returning.joint[194] *= -1
        for turn, vector, reason in [(12, phrase, "profile_match"),
                                     (13, returning, "opening_match")]:
            self.assertEqual(g.gate.evaluate(vector, 16000, True, .95), (True, reason))
            result = self.decide(g, turn, vector)
            self.assertTrue(result["accepted"])
            self.assertFalse(result["voice_match"])
            self.assertEqual(g.gate.voice_examples[-1][0], 11)
        self.assertIs(g.identity.reference, first)
        self.assertIs(g.identity.confirmation, second)
        self.assertFalse(g.gate.evaluate(first, 16000, False, .95)[0])
        self.assertTrue(self.decide(g, 14, first)["voice_match"])

    def test_third_reply_survives_weak_second_anchor_without_permission(self):
        g = self.guard()
        g.gate.opening = False
        self.decide(g, 1, sample(1, 1, telephone=False))
        second = sample(.4, .4, axis=2, telephone=False)
        self.assertTrue(self.decide(g, 2, second)["voice_match"])
        phrase = sample(.19, .43, telephone=False)
        self.assertFalse(g.gate.matches_caller(phrase, 16000))
        self.assertEqual(g.gate.evaluate(phrase, 16000, True, .9), (True, "pooled_match"))
        result = self.decide(g, 3, phrase)
        self.assertTrue(result["accepted"])
        self.assertFalse(result["voice_match"])
        self.assertFalse(g.gate.voice_examples)
        self.assertIs(g.identity.confirmation, second)
        self.assertFalse(g.gate.evaluate(phrase, 16000, False, .9)[0])
        self.assertFalse(g.gate.evaluate(sample(.05, .05, axis=3, telephone=False),
                                         16000, True, .9)[0])
        self.assertTrue(self.decide(g, 4, second)["voice_match"])

    def test_competing_voice_memory_is_bounded_and_never_replaces_caller(self):
        g = self.guard()
        g.gate.opening = False
        caller = g.identity.reference = g.identity.confirmation = sample(1, 1, telephone=False)
        neighbor = sample(.02, .02, telephone=False)
        borderline = sample(.29, .29, telephone=False)
        for _ in range(30):
            self.assertFalse(g.gate.evaluate(neighbor, 16000, True, .95)[0])
            g.gate.cursor += 16000
        self.assertEqual(len(g.gate.other_examples), 24)
        g.gate.cursor += 8000
        self.assertEqual(g.gate.evaluate(borderline, 16000, True, .95), (False, "competing_voice"))
        self.assertTrue(g.gate.evaluate(caller, 16000, True, .95)[0])
        self.assertIs(g.identity.reference, caller)
        g.gate.cursor += 31*16000
        self.assertTrue(g.gate.evaluate(borderline, 16000, True, .95)[0])
        self.assertFalse(g.gate.other_examples)

    def test_overlap_and_playback_do_not_create_competing_voices(self):
        g = self.guard()
        g.identity.reference = g.identity.confirmation = sample(1, 1, telephone=False)
        neighbor = sample(.02, .02, telephone=False)
        self.assertFalse(g.gate.evaluate(neighbor, 16000, False, .95)[0])
        g.during_playback = True
        self.assertFalse(g.gate.evaluate(neighbor, 16000, True, .95)[0])
        self.assertFalse(g.gate.other_examples)

    def test_confirmation_reuses_only_matching_audio(self):
        g = self.guard()
        g.gate.opening = False
        voice = sample(1, 1, telephone=False)
        self.decide(g, 1, voice)
        e = (voice, 0., .95, 16000, 0., False)
        pcm = np.ones(16000, "<i2")
        g.gate.stage_clip(e, pcm)
        g.turn = 2
        with patch.object(g.gate, "note_clean") as note:
            self.assertTrue(g.gate.decision([e], True)["voice_match"])
            note.assert_called_once()
            np.testing.assert_array_equal(note.call_args.args[1], pcm)
        self.assertFalse(g.gate.pending_clips)

    def test_solo_remainder_masks_competing_samples(self):
        from playback.speech_check import ProbeActivity
        g = self.guard()
        g.gate.opening = False
        v = g.identity.reference = g.identity.confirmation = sample(1, 1, telephone=False)
        source = (v, .4, .95, .4, False, ProbeActivity(((8000, 20000),), ((0, 8000),)))
        job = Future()
        job.set_result(source)
        g.checks.inspect_async.return_value = job
        pcm = np.full(20000, 100, "<i2")
        clean = (v, 0., .95, 0., False, ProbeActivity(((0, 12000),), ()))
        with patch("playback.target_speaker.bounded", return_value=clean) as check:
            out = g.gate.feed(pcm.tobytes(), lambda x: [dict(start=0, end=len(x))], 1, True)
            self.assertEqual(check.call_args.args[2], pcm[8000:].tobytes())
        self.assertEqual(out, bytes(16000)+pcm[8000:].tobytes())
        self.assertEqual(g.gate.matches[0][:2], (8000, 20000))
        with patch("playback.target_speaker.bounded", return_value=source):
            self.assertIsNone(g.gate.solo_remainder(pcm, source))

    def test_one_dominant_output_is_not_three_speakers(self):
        from playback.separate import isolate
        checks = Mock()
        pcm = np.tile(np.array([3000, -3000], "<i2"), 8000)
        with patch("playback.separate.separator") as model:
            model.return_value.split.return_value = np.stack([pcm, pcm//25, pcm//50])
            self.assertIsNone(isolate(checks, pcm, ()))
        checks.inspect_guard.assert_not_called()

    def test_independent_example_must_favor_same_output(self):
        from playback.separate import corroborated
        anchors = [[.15, .31], [.12, .14], [.08, .12]]
        self.assertEqual(corroborated(anchors, [[.4], [.2], [.1]]), 0)
        self.assertIsNone(corroborated(anchors, [[.4], [.39], [.1]]))
        self.assertIsNone(corroborated(anchors, [[.1], [.4], [.1]]))
        self.assertIsNone(corroborated(anchors, [[.24], [.11], [.12]]))
        self.assertIsNone(corroborated(anchors, [[.4], [np.nan], [.1]]))

    @patch.dict(os.environ, SRAVAANI_SEPFORMER="on")
    def test_timeout_does_not_retry_mixture_through_second_separator(self):
        g = self.guard()
        g.gate.opening = False
        v = g.identity.reference = g.identity.confirmation = sample(1, 1, telephone=False)
        job = Future()
        job.set_result((v, .9, 1., .7, False, None))
        g.checks.inspect_async.return_value = job
        source = np.ones(24000, "<i2")
        with patch("playback.target_speaker.bounded", side_effect=TimeoutError), patch.object(g.gate, "recover") as retry:
            out = g.gate.feed(source.tobytes(), lambda x: [dict(start=0, end=len(x))], 3, True)
            retry.assert_not_called()
        self.assertEqual(out, bytes(source.nbytes))
        self.assertFalse(g.gate.matches)

    def test_separation_needs_two_anchors_and_unique_winner(self):
        from playback.separate import select
        self.assertEqual(select([[.1, .1], [.35, .38], [.13, .12]]), 1)
        self.assertIsNone(select([[.1, .1], [.5, .1], [.12, .1]]))
        self.assertIsNone(select([[.3, .31], [.32, .3], [.1, .1]]))
        self.assertIsNone(select([[.3, .31], [.1, np.nan], [.1, .1]]))

    @patch.dict(os.environ, SRAVAANI_SEPFORMER="on")
    def test_separated_audio_only_reaches_local_caption(self):
        from playback.speech_check import ProbeActivity
        g = self.guard()
        g.gate.opening = False
        g.turn = 3
        v = g.identity.reference = g.identity.confirmation = sample(1, 1, telephone=False)
        job = Future()
        job.set_result((v, .8, .95, .7, False, ProbeActivity((), ((0, 16000),))))
        g.checks.inspect_async.return_value = job
        source = np.full(16000, 100, "<i2")
        g.gate.attribution = Mock()
        part = np.full_like(source, 40)
        probe = (v, 0., .95, 0., False, ProbeActivity(((0, 16000),), ()))
        with patch("playback.target_speaker.bounded", return_value=(part, probe)):
            out = g.gate.feed(source.tobytes(), lambda x: [dict(start=0, end=len(x))], 3, True)
        self.assertEqual(out, part.tobytes())
        attribution = g.gate.attribution
        attribution.resolve.assert_any_call(0, len(source), False)
        self.assertEqual(attribution.recognize.call_args.args, (0, part.tobytes()))
        result = g.gate.decision([g.gate.matches[0][2]], True)
        self.assertEqual(result["status"], "separated_caption")
        self.assertTrue(result["accepted"])
        self.assertFalse(result["voice_match"])
        self.assertFalse(g.gate.voice_examples)
        g.during_playback = True
        self.assertIsNone(g.gate.separate_overlap(source, job.result()))

    def test_confirmed_short_word_still_requires_both_anchors(self):
        g = self.guard()
        a = sample(1, 1, telephone=False)
        g.identity.reference = g.identity.confirmation = a
        g.gate.opening = False
        word = np.full(4000, 100, "<i2")
        def inspect(data, **kw):
            self.assertEqual(data, word.tobytes())
            job = Future()
            job.set_result((a, 0., .95, 0., False, None))
            return job
        g.checks.inspect_async.side_effect = inspect
        out = g.gate.feed(word.tobytes(), lambda x: [dict(start=0, end=len(x))], 1, True)
        self.assertEqual(out, word.tobytes())
        g.identity.confirmation = sample(.02, .02, telephone=False)
        self.assertFalse(g.gate.matches_caller(a, len(word)))
        self.assertFalse(g.gate.evaluate(a, len(word), False, .95)[0])

    def test_vad_context_does_not_grant_speaker_permission(self):
        g = self.guard()
        g.identity.reference = g.identity.confirmation = sample(1, 1, telephone=False)
        g.gate.opening = False
        g.gate.vad_tail = np.ones(8192, "<i2")
        packet = np.full(6400, 200, "<i2")
        job = Future()
        job.set_result((sample(.02, .02, telephone=False), 0., .95, 0., False, None))
        g.checks.inspect_async.return_value = job
        def vad(x):
            return [dict(start=0, end=len(x))] if len(x) > len(packet) else []
        out = g.gate.feed(packet.tobytes(), vad, 1, True)
        self.assertEqual(out, bytes(len(packet)*2))
        self.assertEqual(g.checks.inspect_async.call_args.args[0], packet.tobytes())
        self.assertEqual(g.gate.omissions(1600, 4800), [dict(start_ms=100, end_ms=300, reason="other")])
        self.assertEqual(g.gate.omissions(6400, 8000), [])

    def test_neighbor_pause_longer_than_200_ms_does_not_reset_voice(self):
        g = self.guard()
        g.identity.reference = g.identity.confirmation = sample(1, 1, telephone=False)
        neighbor = sample(.19, .19, telephone=False)
        self.assertFalse(g.gate.evaluate(neighbor, 24000, True, 1.)[0])
        g.gate.cursor = 24000 + 228*16
        self.assertFalse(g.gate.evaluate(sample(.34, .34, telephone=False), 24000, True, 1.)[0])
        self.assertTrue(g.gate.evaluate(sample(.6, .6, axis=2, telephone=False), 16000, True, 1.)[0])

    def test_nearby_mismatch_veto_expires_at_a_pause(self):
        g = self.guard()
        g.identity.reference = g.identity.confirmation = sample(1, 1, telephone=False)
        other = sample(.1, .1, telephone=False)
        middle = sample(.35, .35, telephone=False)
        self.assertFalse(g.gate.evaluate(other, 16000, True, 1.)[0])
        g.gate.cursor = 16000
        self.assertFalse(g.gate.evaluate(middle, 16000, True, 1.)[0])
        g.gate.cursor += 16000
        self.assertTrue(g.gate.evaluate(middle, 16000, True, 1.)[0])

    def test_short_tail_at_known_pause_is_not_stranded(self):
        g = self.guard()
        g.identity.reference = sample(1, 1, telephone=False)
        self.assertEqual(g.gate.span_limit(26000, True), 26000)
        self.assertEqual(g.gate.span_limit(26000, False), 24000)

    def test_first_word_without_setup_or_reply_permission(self):
        with tempfile.TemporaryDirectory() as directory:
            page = Path(directory)/"player.html"
            build_page(page, 18271)
            html = page.read_text("utf8")
            self.assertIn('data-adaptive="on"', html)
            self.assertNotIn('data-target-only="on"', html)
        g = self.guard()
        g.checks.inspect_async.return_value = Future()
        data = np.full(16000, 23, dtype="<i2")
        self.assertEqual(g.gate.feed(data.tobytes(), None, 1, False), data.tobytes())
        g.observe(1, data, [{"start": 0, "end": 12000}], 0)
        result = g.decision(1)
        self.assertTrue(result["accepted"])
        self.assertFalse(result["voice_match"])
        engine = Engine()
        turn = dict(transcript="hello", speaker=result)
        engine.authorize(turn)
        self.assertNotIn("receipt", turn)
        with self.assertRaises(ClientError):
            engine.dialogue("a", 0, dict(text="hello", route=turn))

    def test_independent_evidence_and_empty_decode(self):
        g = self.guard()
        a = sample(1, 1, telephone=False)
        e = (a, 0., .9, 16000, 0., False)
        g.turn = 1
        self.assertFalse(g.gate.decision([e], True)["voice_match"])
        self.assertFalse(g.gate.decision([e], True)["reference_ready"])
        g.turn += 1
        result = g.gate.decision([e], False)
        self.assertTrue(result["reference_ready"])
        self.assertFalse(result["accepted"])
        self.assertTrue(g.gate.decision([e], True)["voice_match"])
        other = sample(.02, .01, telephone=False)
        self.assertFalse(g.gate.decision([e, (other, *e[1:])], True)["accepted"])

    def test_late_completion_and_wrong_time_range(self):
        g = self.guard()
        a = sample(1, 1, telephone=False)
        f = Future()
        f.set_result((a, 0., 1., 0., False, None))
        f.finished_at = 100.
        g.gate.first_job = (f, 0., 12000, 1, 12000)
        g.gate.collect_opening()
        self.assertIsNone(g.identity.provisional)
        g.gate.matches.append((10, 100, (a, 0., 1., 90), False))
        g.gate.observe(100, [dict(start=0, end=80)])
        self.assertEqual(g.evidence, [])

    def test_unverified_output_cannot_be_retried_as_raw_text(self):
        turn = dict(id=1, speaker=dict(accepted=True, voice_match=False), reason="pause",
                    last_speech_s=1., endpoint_s=1.5, transcript="hello")
        r = verified_output(dict(turns=[turn], committed=[dict(text="hello")],
                                 partial=["hello"], live_route={"text": "hello"}, verified_interruption=True))
        self.assertNotIn("hello", str(r))
        self.assertFalse(r.get("verified_interruption"))
        self.assertFalse(r["rejected_turns"][0]["speaker"]["accepted"])
        with self.assertRaises(ValueError):
            WorkerStreams().feed(None, "s", 0, b"", True)

    def test_new_stream_collects_previous_turn_without_self_confirmation(self):
        g = self.guard()
        job = Future()
        g.gate.first_job = (job, monotonic(), 16000, 1, 16000)
        g.gate.finish_opening(True)
        following = SpeakerGuard(Mock(), g.identity)
        a = sample(1, 1, telephone=False)
        job.set_result((a, 0., .95, 0., False, None))
        following.gate.collect_opening()
        self.assertEqual(g.identity.provisional_turn, (g.gate.session, 1))
        following.turn = 1
        result = following.gate.decision([(a, 0., .9, 16000, 0., False)], True)
        self.assertTrue(result["voice_match"])

    def test_no_playback_enrollment_and_no_extraction_fallback(self):
        g = self.guard()
        g.during_playback = True
        self.assertEqual(g.gate.feed(bytes([10])*16000, None, 1, False), bytes(16000))
        self.assertIsNone(g.identity.provisional)
        g.during_playback = False
        failed = Future()
        failed.set_exception(ValueError("failed"))
        g.identity.extraction = failed
        self.assertIsNone(g.gate.recover(np.ones(16000, "<i2"), None))
        self.assertEqual(g.isolation_status, "unavailable")

    def test_gateway_forwards_verified_result_only(self):
        item = dict(id=2, speaker=dict(accepted=True, reference_ready=True, voice_match=True))
        r = verified_output(dict(turns=[item], committed=[dict(text="yes")], partial=["draft"]))
        self.assertEqual(r["committed"], [dict(text="yes")])
        self.assertEqual(r["partial"], [])

    def test_delayed_echo_and_double_talk(self):
        rng = np.random.default_rng(23)
        agent = rng.integers(-4000, 4000, 4096, dtype=np.int16)
        echo = np.r_[np.zeros(300, dtype=np.int16), agent[:-300]]
        caller = rng.integers(-2000, 2000, 4096, dtype=np.int16)
        self.assertEqual(RenderEcho().cancel(echo.tobytes(), agent.tobytes()), bytes(8192))
        cleaned = RenderEcho().cancel((caller+echo).tobytes(), agent.tobytes())
        self.assertGreater(np.corrcoef(np.frombuffer(cleaned, "<i2"), caller)[0, 1], .99)

    def test_tracking_cache_is_not_current_audio(self):
        probs = np.array([[1,0], [1,0], [0,1], [1,0], [0,1]], float)
        anchors = np.zeros((1, 2, 512))
        with patch("playback.speaker_tracks.step", return_value=(probs, anchors)):
            mask, _, _ = track(np.zeros(2560), anchors, anchors[:, :1])
            self.assertTrue(mask[:1280].all())
            self.assertFalse(mask[1280:].any())
            with self.assertRaises(ValueError):
                track(np.zeros(8000), anchors, EMPTY)
