import unittest
from concurrent.futures import Future
from unittest.mock import Mock
import numpy as np
from playback.focus import OpeningBuffer


def vad(x):
    return [dict(start=0, end=len(x))]


def done(value):
    job = Future()
    job.set_result(value)
    return job


class BufferTests(unittest.TestCase):
    def test_retry_control_is_focus_only(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from run_live_test import build_page
        with TemporaryDirectory() as root:
            page = Path(root) / "player.html"
            for mode in ("off", "on"):
                with patch.dict("os.environ", SRAVAANI_CALLER_FOCUS=mode, SRAVAANI_ADAPTIVE_CALLER="on"):
                    build_page(page, 18281)
                html = page.read_text(encoding="utf8")
                self.assertEqual(html.count('id="focusRetry" hidden'), int(mode == "on"))
                self.assertEqual(html.count('id="focusReport" hidden'), int(mode == "on"))

    def test_exact_non_overlapping_crops_and_release(self):
        buf = OpeningBuffer()
        x = np.arange(50000, dtype=np.int16).tobytes()
        buf.append(x[:16000])
        self.assertFalse(buf.plan(vad, False))
        buf.append(x[16000:])
        self.assertTrue(buf.plan(vad, False))
        checks = Mock()
        checks.inspect_async.side_effect = [done(1), done(2)]
        self.assertTrue(buf.inspect(checks, False))
        self.assertEqual(b"".join(c.args[0] for c in checks.inspect_async.call_args_list), x[:96000])
        self.assertEqual(buf.results, [1, 2])
        buf.clear()
        self.assertFalse(buf.data)
        self.assertFalse(buf.results)

    def test_unexamined_tail_survives_worker_delay(self):
        buf = OpeningBuffer()
        buf.append(bytes(96000))
        buf.plan(vad, False)
        tail = b"ab"*8000
        buf.append(tail)
        self.assertEqual(buf.unexamined(), tail)

    def test_backlog_and_late_future(self):
        buf = OpeningBuffer()
        buf.append(bytes(96000))
        buf.plan(vad, False)
        job = Future()
        checks = Mock()
        checks.inspect_async.return_value = job
        self.assertFalse(buf.inspect(checks, False))
        with self.assertRaises(ValueError):
            buf.append(bytes(224000))
        buf.clear()
        self.assertTrue(job.cancelled())

    def test_defer_short_opening_until_second_crop(self):
        buf = OpeningBuffer()
        buf.append(bytes(48000))
        first = dict(start=0, end=16000)
        self.assertFalse(buf.plan(lambda _: [first], False))
        buf.append(bytes(48000))
        self.assertTrue(buf.plan(lambda _: [first, dict(start=26000, end=46000)], True))
        self.assertEqual(buf.ranges, [(0, 16000), (26000, 46000)])

    def test_no_bridging_handoff(self):
        buf = OpeningBuffer()
        buf.append(bytes(96000))
        with self.assertRaises(ValueError):
            buf.plan(lambda _: [dict(start=0, end=10000), dict(start=20000, end=48000)], True)


class FocusTests(unittest.TestCase):
    def gate(self):
        from playback.speech_check import CallerIdentity
        from playback.focus import FocusGate
        from unittest.mock import patch
        with patch.dict("os.environ", SRAVAANI_CALLER_FUSION="wideband"):
            gate = FocusGate(Mock(identity=CallerIdentity(isolate_caller=False), during_playback=False,
                                  isolation_status="off", turn=1))
            gate.check_track = Mock()
            return gate

    def probe(self, similarity=1., overlap=0.):
        from test_caller_fusion import sample
        from playback.speech_check import ProbeActivity
        return (sample(similarity, similarity, telephone=False), overlap, .9, 0., False,
                ProbeActivity(((100, 23000),), ()))

    def test_first_sample_released_once_never_self_authorizes(self):
        gate = self.gate()
        gate.guard.checks.inspect_async.side_effect = [done(self.probe()), done(self.probe(.55))]
        audio = np.full(48000, 333, "<i2").tobytes()
        self.assertEqual(gate.feed(audio[:48000], vad, 1, False), b"")
        self.assertEqual(gate.feed(audio[48000:], vad, 1, True), audio)
        self.assertEqual(gate.cursor, 48000)
        result = gate.decision([item[2] for item in gate.matches], True)
        self.assertTrue(result["accepted"])
        self.assertFalse(result["voice_match"])
        self.assertEqual(result["model_scores"], [])
        self.assertIsNone(gate.capture)

    def test_disagreeing_or_mixed_opening_stays_private(self):
        for probe in (self.probe(.01), self.probe(.9, .25)):
            gate = self.gate()
            gate.guard.checks.inspect_async.side_effect = [
                done(self.probe()), done(probe), done(self.probe()), done(self.probe(.01))]
            audio = np.full(48000, 333, "<i2").tobytes()
            self.assertEqual(gate.feed(audio, vad, 1, True), bytes(len(audio)))
            self.assertIsNone(gate.guard.identity.reference)
            self.assertEqual(gate.focus_error, "unclear")
            self.assertEqual(gate.feed(audio, vad, 2, True), bytes(len(audio)))
            self.assertFalse(gate.matches)

    def test_retry_packet_owner_sequence_and_replay(self):
        from playback.live_server import Engine, ClientError
        from time import monotonic
        engine = Engine()
        engine.owner = "caller"
        engine.touched = monotonic()
        g = self.gate()
        g.focus_error = "unclear"
        g.capture = None
        engine.stream = Mock()
        engine.stream.speaker_guard.gate = g
        engine.stream.feed.return_value = {}
        def packet(owner="caller", seq=0, playback=False):
            return engine.request("audio", owner, seq, bytes(3200), "auto",
                                  retry_opening=True, during_playback=playback)
        for kwargs in [dict(owner="other"), dict(seq=1), dict(playback=True)]:
            with self.assertRaises(ClientError):
                packet(**kwargs)
        self.assertIsNone(g.capture)
        self.assertEqual(packet(), {})
        self.assertIsNotNone(g.capture)
        self.assertEqual(packet(), {})
        engine.stream.feed.assert_called_once()
        with self.assertRaises(ClientError):
            packet(seq=1)

    def test_retry_requires_explicit_selection_and_fresh_checks(self):
        g = self.gate()
        self.assertFalse(g.retry_opening())
        x = np.full(48000, 321, "<i2").tobytes()
        g.guard.checks.inspect_async.side_effect = [done(self.probe(s)) for s in (1, .01, 1, .8)]
        self.assertEqual(g.feed(x, vad, 1, False), bytes(len(x)))
        self.assertEqual(g.feed(x, vad, 1, False), bytes(len(x)))
        self.assertTrue(g.retry_opening())
        self.assertEqual(g.feed(x, vad, 1, True), x)
        self.assertEqual(g.matches[0][0], 96000)
        self.assertEqual(g.check_track.call_count, 2)
        self.assertFalse(g.retry_opening())
        self.assertEqual(g.timing()["opening_failures"], 1)

    def test_silent_lead_in_preserves_clock_and_first_sample(self):
        gate = self.gate()
        gate.guard.checks.inspect_async.side_effect = [done(self.probe()), done(self.probe(.6))]
        x = bytes(64000)
        y = gate.feed(x, lambda _: [], 1, False)
        speech = np.full(48000, 777, "<i2").tobytes()
        tail = gate.feed(speech, lambda pcm: [dict(start=8000, end=len(pcm))], 1, True)
        self.assertEqual(y+tail, x+speech)
        self.assertEqual(gate.cursor, 80000)
        self.assertEqual(gate.matches[-1][1], 80000)

    def test_one_anchor_cannot_rescue_bystander_caption(self):
        gate = self.gate()
        gate.guard.identity.reference = self.probe()[0]
        gate.guard.identity.confirmation = self.probe(.01)[0]
        self.assertFalse(gate.evaluate(self.probe()[0], 4000, True, .99)[0])

    def test_paused_first_word_masks_gap_and_blocks_handoff(self):
        x = np.full(48000, 456, "<i2").tobytes()
        def paused(_):
            return [dict(start=0, end=16000), dict(start=26000, end=48000)]
        for second, allowed in [(self.probe(.8), True), (self.probe(.30), False),
                                (self.probe(.01), False), (self.probe(.8, .3), False)]:
            g = self.gate()
            g.guard.checks.inspect_async.side_effect = [done(self.probe()), done(second)]
            out = g.feed(x, paused, 1, True)
            self.assertEqual(out, x[:32000]+bytes(20000)+x[52000:] if allowed else bytes(len(x)))
            self.assertEqual(g.cursor, 48000)
            self.assertEqual(g.passed_samples, 38000 if allowed else 0)

    def test_brief_overlap_cannot_ride_on_clean_mean(self):
        from playback.speech_check import ProbeActivity
        gate = self.gate()
        activity = ProbeActivity(((0, 15000),), ((15000, 16000),))
        self.assertFalse(gate.clean(.04, .95, (0., False, activity)))

    def test_live_veto_after_four_seconds(self):
        gate = self.gate()
        job = Future()
        gate.guard.checks.inspect_async.side_effect = [job, done(self.probe(.8))]
        gate.check_track.side_effect = ValueError("ambiguous")
        packet = np.full(16000, 333, "<i2").tobytes()
        self.assertEqual(gate.feed(packet*3, vad, 1, False), b"")
        self.assertEqual(gate.feed(packet, vad, 1, False), b"")
        self.assertEqual(gate.timing()["buffered_ms"], 4000)
        job.set_result(self.probe())
        self.assertEqual(gate.feed(packet[:9600], vad, 1, False), bytes(137600))
        self.assertEqual(gate.focus_error, "unclear")
        self.assertEqual(gate.timing()["last_opening_failure"]["stage"], "speaker_track")
        self.assertEqual(gate.timing()["last_opening_failure"]["buffered_ms"], 4300)
        self.assertFalse(gate.matches)

    def test_whole_track_veto_precedes_any_release(self):
        gate = self.gate()
        gate.check_track.side_effect = ValueError("two voices")
        gate.guard.checks.inspect_async.side_effect = [done(self.probe()), done(self.probe(.8))]
        x = np.full(48000, 321, "<i2").tobytes()
        self.assertEqual(gate.feed(x, vad, 1, True), bytes(len(x)))
        self.assertFalse(gate.matches)
        self.assertIsNone(gate.guard.identity.reference)
        self.assertEqual(gate.timing()["focus_error"], "unclear")

    def test_single_track_ordinary_agreement_never_confirms(self):
        gate = self.gate()
        gate.guard.checks.inspect_async.side_effect = [done(self.probe()), done(self.probe(.30))]
        x = np.full(48000, 321, "<i2").tobytes()
        self.assertEqual(gate.feed(x, vad, 1, True), x)
        result = gate.decision([m[2] for m in gate.matches], True)
        self.assertTrue(result["accepted"])
        self.assertFalse(result["reference_ready"])
        self.assertFalse(result["voice_match"])
        self.assertIsNone(gate.guard.identity.reference)
