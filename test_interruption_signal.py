"""Playback control tests with deterministic VAD and transcript evidence."""

from unittest import TestCase
from unittest.mock import Mock
import numpy as np

from playback.asr_events import AsrEvents
from playback.interruption import caller_speech
from playback.live_server import Engine
from playback.turn_routing import TurnStream
from playback.speech_check import interference_reason
from test_speaking_pace import audio, model, phrases
from voicebot_worker import WorkerStreams, verified_output


def guard_for(verified=True):
    guard = Mock(during_playback=True, detect_changes=False)
    guard.verified_interruption.return_value = verified
    guard.interference.return_value = None
    guard.decision.return_value = dict(
        accepted=verified,
        voice_match=verified,
        reference_ready=True,
        status="caller_match" if verified else "other_speaker",
    )
    return guard


def stream_for(text, guard):
    stream = TurnStream(model(0.98), speaker_guard=guard)
    phrases(stream, text, text)
    return stream


class InterruptionTests(TestCase):
    def test_no_command_needed_and_no_partial_content(self):
        for text in (
            "I want to change my appointment",
            "আমার কাল সময় হবে",
            "मुझे कल आना है",
            "please wait",
            "একটু থামুন",
            "रुकिए",
        ):
            guard = guard_for()
            stream = stream_for(text, guard)
            r = stream.feed(audio(1100))
            self.assertIs(type(r["interruption"]), int)
            self.assertEqual(r["interruption"], 1, text)
            self.assertTrue(r["verified_interruption"])
            self.assertFalse(r["partial"] or r["turns"] or r["committed"])
            self.assertEqual(stream.feed(audio(200))["interruption"], 0)
            guard.during_playback = False
            result = stream.feed(audio(-1500), final=True)
            (turn,) = result["turns"]
            self.assertEqual(turn["interruption"], 1)
            self.assertEqual(result["interruption"], 0)
            self.assertEqual(
                AsrEvents("test").metadata(turn, 1, 2800)["interruption"], 1
            )
            info = Engine().dialogue(
                "mic", 0, dict(text=text, route=turn, preview_only=True)
            )
            self.assertEqual(info["current_turn_asr"]["interruption"], 1)

    def test_backchannels_noise_and_noncaller(self):
        for text in ("হুম হ্যাঁ", "अच्छा जी", "um okay", "uh huh", "yes", "..."):
            self.assertEqual(
                stream_for(text, guard_for()).feed(audio(1200))["interruption"], 0
            )
        for reason in ("overlap", "background_noise", "non_speech"):
            g = guard_for()
            g.interference.return_value = reason
            stream = stream_for("please stop", g)
            self.assertEqual(stream.feed(audio(900))["interruption"], 0)
            self.assertEqual(
                stream.feed(audio(-1400), final=True)["turns"][0]["interruption"], 0
            )
        g = guard_for(False)
        r = stream_for("please wait", g).feed(audio(1000), final=True)
        self.assertEqual(r["rejected_turns"][0]["interruption"], 0)
        self.assertEqual(r["interruption"], 0)
        self.assertEqual(
            stream_for("please wait", guard_for()).feed(audio(-900))["interruption"], 0
        )
        self.assertFalse(caller_speech("new appointment", 300 * 16))
        self.assertTrue(caller_speech("wait", 300 * 16))
        click = np.zeros(8000, dtype=np.int16)
        click[3000] = 30000
        self.assertEqual(interference_reason(click), "non_speech")

    def test_adaptive_requires_echo_reference_and_rejects_overlap(self):
        from playback.speech_check import CallerIdentity, SpeakerGuard

        identity = CallerIdentity(isolate_caller=False)
        guard = SpeakerGuard(None, identity, during_playback=True)
        guard.turn = 1
        guard.gate = Mock(adaptive=True)
        guard.gate.matches_caller.return_value = True
        v = np.array([1.0, 0.0])
        identity.reference = identity.confirmation = v
        guard.evidence = [(v, 0.0, 0.9, 16000, 0.0, False)]
        self.assertFalse(guard.verified_interruption(1))
        guard.echo_controlled = True
        self.assertTrue(guard.verified_interruption(1))
        guard.evidence.append((v, 0.3, 0.9, 16000, 0.0, False))
        self.assertFalse(guard.verified_interruption(1))

    def test_final_only_and_reset(self):
        g = guard_for()
        s = stream_for("please change my booking", g)
        result = s.feed(audio(1100, -1800), final=True)
        self.assertEqual(result["turns"][0]["interruption"], 1)
        self.assertEqual(result["interruption"], 1)
        g.during_playback = False
        s = stream_for("please wait", g)
        self.assertEqual(s.feed(audio(900))["interruption"], 0)
        g.during_playback = True
        self.assertEqual(s.feed(audio(700))["interruption"], 0)
        self.assertEqual(
            stream_for("please wait", None).feed(audio(1000))["interruption"], 0
        )

    def test_worker_delivery_and_retry(self):
        class Stream(TurnStream):
            def __init__(self, m, *args, **kwargs):
                super().__init__(m, *args, **kwargs)
                phrases(self, "I need a different date", "I need a different date")

        m = model(0.98)
        type(m).stream_class = Stream
        worker = WorkerStreams()
        worker.strict = worker.adaptive = False
        worker.caller_guard = Mock(return_value=guard_for())
        for seq, pcm, final, playback in [
            (0, audio(1100), False, True),
            (1, audio(-1500), True, False),
        ]:

            def send():
                return worker.feed(
                    m,
                    "capture",
                    seq,
                    pcm,
                    final,
                    call="caller",
                    during_playback=playback,
                    detect_language=False,
                )

            result = send()
            self.assertEqual(result["interruption"], 1)
            self.assertEqual(result, send())
        self.assertEqual(result["turn_route"]["interruption"], 1)

    def test_rejected_adaptive_output_does_not_leak_a_stop(self):
        turn = dict(
            id=1,
            speaker={"accepted": False},
            last_speech_s=1,
            endpoint_s=2,
            reason="pause",
        )
        r = verified_output(
            dict(turns=[turn], committed=[], interruption=1, verified_interruption=True)
        )
        self.assertEqual(r["interruption"], 0)
        self.assertNotIn("verified_interruption", r)
