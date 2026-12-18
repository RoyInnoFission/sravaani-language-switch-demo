from concurrent.futures import Future
from threading import Event
import time
import unittest
from unittest.mock import Mock, patch
import numpy as np

from playback.asr_events import AsrEvents, serve_events
from playback.caller_loudspeaker import android_speaker_route
from playback.live_server import Engine
from playback.senior_voice import SeniorEstimate
from playback.turn_diagnostics import doctor_candidates, echo_evidence, transcript_evidence


def turn(number, text, language="bn", **fields):
    return {"id": number, "transcript": text, "language": language, "decisive": True,
            "speech_ms": 1000, "unreliable_speech_pct": 10.0, **fields}


class AsrEventTests(unittest.TestCase):
    def test_browser_playback_guard_stays_on_through_the_current_turn(self):
        engine = Engine()
        engine.owner, engine.touched = "call", time.monotonic()
        stream = engine.stream = Mock()
        observations = []

        def feed(data, final=False):
            observations.append(stream.speaker_guard.during_playback)
            stream.open_turn = len(observations) == 1
            return {"turns": [{"id": 1}]} if len(observations) == 2 else {}

        stream.feed.side_effect = feed
        engine.request("audio", "call", 0, b"\x00\x00", None, during_playback=True)
        engine.request("audio", "call", 1, b"\x00\x00", None)
        engine.request("audio", "call", 2, b"\x00\x00", None)
        self.assertEqual(observations, [True, True, False])

    def test_partial_final_metadata_order_and_language_change(self):
        stream = AsrEvents("call")
        draft = {"partial": [{"text": "আমার নাম", "roman_bangla": "amar nam"}]}
        stream.publish(draft, 15, 200)
        stream.publish(draft, 2, 100)
        raw_ctc = {"text": "আমার নাম অনন‍্যা", "token_ids": [11], "pieces": ["▁আমার"]}
        stream.publish({"turns": [turn(1, "আমার নাম অনন্যা সেন", raw_ctc=raw_ctc,
                                       roman_bangla="amar nam ononnya sen")]}, 23, 900)
        stream.publish({"turns": [turn(2, "I need an appointment", "en")]}, 85, 1200)
        self.assertEqual([(seq, kind) for seq, kind, _ in stream.events],
                         [(1, "transcription"), (2, "transcription"), (3, "asr_metadata"),
                          (4, "transcription"), (5, "asr_metadata")])
        first = stream.events[2][2]
        self.assertEqual(stream.events[0][2]["roman_bangla"], "amar nam")
        self.assertEqual(stream.events[1][2]["roman_bangla"], "amar nam ononnya sen")
        self.assertIsNone(stream.events[3][2]["roman_bangla"])
        self.assertEqual(stream.events[1][2]["raw_ctc"], raw_ctc)
        self.assertFalse(first["language_changed"])
        self.assertEqual(first["asr_speed"]["processing_ms"], 40)
        self.assertEqual(first["names"][0]["name"], "অনন্যা সেন")
        self.assertIsNone(first["detected_age"])
        self.assertIsNone(first["audio_quality"]["recognition_accuracy_pct"])
        self.assertTrue(stream.events[4][2]["language_changed"])

    def test_keeps_doctor_and_caller_candidates_and_ignores_generic_terms(self):
        stream = AsrEvents("call")
        stream.publish({"turns": [turn(1, "My name is Ananya Sen and I need Dr Abhik Ray", "en",
                                       context_terms=["appointment", "অভীক রায়", "Abhik Ray"])]}, 50, 1600)
        payload = stream.events[-1][2]
        self.assertTrue(payload["name_detected"])
        self.assertEqual([(name["kind"], name["name"]) for name in payload["names"]],
                         [("caller_candidate", "Ananya Sen"), ("doctor_candidate", "Abhik Ray")])

    def test_held_turn_emits_only_metadata_and_preserves_the_next_turn_number(self):
        stream = AsrEvents("call", senior_voice=True, diagnostics=True)
        held = {"id": 1, "last_speech_s": 2, "endpoint_s": 3,
                "speaker": {"accepted": False, "status": "other_speaker"}}
        stream.publish({"rejected_turns": [held]}, 10, 3000)
        [(seq, event, payload)] = stream.events
        self.assertEqual((seq, event, payload["turn_id"]), (1, "asr_metadata", 1))
        self.assertFalse(payload["speaker"]["accepted"])
        self.assertNotIn("text", payload)
        self.assertEqual(payload["caller_loudspeaker"], "Unknown")
        with patch("playback.senior_voice.start_estimate", return_value=Future()):
            stream.publish({"turns": [turn(2, "কাল সকালে")]}, 9, 2400)
        self.assertEqual(stream.events[1][2]["turn_id"], 2)
        self.assertTrue(stream.events[1][2]["final"])

    def test_android_active_call_route_requires_real_mode_and_recognized_output(self):
        for mode, device, expected in (
            ("IN_CALL", "speaker", True),
            ("IN_COMMUNICATION", "earpiece", False),
            ("IN_CALL", "headset", False),
            ("NORMAL", "speaker", None),
            ("IN_CALL", "usb_device", None),
        ):
            with self.subTest(mode=mode, device=device):
                dump = (f"- Actual mode = MODE_{mode}\n"
                        "Applied Preferred communication device: AudioDeviceAttributes: role:output type:speaker\n"
                        f"Active communication device: AudioDeviceAttributes: role:output type:{device}\n")
                self.assertIs(android_speaker_route(dump), expected)
        self.assertIsNone(android_speaker_route(
            "- Actual mode = MODE_IN_CALL\nActive communication device: None"))

    def test_transcript_and_unknown_route_publish_while_android_probe_is_blocked(self):
        stream = AsrEvents("call")
        entered, unblock = Event(), Event()

        def slow_probe(_adb):
            entered.set()
            return True if unblock.wait(3) else None

        with patch("playback.caller_loudspeaker.find_adb", return_value="adb"), \
                patch("playback.caller_loudspeaker.read_usb_call_route", side_effect=slow_probe):
            stream.monitor_android_route()
            try:
                self.assertTrue(entered.wait(2))
                stream.publish({"turns": [turn(1, "hello")]}, 12, 1000)
                self.assertEqual(stream.events[0][2]["caller_loudspeaker"], "Unknown")
                self.assertEqual(stream.events[1][1], "transcription")
                self.assertEqual(stream.events[2][2]["caller_loudspeaker"], "Unknown")
                unblock.set()
                with stream.condition:
                    self.assertTrue(stream.condition.wait_for(lambda: len(stream.events) == 4, timeout=2))
            finally:
                stream.finish()
                unblock.set()
        route_event = stream.events[-1][2]
        self.assertEqual((route_event["scope"], route_event["caller_loudspeaker"]), ("caller_route", "On"))
        self.assertIsNone(route_event["turn_id"])
        self.assertEqual(route_event["caller_on_speaker_source"], "android_usb")

    def test_held_turn_includes_current_route_and_disconnect_clears_it(self):
        stream = AsrEvents("call")
        stream.set_speaker_route(False, "android_usb", live=True)
        held = {"id": 1, "last_speech_s": 2, "endpoint_s": 3, "speaker": {"accepted": False}}
        stream.publish({"rejected_turns": [held]}, 10, 3000)
        self.assertEqual(stream.events[-1][2]["caller_loudspeaker"], "Off")
        stream.set_speaker_route(None, "android_usb", live=True)
        self.assertEqual(stream.events[-1][2]["caller_loudspeaker"], "Unknown")
        self.assertIsNone(stream.events[-1][2]["caller_on_speaker"])

    def test_sse_resumes_after_last_event_id(self):
        stream_id = "8d546e58-ac5c-4544-a475-9a9aaf79942e"
        stream = AsrEvents(stream_id)
        stream.publish({"turns": [turn(1, "কাল সকালে")]}, 50, 1500)
        stream.close()
        handler = Mock(path="/events?id=" + stream_id, headers={"Last-Event-ID": "1"})
        reply = Mock()
        serve_events(handler, {stream_id: stream}.get, reply)
        handler.send_response.assert_called_once_with(200)
        event = handler.wfile.write.call_args.args[0].decode()
        self.assertTrue(event.startswith("id: 2\nevent: asr_metadata\ndata: "))
        handler.headers["Last-Event-ID"] = "2"
        handler.reset_mock()
        serve_events(handler, {stream_id: stream}.get, reply)
        handler.send_response.assert_called_once_with(204)
        handler.wfile.write.assert_not_called()

    def test_senior_update_arrives_after_transcript_and_survives_release(self):
        stream = AsrEvents("call", senior_voice=True)
        probe = Future()
        clip = object()
        stream.stage_senior(1, clip)

        def after_transcript(audio):
            self.assertIs(audio, clip)
            self.assertEqual(stream.events[0][1], "transcription")
            self.assertTrue(stream.events[0][2]["final"])
            return probe

        with patch("playback.senior_voice.start_estimate", side_effect=after_transcript):
            stream.publish({"turns": [turn(1, "কাল সকালে")]}, 50, 3200)
        self.assertFalse(probe.done())
        self.assertEqual([(kind, data.get("final")) for _, kind, data in stream.events],
                         [("transcription", True), ("asr_metadata", None)])
        initial = stream.events[-1][2]
        self.assertEqual(initial["senior_voice"]["status"], "pending")
        self.assertEqual(initial["metadata_revision"], 1)

        stream.finish()
        engine = Engine()
        engine.asr_events = stream
        engine.clear()
        self.assertIs(engine.get_events("call"), stream)
        self.assertFalse(stream.closed)
        age_range = {"min_years": 25, "max_years": 60, "source": "voice_estimate"}
        probe.set_result(SeniorEstimate(True, 0.22, {"voiced_seconds": 2.4}, {}, age_range))
        update = stream.events[-1][2]
        self.assertEqual((update["metadata_revision"], update["turn_id"]), (2, 1))
        self.assertEqual(update["senior_voice"]["status"], "evaluated")
        self.assertEqual(update["senior_voice"]["score"], 0.22)
        self.assertIsNone(initial["detected_age"])
        self.assertEqual(update["detected_age"], age_range)
        self.assertEqual(initial["senior_voice"]["status"], "pending")
        self.assertTrue(stream.closed)

    def test_senior_evidence_uses_turn_order_and_requires_two_votes(self):
        stream = AsrEvents("call", senior_voice=True)
        earlier, later = Future(), Future()
        stream.stage_senior(1, object())
        stream.stage_senior(2, object())
        with patch("playback.senior_voice.start_estimate", side_effect=[earlier, later]):
            stream.publish({"turns": [turn(1, "আগামী কাল"), turn(2, "সকাল বেলা")]}, 50, 7100)
        evidence = SeniorEstimate(True, 0.64, {"voiced_seconds": 3.0}, {})
        later.set_result(evidence)
        self.assertEqual(len(stream.events), 4)
        earlier.set_result(evidence)
        updates = [payload for _, kind, payload in stream.events
                   if kind == "asr_metadata" and payload["metadata_revision"] == 2]
        self.assertEqual([row["turn_id"] for row in updates], [1, 2])
        self.assertIsNone(updates[0]["senior_voice"]["senior_hint"])
        self.assertTrue(updates[1]["senior_voice"]["senior_hint"])

    def test_diagnostics_update_keeps_transcript_and_reports_route_separately_from_echo(self):
        observer = Mock()
        observer.snapshot.return_value = [{"turn": 1, "status": "overlap", "overlap": .22}]
        stream = AsrEvents("call", senior_voice=True, diagnostics=True, speaker_observer=observer)
        stream.set_speaker_route(False, "device_route")
        future = Future()
        stream.stage_senior(1, "insufficient_speech")
        with patch("playback.senior_voice.start_estimate", return_value=future):
            stream.publish({"turns": [turn(1, "ডাক্তার অভীক রায়")]}, 50, 1500)
        self.assertEqual(stream.events[0][2]["text"], "ডাক্তার অভীক রায়")
        self.assertEqual(stream.events[1][2]["audio_quality"]["input_quality"]["status"], "pending")
        result = SeniorEstimate(False, 0, {}, {}, diagnostics={
            "input_quality": {"status": "evaluated", "intelligibility_score_pct": 62.0},
            "transcript_quality": {"issues": []},
            "doctor_candidates": doctor_candidates("ডাক্তার অভীক রায়", None),
            "playback_echo": {"status": "evaluated", "detected": True},
        })
        future.set_result(result)
        update = stream.events[-1][2]
        self.assertEqual(update["metadata_revision"], 2)
        self.assertFalse(update["caller_on_speaker"])
        self.assertTrue(update["playback_echo_detected"])
        self.assertEqual(update["names"][0]["name"], "Abhik Ray")
        self.assertTrue(update["name_detected"])
        self.assertEqual(update["audio_quality"]["input_quality"]["observed_overlap_pct"], 22.0)
        self.assertEqual(update["audio_quality"]["input_quality"]["issues"], ["crosstalk"])
        self.assertIsNone(update["audio_quality"]["recognition_accuracy_pct"])

    def test_short_confirmation_and_directory_guard(self):
        self.assertEqual(transcript_evidence("yes", "yes", 3000, "confirmation")["issues"], [])
        self.assertEqual(transcript_evidence("ab", "ab", 3000, None)["issues"], ["fragment"])
        self.assertEqual(doctor_candidates("আমার নাম অভীক রায়", None), [])
        self.assertEqual(doctor_candidates("ডাক্তার অভীক রায়", None)[0]["source"], "directory_alias")

    def test_echo_requires_playback_and_consistent_delay(self):
        rng = np.random.default_rng(12)
        ref = rng.integers(-15000, 15000, 16000, dtype=np.int16)
        delay = 1600
        mic = rng.normal(0, .02, 22000)
        mic[delay:delay + len(ref)] += .35 * ref / 32768
        result = echo_evidence(mic, 0, (0, ref.astype("<i2").tobytes()))
        self.assertTrue(result["detected"])
        self.assertAlmostEqual(result["delay_ms"], 100, delta=1)
        self.assertFalse(echo_evidence(rng.normal(0, .02, 22000), 0, (0, ref.tobytes()))["detected"])
        self.assertIsNone(echo_evidence(mic, 0, None)["detected"])
