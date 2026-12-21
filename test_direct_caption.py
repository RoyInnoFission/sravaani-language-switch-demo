import unittest
from unittest.mock import Mock
from playback.focus import FocusGate
from playback.speech_check import CallerIdentity


class DirectTests(unittest.TestCase):
    def test_draft_works_during_locked_verification_without_permission(self):
        from time import monotonic
        from playback.live_server import Engine, ClientError
        engine = Engine()
        engine.owner = "mic"
        engine.touched = monotonic()
        engine.draft = Mock()
        engine.draft.feed.return_value = {"rows": [{"start": 0, "text": "hello"}]}
        with engine.lock:
            with self.assertRaises(ClientError):
                engine.request("draft", "other", 0, b"ab", None)
            for _ in range(2):
                result = engine.request("draft", "mic", 0, b"ab", None)
                self.assertEqual(result["rows"][0]["text"], "hello")
        engine.draft.feed.assert_called_once()
        self.assertFalse(engine.receipts)
        self.assertEqual(engine.sequence, 0)
        engine.clear()
        self.assertIsNone(engine.draft)

    def test_resume_after_failed_packet_without_clock_drift(self):
        from playback.live_server import Engine, ClientError
        from playback.direct_caption import Draft
        from time import monotonic
        e = Engine()
        e.owner = "mic"
        e.touched = monotonic()
        asr = Mock()
        asr.timed_pieces.side_effect = [RuntimeError(), []]
        e.draft = Draft(asr)
        with self.assertRaises(RuntimeError):
            e.draft_request("draft", "mic", 0, b"ab"*7680, 0)
        self.assertFalse(e.draft.pcm)
        response = e.draft_request("draft", "mic", 1, b"ab"*7680, 7680)
        self.assertEqual(response["through"], 15360)
        self.assertEqual(response["replace_from"], 7680)
        with self.assertRaises(ClientError):
            e.draft_request("draft", "mic", 2, b"ab", 1)

    def test_short_reply_before_pause_and_stop(self):
        from playback.direct_caption import Draft, PACKET
        asr = Mock()
        asr.timed_pieces.return_value = [(0, 1)]
        asr.sp.decode.return_value = "हाँ"
        d = Draft(asr)
        d.feed(b"ab"*2000)
        self.assertEqual(d.feed(bytes(2*PACKET))["rows"][0]["text"], "हाँ")
        self.assertEqual(d.feed(b"xy"*600, True)["replace_from"], PACKET+2000)
        self.assertFalse(d.pcm)

    def test_exclude_identified_others_preserve_uncertain_drafts(self):
        from playback.direct_caption import excluded_spans
        spans = [dict(start=i, end=i+1, reason=r, decoder=[])
                 for i, r in enumerate(["short", "other", "uncertain", "competing_voice", "overlap"])]
        self.assertEqual(excluded_spans(spans), [[1, 2], [3, 4]])

    def test_raw_onset_and_bounded_release(self):
        from playback.direct_caption import Draft, LIMIT, PACKET
        asr = Mock()
        asr.timed_pieces.return_value = [(0, 1)]
        asr.sp.decode.return_value = "প্রথম"
        draft = Draft(asr)
        packet = b"\x10\x01"*PACKET
        first = draft.feed(packet)
        asr.timed_pieces.assert_called_once_with(packet, "mixed")
        self.assertEqual(first["rows"], [{"start": 0, "text": "প্রথম"}])
        for _ in range(30):
            draft.feed(packet)
            self.assertLess(len(draft.pcm), 2*LIMIT)
        self.assertEqual(draft.feed(b"", True)["through"], 31*PACKET)
        self.assertFalse(draft.pcm)

    def test_six_short_windows_withhold_every_sample_from_guarded_decoder(self):
        gate = FocusGate(Mock(identity=CallerIdentity(isolate_caller=False), during_playback=False))
        def short(pcm):
            return [dict(start=0, end=4000)]
        audio = b"\x10\x01"*80000
        out = b"".join(gate.feed(audio, short, 1, False) for _ in range(6))
        out += gate.feed(b"", lambda _: [], 1, True)
        self.assertEqual(out, bytes(len(audio)*6))
        self.assertEqual(gate.timing()["passed_ms"], 0)
        self.assertFalse(gate.matches)
