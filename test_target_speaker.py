import os
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore, Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from playback.caller_isolation import prepare_reference
from playback.live_server import ClientError, Engine
from playback.target_speaker import Profile, SpeakerTracks, bounded, enroll, target_guard
from playback.voice_fusion import VoicePrint
from voicebot_worker import WorkerStreams


def voice(a, b, phone=False):
    v = np.array([a, b], dtype=float)
    return VoicePrint(v, v, phone)


A, B = voice(1, 0), voice(0, 1)
PCM = np.full(16000, 500, "<i2").tobytes()


class Extractor:
    def push(self, x):
        return x/2

    def flush(self):
        return np.empty(0)


def result(v):
    return v, 0., 1., 0., False, SimpleNamespace(solo=[(0, 16000)])


@patch.dict(os.environ, SRAVAANI_FIRST_REPLY="on", SRAVAANI_CALLER_FUSION="wideband",
            SRAVAANI_TARGET_ONLY="on", SRAVAANI_ATTRIBUTED_ASR="on")
class TargetTests(unittest.TestCase):
    def setUp(self):
        self.checks = SimpleNamespace(slot=BoundedSemaphore(), work=ThreadPoolExecutor(1))
        self.addCleanup(self.checks.work.shutdown)
        self.profile = Profile((A, A), Extractor(), None)

    def gate(self):
        g = target_guard(self.checks).gate
        g.bind(self.profile)
        return g

    def test_no_opening_or_automatic_setup(self):
        g = target_guard(self.checks).gate
        self.assertFalse(g.opening)
        with self.assertRaises(ValueError):
            g.feed(PCM, None, 1, True)
        with self.assertRaises(ValueError):
            prepare_reference([np.zeros(47999)])
        with self.assertRaises(ValueError):
            g.bind(Profile((A, voice(1, 0, True)), Extractor(), None))
        g.bind(self.profile)
        with self.assertRaises(ValueError):
            g.bind(self.profile)

    @patch("playback.target_speaker.isolation_available", return_value=True)
    def test_setup_rejects_sequential_and_simultaneous_speakers(self, _):
        overlap = list(result(A))
        overlap[1] = .5
        self.checks.inspect_guard = lambda *args, **kwargs: overlap
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            enroll(self.checks, PCM*3)
        clean = list(result(A))
        clean[5] = SimpleNamespace(solo=[(0, 48000)])
        results = iter((clean, result(A), result(B)))
        self.checks.inspect_guard = lambda *args, **kwargs: next(results)
        with patch("playback.target_speaker.interference_reason", return_value=None):
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                enroll(self.checks, PCM*3)

    def test_invalid_extractor_cannot_release_original(self):
        g = self.gate()
        self.checks.inspect_guard = lambda pcm: result(A)
        for y in [np.zeros(10), np.full(16000, np.nan)]:
            with patch.object(Extractor, "push", return_value=y):
                with self.assertRaisesRegex(ValueError, "Invalid target audio"):
                    g.extract(PCM, np.ones(16000, bool), False)

    def test_only_extracted_target_frames_allowed(self):
        g = self.gate()
        mask = np.arange(16000) < 12000
        self.checks.inspect_guard = lambda pcm: result(A)
        (audio, _), _, reason = g.extract(PCM, mask, True)
        self.assertEqual(reason, "target_overlap")
        self.assertTrue(np.all(audio[:12000] == 250))
        self.assertFalse(audio[12000:].any())
        for first, second in [(A, B), (B, A)]:
            answers = iter([first, second])
            self.checks.inspect_guard = lambda pcm: result(next(answers))
            self.assertIsNone(g.extract(PCM, mask, False)[0])

    def test_silence_on_failure_timeout_and_playback(self):
        for error in (ValueError, TimeoutError, RuntimeError):
            g = self.gate()
            with patch.object(g, "analyze", side_effect=error):
                out = g.feed(PCM, lambda x: [dict(start=0, end=len(x))], 1, True)
                self.assertEqual(out, bytes(len(PCM)))
                self.assertFalse(g.matches)
        g.guard.during_playback = True
        self.assertEqual(g.feed(PCM, None, 1, True), bytes(len(PCM)))

    def test_deadline_cannot_release_busy_slot_early(self):
        done = Event()
        try:
            with self.assertRaises(TimeoutError):
                bounded(self.checks, done.wait, 1, timeout=.03)
            with self.assertRaises(TimeoutError):
                bounded(self.checks, lambda: True, timeout=.01)
        finally:
            done.set()
        self.assertTrue(bounded(self.checks, lambda: True, timeout=1))

    def test_consistent_track_without_identity_transfer(self):
        tracks = SpeakerTracks()
        for i, v in enumerate((B, A, B)):
            tracks.note(i, i+1, v, "other")
        self.assertEqual([x[2] for x in tracks.timeline], ["other-1", "other-2", "other-1"])
        g = self.gate()
        self.assertFalse(g.decision([], True)["accepted"])
        self.assertFalse(g.decision([(A, 0, 1, 16000), (B, 0, 1, 16000)], True)["accepted"])

    def test_server_enforces_verified_text(self):
        e = Engine()
        with self.assertRaises(ClientError):
            e.request("start", "a", 0, b"", "en", guard=True)
        turn = dict(transcript="hello", speaker=dict(accepted=True, reference_ready=True, voice_match=False))
        e.authorize(turn)
        self.assertNotIn("receipt", turn)
        turn["speaker"]["voice_match"] = True
        e.authorize(turn)
        self.assertIn("receipt", turn)
        for payload in [dict(text="hello"), dict(text="different", route=turn)]:
            with self.assertRaises(ClientError) as failure:
                e.dialogue("a", 0, payload)
            self.assertEqual(failure.exception.status, 403)

    def test_phone_classifier_alone_cannot_admit_a_weak_match(self):
        guard = target_guard(self.checks)
        guard.identity.verifier = SimpleNamespace(accepts=lambda *args: True)
        anchor = voice(1, 0, True)
        guard.gate.bind(Profile((anchor, anchor), Extractor(), None))
        self.assertFalse(guard.gate.matches_caller(voice(.41, .91, True), 16000))
        self.assertTrue(guard.gate.matches_caller(anchor, 16000))

    def test_phone_requires_setup_and_fixed_channel(self):
        streams = WorkerStreams()
        with self.assertRaises(ValueError):
            streams.feed(None, "s", 0, PCM, False)
        streams.profiles["call"] = dict(layout="caller_left", touched=float("inf"))
        with self.assertRaises(ValueError):
            streams.feed(None, "s", 0, PCM, False, call="call", channel_layout="caller_right")
