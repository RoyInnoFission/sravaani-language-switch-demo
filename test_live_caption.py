import unittest
from unittest.mock import Mock

import numpy as np

from playback.live_caption import LiveCaption
from playback.live_decoder import HOP, RATE


class TestLiveCaption(unittest.TestCase):
    def setUp(self):
        self.asr = Mock(blank=0, allowed={"mixed": np.array([0, 1, 2])})
        self.asr.emissions.return_value = np.eye(3)[[1, 1, 0, 1, 2]]
        self.asr.sp.decode.return_value = "hello there"
        self.view = LiveCaption(self.asr)

    def tick(self, samples, *, prepared=None, regions=None, fixed=""):
        if regions is None:
            regions = [{"start": 0, "end": samples}]
        return self.view.update(np.zeros(samples, "<i2"), regions, prepared=prepared,
                                fixed=fixed, language=None)

    def test_silent_and_tentative_audio_do_not_start_speculative_inference(self):
        self.assertIsNone(self.tick(RATE, regions=[]))
        self.assertIsNone(self.tick(RATE, regions=[{"start": 0, "end": RATE, "tentative": True}]))
        self.assertIsNone(self.tick(self.view.FIRST - 1))
        self.asr.emissions.assert_not_called()

    def test_agreement_requires_new_speech_and_excludes_last_word(self):
        self.assertEqual(self.tick(RATE)["agreed_words"], 0)
        self.asr.sp.decode.assert_called_once_with([1, 1, 2])
        for i in (1, 128, HOP - 1):
            self.assertEqual(self.tick(RATE + i)["agreed_words"], 0)
        self.asr.emissions.assert_called_once()
        self.assertEqual(self.tick(RATE + HOP)["agreed_words"], 1)

    def test_catchup_keeps_onset_and_prepared_pause(self):
        def update(n, prepared=None):
            return self.view.update(np.zeros(n, "<i2"), [{"start": 0, "end": n}],
                                    prepared=prepared, fixed="", language=None, catching_up=True)
        self.assertEqual(update(RATE)["text"], "hello there")
        update(RATE + HOP)
        update(RATE + 2 * HOP)
        self.asr.emissions.assert_called_once()
        update(RATE + 3 * HOP)
        self.assertEqual(self.asr.emissions.call_count, 2)
        self.assertEqual(update(3 * RATE, "new words")["text"], "new words")
        self.assertEqual(self.asr.emissions.call_count, 2)

    def test_vad_dropout_grace_is_bounded_and_uses_audio_clock(self):
        draft = self.tick(HOP, prepared="first word")
        self.assertEqual(self.view.missing_onset(HOP + 1), draft)
        self.assertEqual(self.view.missing_onset(HOP + self.view.PACKET), draft)
        self.assertIsNone(self.view.missing_onset(HOP + self.view.PACKET + 1))
        self.assertIsNone(self.view.snapshot())
        self.asr.emissions.assert_not_called()

    def test_pause_is_reused_until_there_is_new_speech_after_gap(self):
        first = self.tick(RATE)
        paused = self.tick(RATE + 3000, prepared="hello world", regions=[{"start": 0, "end": RATE}])
        self.assertNotEqual(first, paused)
        for end in (2 * RATE, 2 * RATE + HOP - 1):
            spans = [{"start": 0, "end": RATE}, {"start": 2 * RATE, "end": end}]
            self.assertEqual(self.tick(end, regions=spans), paused)
        self.asr.emissions.assert_called_once()
        self.asr.sp.decode.return_value = "hello world again"
        self.assertEqual(self.tick(2 * RATE + HOP)["text"], "hello world again")

    def test_prefix_correction_waits_at_most_one_refresh_and_never_blocks_prepared(self):
        for i, text in enumerate(["hello there", "hello there", "he low", "hello there",
                                  "hi there", "hi there", "hi there"]):
            self.asr.sp.decode.return_value = text
            self.assertEqual(self.tick(RATE + i * HOP)["text"], "hello there" if i < 5 else "hi there")
        self.assertEqual(self.tick(5 * RATE, prepared="new phrase")["text"], "new phrase")

    def test_long_input_collapses_once_across_window_seams_and_resets(self):
        self.asr.emissions.side_effect = lambda data: np.tile([0., 1., 0.], (len(data) // 640, 1))
        self.assertEqual(self.tick(24 * RATE, fixed="earlier")["text"], "earlier hello there")
        self.asr.sp.decode.assert_called_once_with([1])
        longest = max(len(call.args[0]) // 2 for call in self.asr.emissions.call_args_list)
        self.assertLessEqual(longest, self.view.CORE + 3 * self.view.CONTEXT + HOP)
        self.view.reset()
        self.assertIsNone(self.tick(1))
        self.assertEqual(self.tick(RATE)["text"], "hello there")

    def test_failed_or_empty_pass_cannot_erase_reading(self):
        first = self.tick(RATE)
        self.asr.emissions.side_effect = RuntimeError("offline")
        with self.assertLogs("playback.live_caption", level="ERROR"):
            self.assertEqual(self.tick(RATE + HOP), first)
        self.asr.emissions.side_effect = None
        self.asr.emissions.return_value = np.eye(3)[[0, 0]]
        self.asr.sp.decode.return_value = ""
        self.assertEqual(self.tick(RATE + 2 * HOP), first)
        self.asr.sp.decode.assert_called_with([])
