"""Synthetic checks only. Never access healthcare data or open an audio device."""
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.phase4a import BLOCK, RumbleFilter, batch, pcm, streaming, variants, windows
from benchmarks.phase4a_mic import capture, drill, fixed
from benchmarks.phase4a_report import table
from benchmarks.phase4a_review import edits, score, select, tokens


class Phase4A(unittest.TestCase):
    def setUp(self):
        self.x = pcm(7000*np.sin(np.arange(16001)*.21))
        self.regions = [dict(start=100, end=2000), dict(start=4000, end=6500)]

    def test_padding_clamps_and_merges(self):
        self.assertEqual(windows(self.regions, 7000, 2000), [(0,7000)])
        self.assertEqual(windows([], 100, 300), [])
        self.assertEqual(windows(self.regions, 7000, 0), [(100,2000), (4000,6500)])

    def test_filter_preserves_packet_clock(self):
        f = RumbleFilter()
        parts = [f.apply(self.x[i:i+BLOCK]) for i in range(0,len(self.x),BLOCK)]
        np.testing.assert_array_equal(np.concatenate(parts), RumbleFilter().apply(self.x))
        self.assertFalse(RumbleFilter().apply(np.zeros(1000)).any())

    def test_rumble_reduction(self):
        def gain(hz):
            x = pcm(6000*np.sin(2*np.pi*hz*np.arange(16000)/16000))
            return RumbleFilter().apply(x)[1000:].std()/x[1000:].std()
        self.assertLess(gain(50), .02)
        self.assertGreater(gain(800), .98)

    def test_stressors_reproducible(self):
        a = dict(variants(self.x, self.x[::-1], 42))
        b = dict(variants(self.x, self.x[::-1], 42))
        self.assertEqual(len(a), 7)
        for k,x in a.items():
            np.testing.assert_array_equal(x, b[k])
            self.assertEqual(x.shape, self.x.shape)
            self.assertEqual(x.dtype, self.x.dtype)
        with self.assertRaises(ValueError):
            list(variants(self.x, self.x[:-1], 42))

    def test_fixed_silence_needs_real_samples(self):
        self.assertEqual(fixed(self.regions, 16099), [])
        self.assertEqual(fixed(self.regions, 16100), [16100/16000])
        self.assertEqual(fixed([], 50000), [])

    def test_raw_does_not_depend_on_vad(self):
        model = SimpleNamespace(asr=SimpleNamespace(transcribe=lambda x,lang:lang),
                                speech_regions=lambda x:[])
        self.assertEqual(batch(model, self.x, "A")["provisional"], "mixed")
        self.assertEqual(batch(model, self.x, "B")["provisional"], "")

    def test_stream_isolation_and_tail(self):
        model = SimpleNamespace(completion_model=lambda x:.9)
        for arm in "CDR":
            stream = SimpleNamespace(input_samples=0)
            def feed(raw, final):
                stream.input_samples += len(raw)//2
                turns = [dict(transcript="test", reason="stop", pause_policy=None)] if final else []
                return dict(turns=turns, rejected_turns=[])
            stream.feed = feed
            with patch("playback.turn_routing.TurnStream", return_value=stream) as create:
                result = streaming(model, self.x, arm, paced=False)
                self.assertIsNone(create.call_args.kwargs["speaker_guard"])
                self.assertEqual(result["provisional"], "test")
                self.assertNotIn("authorized", result)
                self.assertEqual(stream.input_samples, len(self.x))
                if arm == "R":
                    self.assertIsNone(create.call_args.args[0].completion_model)
            self.assertTrue(callable(model.completion_model))

    def test_mic_drill_does_not_open_device_on_empty_input(self):
        with patch("playback.turn_routing.TurnStream"), self.assertRaises(ValueError):
            drill(SimpleNamespace(), [])

    def test_mic_capture_is_bounded_and_releases_device(self):
        # Fake WinMM owns no device, supplies complete zero-filled headers.
        with patch("ctypes.WinDLL", create=True) as lib:
            api = lib.return_value
            api.waveInOpen.return_value = api.waveInPrepareHeader.return_value = 0
            api.waveInStart.return_value = 0
            def ready(handle, ptr, size):
                header = ptr._obj
                header.flags = 1
                header.recorded = header.length
                return 0
            api.waveInAddBuffer.side_effect = ready
            with redirect_stdout(StringIO()):
                packets = list(capture())
            self.assertEqual(sum(len(raw) for raw,_ in packets), 2*16000*12)
            self.assertEqual(api.waveInUnprepareHeader.call_count, 75)
            api.waveInClose.assert_called_once()

    def test_blind_selection(self):
        group = {k:k for k in range(24)}
        labels = {"clips":{k:dict(label="patient" if k else "unknown", ms=k*200) for k in group}}
        self.assertEqual(list(select({1:group}, labels)), list(range(1,20))+[23])

    def test_edit_counts(self):
        self.assertEqual(tokens(" হ্যাঁ,  না। "), ["হ্যাঁ", "না"])
        self.assertEqual(edits(["a","b"], ["a"]), (1,1,0,0))
        self.assertEqual(edits([], ["a"]), (1,0,1,0))
        self.assertEqual(edits("abc","adc"), (1,0,0,1))

    def test_aggregate_output_cannot_include_private_predictions(self):
        secret = "SENSITIVE_EXAMPLE"
        fake = dict(provisional=secret, cpu=1., work=1., wall=2., delay=10., start=True,
                    end=True, samples=16000, waits=[], events={}, smart=0, silence600=0)
        row = dict(key=secret, kind="patient", n=16000, **{k:fake for k in "ABCDEPR"})
        out = StringIO()
        with redirect_stdout(out):
            table(dict(complete=True, rows=[row], clips=1, seconds=1., peak=1.))
        self.assertNotIn(secret, out.getvalue())

    def test_empty_hypothesis_counted_as_deletion(self):
        row = dict(key="k", kind="patient", **{k:dict(provisional="") for k in "ABCDEP"})
        panel = dict(binding="a", rows={"k":dict(reference="না", language="bn")})
        out = StringIO()
        with redirect_stdout(out):
            score(panel, dict(rows=[row], complete=True, binding="a"))
        self.assertEqual(out.getvalue().count("WER 1.0 CER 1.0"), 6)
        self.assertNotIn("না", out.getvalue())

    def test_missing_labels_no_accuracy(self):
        out = StringIO()
        with redirect_stdout(out):
            score(dict(rows={},binding="a"), dict(rows=[],complete=True,binding="a"))
        self.assertNotIn("WER", out.getvalue())
        with self.assertRaises(ValueError):
            score(dict(rows={},binding="a"), dict(rows=[],complete=True,binding="b"))
        with self.assertRaises(ValueError):
            table(dict(complete=False))
