"""Deterministic speaker evaluation invariants. No patient data required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import wave
from unittest import TestCase
from unittest.mock import Mock
import numpy as np

from benchmarks.phase2b import (DURATIONS, Encoders, View, bounds, centroid, compare,
                                pair, trial_keys, unit)
from benchmarks.phase2b_report import outcomes
from benchmarks.phase2b_short import candidates
from benchmarks.phase01 import read_clip
from playback.voice_fusion import combine, features
from playback.speech_check import speaker_features


def make(key, a=0, b=0, voiced=12000):
    x,y = np.eye(192)[a],np.eye(256)[b]
    return View(key,16000,voiced,voiced/16000,x,y,combine(x,y,np.zeros(448)),np.zeros(16000))


class SpeakerDiagnostics(TestCase):
    def test_no_synthetic_padding_or_gap_erasure(self):
        m = np.r_[np.zeros(4),np.ones(3),0,np.ones(3),np.zeros(4)]
        self.assertEqual(bounds(m,7),(4,11))
        self.assertEqual(bounds(m,3),(4,7))
        with self.assertRaises(ValueError):
            bounds(m,16)
        self.assertEqual(DURATIONS,(200,300,500,650,800,1000,1500,2000,3000))

    def test_centered_cosine_components(self):
        a,b,c = make("x-1"),make("x-2",a=1),make("x-3",b=1)
        self.assertAlmostEqual(pair(a,b)["C"],.6)
        self.assertAlmostEqual(pair(a,c)["C"],.4)
        self.assertEqual(pair(a,b)["B"],1)
        self.assertEqual(pair(a,b)["A"],0)

    def test_raw_and_centered_spaces_differ(self):
        a,b = make("x-1"),make("x-2",a=1)
        offset = np.zeros(448)
        offset[0:2] = .5
        for t in (a,b):
            t.fused = combine(t.ecapa,t.wespeaker,offset)
        self.assertEqual(pair(a,b)["A"],0)
        self.assertAlmostEqual(pair(a,b)["ec_center"],-1)

    def test_reference_integrity(self):
        a,b,c = make("x-1"),make("x-2"),make("z-1")
        with self.assertRaises(ValueError):
            pair(a,a)
        with self.assertRaises(ValueError):
            compare([a,b],a,Mock())
        with self.assertRaises(ValueError):
            compare([a,c],b,Mock())
        with self.assertRaises(ValueError):
            Encoders.feature_pool(None,[a,c])

    def test_unsupported_is_not_rejection(self):
        v = Mock(brief_min=3.12,normal_min=1.43,enrollment_min=1.21)
        v.enrollment_score.return_value = 2.
        v.score.return_value = 2.
        refs = [make("x-1"),make("x-2")]
        tiny = compare(refs,make("x-3",voiced=7039),v)
        self.assertIsNone(tiny["passed"])
        self.assertEqual(outcomes([tiny]),"—")
        reply = compare(refs,make("x-3",voiced=7040),v)
        self.assertFalse(reply["passed"])
        self.assertEqual(outcomes([tiny,dict(reply,kind="same")]),"1/1")

    def test_centroid_reunitizes_each_model(self):
        a,b = make("x-1"),make("x-2",a=1)
        z = centroid([a,b],[2,1])
        self.assertAlmostEqual(np.linalg.norm(z),1)
        self.assertAlmostEqual(z[0]/z[1],2)
        self.assertAlmostEqual(np.linalg.norm(z[:192])**2,.4)
        with self.assertRaises(ValueError):
            unit(np.zeros(192))

    def test_natural_short_references_need_a_disjoint_probe(self):
        durations = {"a":3200,"b":5000,"c":16000,"d":0}
        self.assertIsNone(candidates(["a","c","d"],durations))
        self.assertEqual(candidates(["a","b","c","d"],durations),(["a","b"],"c"))

    def test_reviewed_controls_only(self):
        groups = {1:["x-1","x-2","x-3"],2:["z-1"]}
        labels = dict(clips={k:dict(label="patient") for g in groups.values() for k in g},
                      comparisons={"x-1|x-2|z-1":"unknown"})
        labels["clips"]["x-3"]["label"] = "mixed"
        people,controls = trial_keys(groups,labels)
        self.assertNotIn("x-3",people[1])
        self.assertFalse(controls)
        labels["comparisons"]["x-1|x-2|z-1"] = "different"
        self.assertEqual(len(trial_keys(groups,labels)[1]),1)
        labels["clips"]["z-1"]["label"] = "unknown"
        with self.assertRaises(ValueError):
            trial_keys(groups,labels)

    def test_conversion_clock_amplitude_and_image_rejection(self):
        def convert(x):
            with TemporaryDirectory() as folder:
                path = Path(folder)/"synthetic.wav"
                with wave.open(str(path),"wb") as f:
                    f.setparams((1,2,8000,0,"NONE","NONE"))
                    f.writeframes(x.astype("<i2").tobytes())
                return read_clip(path)
        pulse = np.zeros(8000)
        pulse[431] = 12000
        out = convert(pulse)
        self.assertEqual(len(out),16000)
        self.assertEqual(out.argmax(),862)
        tone = np.rint(12000*np.sin(2*np.pi*1000*np.arange(8000)/8000))
        y = convert(tone)
        power = abs(np.fft.rfft(y))
        self.assertAlmostEqual(power[1000]/8000/12000,1,delta=.01)
        self.assertLess(power[7000]/power[1000],.005)

    def test_frontends_are_independent_and_mean_normalized(self):
        audio = np.random.default_rng(2).normal(0,.03,16000).astype("float32")
        original = audio.copy()
        for f,frames in ((features,98),(speaker_features,101)):
            values = f(audio)
            self.assertEqual(values.shape,(1,frames,80))
            np.testing.assert_allclose(values.mean(axis=1),0,atol=1e-5)
            np.testing.assert_array_equal(audio,original)
