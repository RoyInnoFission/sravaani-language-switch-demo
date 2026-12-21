"""Deterministic DSP and stream checks; no patient data or weights."""
import unittest
from types import SimpleNamespace

import numpy as np

from benchmarks.phase3a import (RATE, SAMPLE, fragmented, mixture, panel, pcm16, quality,
                                 run_stream, sisdr)


class Delay:
    def __init__(self):
        self.pending = np.zeros(0,dtype="f")
        self.calls = 0

    def push(self,x):
        self.calls += 1
        buf = np.r_[self.pending,x]
        self.pending = buf[-384:]
        return buf[:-384]

    def flush(self):
        y,self.pending = self.pending,self.pending[:0]
        return y


class IsolationDiagnostics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(159)
        self.x,self.z = rng.normal(0,.04,size=(2,RATE)).astype("f")

    def test_mixture_sir_and_headroom(self):
        a,b = mixture(self.x*20,self.z,-6)
        ratio = 10*np.log10(np.sum(b*b)/np.sum((a-b)**2))
        self.assertAlmostEqual(ratio,-6,places=4)
        self.assertLessEqual(np.max(np.abs(a)),.951)
        with self.assertRaises(ValueError):
            mixture(self.x,self.z[:-1],0)

    def test_sisdr_gain_invariance_and_degenerate(self):
        self.assertAlmostEqual(sisdr(self.x,self.x+self.z),
                               sisdr(self.x,-2*(self.x+self.z)),places=4)
        self.assertIsNone(sisdr(self.x,self.x*0))
        self.assertIsNone(sisdr(self.x*0,self.z))

    def test_background_projection_and_improvement(self):
        mix,clean = mixture(self.x,self.z,0)
        stats = quality(mix,clean+.1*(mix-clean),clean,None)
        self.assertAlmostEqual(stats["background_projection_db"],-20,places=3)
        self.assertAlmostEqual(stats["improvement"],20,delta=.2)
        self.assertAlmostEqual(quality(self.x,.01*self.x,None,None)["gain_db"],-40,places=3)

    def test_preservation_counts_only_selected_samples(self):
        mask = np.arange(len(self.x))<801
        y = self.x.copy()
        y[:320] = 0.
        stats = quality(self.x,y,self.x,mask)
        self.assertEqual(stats["preserved"],481)
        self.assertEqual(stats["supported"],801)

    def test_stream_tail_and_segment_reuse(self):
        s = Delay()
        for x in (self.x[:-9],self.z[:1507]):
            out,_ = run_stream(s,x)
            np.testing.assert_array_equal(out,x)
        self.assertEqual(s.calls,28)

    def test_dropped_and_invalid_output(self):
        s = Delay()
        s.flush = lambda:np.zeros(0)
        with self.assertRaises(ValueError):
            run_stream(s,self.x)
        with self.assertRaises(ValueError):
            quality(self.x,np.full_like(self.x,np.nan),None,None)

    def test_subfragment_reset_does_not_lose_remainder(self):
        created = []
        def fresh(ref):
            created.append(1)
            return Delay()
        x = self.x[:12900]
        out = fragmented(SimpleNamespace(stream=fresh),None,x)
        np.testing.assert_array_equal(out,x)
        self.assertEqual(len(created),1)
        np.testing.assert_array_equal(fragmented(SimpleNamespace(stream=fresh),None,self.z),self.z)
        self.assertEqual(len(created),3)

    def test_review_required_and_opening_disjoint(self):
        groups = {1:["a-1","a-2"],2:["b-1"]}
        keys = ["a-1","a-2","b-1"]
        labels = dict(clips={k:{"label":"patient"} for k in keys},comparisons={})
        sources = {k:np.ones(SAMPLE) for k in keys}
        cases,_ = panel(groups,labels,sources,sources,keys)
        self.assertEqual(cases[0][3:],(["a-2"],[]))
        labels["comparisons"]["a-1|a-2|b-1"] = "different"
        cases,_ = panel(groups,labels,sources,sources,keys)
        self.assertEqual(cases[0][4],["b-1"])
        self.assertEqual(panel(groups,labels,sources,sources,[])[0],[])

    def test_later_reference_cannot_verify_earlier_opening(self):
        keys = ["first", "second", "third"]
        labels = dict(clips={k:{"label":"patient"} for k in keys},comparisons={})
        samples = {k:np.ones(SAMPLE, dtype=bool) for k in keys}
        cases,_ = panel({1:keys},labels,samples,samples,["second"])
        self.assertEqual(cases[0][3],["third"])
        self.assertEqual(panel({1:keys},labels,samples,samples,["third"])[0],[])

    def test_pcm16_round_trip(self):
        x = np.arange(-32768,32768,dtype=np.int32)
        np.testing.assert_array_equal(pcm16(x.astype("f")/32768),x)
