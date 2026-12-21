"""Software invariants. All embeddings here are artificial, no speaker accuracy claims."""
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch
import numpy as np

from benchmarks.phase1b import (DiagnosticIdentity, Progressive, ReviewGuard, Sample, band,
                                 controls_for_review, enrollment, scores, seed)
from benchmarks.phase1b_review import confirmed, development
from playback.voice_fusion import combine


def sample(k,n=16000,sign=1,clean=True):
    a,b = np.zeros(192),np.zeros(256)
    a[0] = b[0] = sign
    return Sample(k,combine(a,b,np.zeros(448)),n,clean)


class DiagnosticTests(TestCase):
    def setUp(self):
        self.v = Mock(enrollment_min=.4,normal_min=.3,brief_min=.5)
        self.v.enrollment_score.return_value = .6
        self.v.score.return_value = .45

    def test_band_edges(self):
        self.assertEqual([band(i) for i in (4799,4800,7999,8000,15999,16000,32000,32001)],
                         ["<300","300-499","300-499","500-999","500-999","1000-2000",
                          "1000-2000",">2000"])

    def test_development_never_visits_eval(self):
        def folders(_):
            for i in range(10):
                yield i, [(j,Path("source"),0) for j in range(4 if i<4 else 5)]
            raise AssertionError("Read evaluation group")
        with patch("benchmarks.phase1b_review.panel",folders):
            self.assertEqual(len(development(None)),10)

    def test_unknowns_cannot_seed_oracle(self):
        labels = dict(clips=dict(x=dict(label="unknown"),y=dict(label="patient"),
                                 z=dict(label="other")))
        keys = confirmed(labels,["x","y","z","missing"])
        self.assertEqual(keys,["y"])
        self.assertFalse(seed(keys,{"y":sample("y")}))

    def test_controls_require_explicit_distinct_speaker_review(self):
        keys = ["d02-1","d02-2","d04-1"]
        trial = "|".join(keys)
        labels = dict(clips={k:dict(label="patient") for k in keys},comparisons={})
        for answer in ("same","unknown",""):
            labels["comparisons"][trial] = answer
            self.assertFalse(list(controls_for_review(labels)))
        labels["comparisons"][trial] = "different"
        self.assertEqual(list(controls_for_review(labels)),[tuple(keys)])
        labels["clips"][keys[0]]["label"] = "mixed"
        self.assertFalse(list(controls_for_review(labels)))

    def test_chronology_and_session_reset(self):
        m = Progressive(self.v)
        starts = []
        for key in "abc":
            starts.append([r.key for r in m.refs])
            m.update(sample(key))
        self.assertEqual(starts,[[],[],["a","b"]])
        self.assertFalse(Progressive(self.v).refs)

    def test_independent_banks_for_short_clips(self):
        m = Progressive(self.v)
        for key in "abc":
            m.update(sample(key,7200))
        self.assertFalse(m.refs)
        m.update(sample("d",7200))
        self.assertEqual([s.key for s in m.refs],["a+b","c+d"])
        self.assertEqual(m.refs[0].length,14400)
        self.assertAlmostEqual(np.linalg.norm(m.refs[0].vector.joint),1)

    def test_skip_uncertain_samples_and_disagreement(self):
        m = Progressive(self.v)
        m.update(sample("x",7039))
        m.update(sample("y",clean=False))
        self.assertFalse(m.bank or m.short)
        m.update(sample("a"))
        m.update(sample("b",sign=-1))
        self.assertFalse(m.refs)
        self.v.enrollment_score.return_value = .1
        m.update(sample("c"))
        self.assertFalse(m.refs)

    def test_scoring_components_and_brief_limit(self):
        a,b = sample("a"),sample("b")
        self.assertTrue(enrollment(a,b,self.v)["consistent"])
        s = scores((a,b),a.vector,7200,self.v)
        self.assertFalse(s["passes"])
        self.assertTrue(scores((a,b),a.vector,24000,self.v)["passes"])
        for name in ("ecapa","wespeaker_centered","joint"):
            self.assertAlmostEqual(s["anchors"][0][name],1)

    def test_draft_is_not_authorization(self):
        identity = DiagnosticIdentity(self.v)
        identity.key = "x"
        guard = ReviewGuard(Mock(),identity,require_match=True)
        guard.stream = Mock(draft="না")
        guard.drafts = {}
        decision = guard.decision(1,has_transcript=True)
        self.assertFalse(decision["accepted"])
        self.assertEqual(guard.drafts[1],"না")
        self.assertNotIn("না",json.dumps(identity.events,ensure_ascii=False))

    def test_no_self_enrollment_when_diagnostic_ref_is_empty(self):
        identity = DiagnosticIdentity(self.v)
        identity.key = "x"
        a = sample("x")
        identity.decide([(a.vector,0.,.95,16000,0.,False)],"checked",
                        during_playback=False,enroll=True)
        self.assertEqual(identity.state(),"empty")
        self.assertNotIn("vector",json.dumps(identity.events))
