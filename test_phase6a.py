"""Synthetic endpoint expectations only. No patient labels, audio or names."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from benchmarks.phase6a import assemble,score
from benchmarks.phase6a_sweep import variation
from playback import live_lab
from playback.endpoint_lab import CONTEXT, Session, policy
from playback.turn_routing import turn_speech_regions
from run_live_test import build_page


class TestPolicies(TestCase):
    def test_brief(self):
        for word in ("হ্যাঁ।","না।","ঠিক আছে।","ধন্যবাদ।","হবে।","পারব।"):
            with self.subTest(word=word):
                self.assertEqual(policy("F","confirmation",.74,word,145,0)[0],320)
                self.assertGreaterEqual(policy("F","confirmation",.12,word,145,0)[0],1600)

    def test_open(self):
        for phrase in ("আমি কালকে", "আমার সকাল দশটার", "আমি ডাক্তার সেনের কাছে",
                       "ডাক্তার সেন মানে", "আমি আসলে", "ডাক্তার", "ডাক্তার দেখাতে"):
            self.assertGreaterEqual(policy("F","general",.97,phrase,120,0)[0],1800)

    def test_questions(self):
        for phrase in ("ডাক্তার সেন কখন বসবেন?", "আগামীকাল অ্যাপয়েন্টমেন্ট পাওয়া যাবে?",
                       "কত টাকা লাগবে?", "appointment পাওয়া যাবে?"):
            self.assertEqual(policy("F","question",.68,phrase,120,0)[0],550)

    def test_context(self):
        for phrase in ("ডাক্তার সেন", "কালকে", "সকাল দশটায়", "১২ জুন"):
            self.assertEqual(policy("F","datetime",.81,phrase,120,0)[0],800)
        self.assertEqual(policy("F","doctor",.91,"ডাক্তার সেন",120,0)[0],800)
        self.assertGreaterEqual(policy("F","phone",.99,"০১৭ ৮৯",130,0)[0],1800)
        self.assertEqual(policy("F","phone",.99,"১২৩৪৫৬৭৮৯০",130,0)[0],800)

    def test_slow_speech(self):
        for arm in "DEF":
            slow=policy(arm,"description",.46,"আমি আমি একটা রিপোর্ট",70,900)[0]
            fast=policy(arm,"description",.46,"আমি আমি একটা রিপোর্ট",150,0)[0]
            self.assertGreater(slow,fast)
        self.assertGreaterEqual(policy("F","description",.99,"ঠিক আছে",140,0)[0],1000)

    def test_code_switch(self):
        for phrase in ("কাল appointment আছে কি","রিপোর্টটা কখন मिलेगा","doctor appointment"):
            self.assertEqual(policy("F","general",None,phrase,None,0)[0],1600)

    def test_no_unbounded_wait(self):
        for arm in "BCDEF":
            for kind in CONTEXT:
                for p in (None,.01,.39,.4,.5,.79,.8,.99):
                    wait=policy(arm,kind,p,"মানে",40,8000)[0]
                    self.assertTrue(200<=wait<=2400)

    def test_no_text_dependency_in_acoustic_policy(self):
        for arm in "BCD":
            self.assertEqual(policy(arm,"question",.85,"হ্যাঁ",130,0),
                             policy(arm,"doctor",.85,"ডাক্তার",130,0))

    def test_threshold_sensitivity(self):
        self.assertEqual(variation(.8,400)("C","general",.79,"",120,0)[0],2000)
        self.assertEqual(variation(.8,400)("C","general",.8,"",120,0)[0],500)
        self.assertEqual(variation(.8,400)("E","confirmation",.95,"",120,0)[0],400)

    def test_vad_hysteresis(self):
        p=np.array([.4,.4,.4,.1,.1,.1,.1,.4,.1,.1,.1,.1,.1])
        self.assertEqual(turn_speech_regions(p,len(p)*512),[dict(start=0,end=8*512)])


class TestClock(TestCase):
    def test_insertion_preserves_input(self):
        x=np.arange(1600,dtype="<i2")
        y,spans=assemble([x,x],[1200])
        self.assertTrue(np.array_equal(x,y[:1600]))
        self.assertTrue(np.array_equal(x,y[20800:22400]))
        self.assertFalse(y[1600:20800].any())
        self.assertEqual(spans[0],(0,1600,20800))

    def test_boundary_vs_processing(self):
        events=[dict(type="end",at=1800,forced=False,return_ms=8400)]
        result=score(events,[(0,1600,2100)],[])
        self.assertEqual(result["correct"],1)
        self.assertEqual(result["error"],[12.5])

    def test_merge_and_fragment_are_separate(self):
        events=[dict(type="end",at=500,forced=False),dict(type="end",at=3300,forced=True)]
        result=score(events,[(0,1000,2000),(2000,3000,4000)],[(400,600)])
        self.assertEqual([result[k] for k in ("missed","merged","premature","fragmented","protected")],
                         [2,1,1,1,0])

    def test_no_double_credit(self):
        events=[dict(type="end",at=x,forced=False) for x in (1050,1200,3000)]
        self.assertEqual(score(events,[(0,1000,2000),(2000,3000,4000)],[])["correct"],2)

    def test_exclusive_mode(self):
        with patch.dict(os.environ,SRAVAANI_EN_FINAL="whisper"):
            with self.assertRaises(ValueError):
                Session(None,{})
        with patch.dict(os.environ,SRAVAANI_EN_FINAL="off",SRAVAANI_VERIFY_ENGLISH="0"):
            with self.assertRaises(ValueError):
                Session(None,dict(endpoint=["A","general"],mode="C",speaker="strict"))

    def test_lab_page_selection(self):
        with TemporaryDirectory() as root:
            path=Path(root)/"lab.html"
            for enabled in (False,True):
                build_page(path,18254,lab=True,endpoint=enabled)
                self.assertEqual("function endpointLab(" in path.read_text("utf8"),enabled)

    def test_private_review(self):
        engine=live_lab.LabEngine()
        engine.owner="one"
        engine.session=SimpleNamespace(config={"endpoint":["A","general"]},cards={1:{"id":1}},
                                       samples=32000,inventory={},started=0)
        with TemporaryDirectory() as root,patch.object(live_lab,"ROOT",Path(root)),patch.object(
                live_lab,"LOG",Path(root)/"legacy"):
            data=dict(id=1,marks=[22000,18000],tags=["merged"],expected="")
            engine.rate("one",data)
            path=Path(root)/".local-demo/phase6a/observations.jsonl"
            self.assertEqual(json.loads(path.read_text())["expected_samples"],[18000,22000])
            with self.assertRaises(ValueError):
                engine.rate("one",dict(data,marks=[32001]))
            with self.assertRaises(live_lab.server.ClientError):
                engine.rate("two",data)

    def test_intact_excludes_prior_merge(self):
        events=[dict(type="end",at=2500,forced=False)]
        result=score(events,[(0,1000,1500),(1500,2300,3000)],[])
        self.assertEqual(result["correct"],1)
        self.assertEqual(result["intact"],0)

    def test_premature_plus_expected_cut_is_not_intact(self):
        events=[dict(type="end",at=at,forced=False) for at in (500,1200)]
        result=score(events,[(0,1000,1500)],[(400,600)])
        self.assertEqual(result["correct"],1)
        self.assertEqual(result["intact"],0)

    def test_activation_rejects_injected_options(self):
        with patch.dict(os.environ,SRAVAANI_EN_FINAL="off",SRAVAANI_VERIFY_ENGLISH="0"):
            for endpoint in (None,["G","doctor"],["F",{}],["A","unknown"]):
                with self.assertRaises(ValueError):
                    Session(None,dict(endpoint=endpoint))
