"""Offline safety and signal-path regression fixtures. No model files or patient data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from benchmarks.phase7b_context import QUESTIONS, options
from playback.preservation import Opening, Protected, context, residual, trim
from playback.integrated import Integrated
from playback.preservation_review import review_status
from run_live_test import build_page


def fake_bank(overlap=0.,cos=.9,agree=True):
    vec=dict(wespeaker=np.array([cos]))
    def inspect(data,**kw):
        return vec.copy(),overlap,1,0,False,NS(solo=[(0,len(data)//2)])
    enc=NS(consistent=lambda a,b:agree,inspect_guard=inspect)
    return NS(model=NS(speech_regions=lambda x:[dict(start=0,end=len(x))]),
              enc=enc,anchors=(),sample=None,until=0)


class TestPriorContext(TestCase):
    def test_question_mapping(self):
        for kind in QUESTIONS:
            with self.subTest(kind=kind):
                self.assertEqual(context(*options("inferred",kind))[0],kind)
                self.assertEqual(context(*options("explicit",kind))[0],kind)
                self.assertEqual(context(*options("unknown",kind))[0],"general")
                self.assertNotEqual(context(*options("incorrect",kind))[0],kind)

    def test_slot_priority_and_ambiguity(self):
        q="Doctor appointment কোন তারিখে?"
        self.assertEqual(context("auto","phone",q,"")[0],"general")
        self.assertEqual(context("auto","phone",q,"datetime")[0],"datetime")
        self.assertEqual(context("auto","phone","please CONFIRM","")[0],"confirmation")
        self.assertEqual(context("auto","phone","","")[0],"general")
        self.assertEqual(context("unknown","doctor",q,"datetime")[0],"general")

    def test_invalid_context(self):
        for args in [("auto","label","",""),("manual","general","x"*301,""),
                     ("auto","general","","unknown"),("replay","phone","","")]:
            with self.assertRaises(ValueError):
                context(*args)

    def test_isolated_launcher(self):
        with TemporaryDirectory() as root:
            for enabled in (False,True):
                p=Path(root)/"lab.html"
                build_page(p,18254,lab=True,endpoint=True,integrated=True,preservation=enabled)
                self.assertEqual("function preservationLab(" in p.read_text("utf8"),enabled)


class TestPromptedOpening(TestCase):
    def setUp(self):
        self.x=np.ones(50000,dtype="<i2")
        self.b=fake_bank()

    def test_two_nonoverlapping_answers(self):
        auto=Opening(True)
        auto.consider(self.b,self.x,0)
        self.assertFalse(self.b.anchors)
        self.assertIsNone(self.b.sample)
        auto.consider(self.b,self.x,65000)
        self.assertTrue(auto.ready)
        self.assertEqual(self.b.anchor_ids,(0,65000))
        self.assertEqual(self.b.until,115000)
        self.assertEqual(len(self.b.sample),48000)
        auto.consider(self.b,self.x*3,130000)
        self.assertEqual(self.b.anchor_ids,(0,65000))

    def test_consistency_without_role_is_insufficient(self):
        auto=Opening(False)
        for i in range(3):
            auto.consider(self.b,self.x,50000*i)
        self.assertFalse(auto.ready or self.b.anchors)
        self.assertIn("unknown",auto.reason)

    def test_contamination_and_disagreement(self):
        for b in [fake_bank(.19),fake_bank(cos=.2),fake_bank(agree=False)]:
            auto=Opening(True)
            auto.consider(b,self.x,0)
            auto.consider(b,self.x,60000)
            self.assertFalse(auto.ready or b.anchors)
            self.assertIsNone(b.sample)

    def test_no_recycled_evidence(self):
        for first,offset in [(self.x[:47000],60000),(self.x,49000),(self.x[:6000],60000)]:
            auto=Opening(True)
            auto.consider(self.b,first,0)
            auto.consider(self.b,self.x,offset)
            self.assertFalse(auto.ready or self.b.anchors)

    def test_no_third_turn_replacement(self):
        auto=Opening(True)
        auto.consider(self.b,self.x[:7000],0)
        for i in range(1,4):
            auto.consider(self.b,self.x,60000*i)
        self.assertFalse(self.b.anchors)
        self.assertIn("insufficient solo evidence",auto.reason)


class TestProtection(TestCase):
    def test_repeated_regions_for_i4(self):
        c=dict(status="quarantine · consistent speaker conflict",activity=[[10,10000]])
        self.assertEqual(review_status("I1",c),c["status"])
        self.assertFalse(review_status("I4",c).startswith("quarantine"))
        c["activity"].append([11000,19000])
        self.assertEqual(review_status("I4",c),c["status"])

    def test_no_short_or_low_power_quarantine(self):
        for probes in [[],[dict(skip="short")],[dict(clean=False,match=False)],
                       [dict(clean=True,match=True)],[dict(clean=True,match=False),dict(skip="short")]]:
            self.assertNotIn("quarantine",residual(probes,True,False,.01,False,[]))

    def test_hold_and_overlap(self):
        p=[dict(clean=True,match=False)]
        self.assertIn("quarantine",residual(p,True,False,9.,True,[(0,5)]))
        self.assertIn("opening",residual(p,False,False,9.,True,[]))
        self.assertIn("empty",residual(p,True,True,None,None,[]))
        self.assertIn("mixture",residual([dict(overlap=True)],True,False,None,None,[]))

    def test_tail_does_not_modify_pcm_or_prior_regions(self):
        rows=[dict(start=0,end=15000),dict(start=16300,end=42000)]
        self.assertEqual(trim(rows,1000,(20000,44000))[-1]["end"],19000)
        self.assertEqual(rows[-1]["end"],42000)
        for veto in (None,(12000,44000),(20000,40000),(50000,60000)):
            self.assertIs(trim(rows,1000,veto),rows)

    def test_unobserved_tail_cannot_inherit_a_veto(self):
        s=Protected.__new__(Protected)
        s.variant="I2"
        s.ev=fake_bank()
        s.ev.anchors=(1,2)
        s.ev.enc.compare=lambda *args:({},False)
        s.local=s.ev.model
        s.raw=s.extracted=s.routed=bytearray(2*(30720+1200))
        s.checked=s.activation=s.streak=0
        s.previous_support=True
        with patch.object(Integrated,"route7"):
            s.route7(b"",False)
        self.assertEqual(s.veto,(0,30720))

    def test_resumed_region_survives(self):
        rows=[dict(start=0,end=24000),dict(start=45000,end=55000)]
        self.assertIs(trim(rows,0,(16000,44000)),rows)

    def test_confirmed_conflict_reset_cannot_replace_words(self):
        s=Protected.__new__(Protected)
        s.variant="I1"
        s.raw=s.routed=s.extracted=bytearray(np.ones(16000,dtype="<i2").tobytes())
        s.activation=0
        s.auto=None
        s.ev=fake_bank()
        s.ev.anchors=(1,2)
        s.ev.enc.compare=lambda *args:({},False)
        s.trims=set()
        s.local=s.ev.model
        s.drafts={15500:(("draft",),(4,2.5))}
        s.review_counts={"quarantine · consistent speaker conflict":0}
        s.extracted_read=Mock(return_value="different")
        c=dict(held=True,text="original",sample_start=0,sample_end=16000,
               boundary=dict(offset=15500),speaker=dict(probes=[dict(start=0,end=16000,clean=True,match=False)]))
        with patch.object(Integrated,"review_card"):
            s.review_card(c)
        self.assertTrue(c["held"])
        self.assertEqual(c["text"],"original")
        self.assertFalse(c["residual"]["reset_agreement"])
        self.assertTrue(c["residual"]["extracted_conflict"])
        self.assertFalse(s.drafts)
