"""No role labels, voices, or model assets required."""
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from benchmarks.phase7a import config
from playback.integrated import Bank, Integrated, BLOCK, pcm, span_source
from run_live_test import build_page


def probe(n,over=0):
    return ({},over,1.,0.,False,NS(solo=[(0,n)]))


def bank():
    b=Bank.__new__(Bank)
    b.enc=NS(inspect_guard=lambda data,**kw:probe(len(data)//2),
             consistent=lambda a,b:True,compare=lambda a,b,n:({},False))
    b.anchors=()
    b.until=0
    b.audit=[]
    b.recurring=False
    b.unassigned=deque(maxlen=6)
    b.candidates=deque(maxlen=6)
    b.sample=None
    b.model=NS(speech_regions=lambda x:[dict(start=0,end=len(x))])
    return b


def stream(arm="H4"):
    s=Integrated.__new__(Integrated)
    s.arm=arm
    s.config=config(arm,[])
    s.stream=NS(open_turn=False)
    s.raw=bytearray()
    s.extracted=bytearray()
    s.routed=bytearray()
    s.activation=None
    s.max_pending=0
    s.cursor=0
    s.blocks=[]
    s.ev=bank()
    s.pipe=NS(stream=True,feed=lambda data,**kw:data)
    return s


def push(s,x,final=False):
    data=x.astype("<i2").tobytes()
    s.raw.extend(data)
    s.route7(data,final)


class TestEnrollment(TestCase):
    def test_unknown_recurring_voice_never_promoted(self):
        b=bank()
        for i in range(10):
            b.observe_interval(np.ones(48000),48000*i,False)
        self.assertTrue(b.recurring)
        self.assertFalse(b.anchors)
        self.assertIsNone(b.sample)
        self.assertEqual(len(b.unassigned),6)
        self.assertFalse(bank().recurring)

    def test_confirmation_disjoint_and_frozen(self):
        b=bank()
        b.observe_interval(np.ones(18000),0,True)
        self.assertFalse(b.anchors)
        self.assertIsNone(b.sample)
        with self.assertRaises(ValueError):
            b.observe_interval(np.ones(48000),17000,True)
        b.observe_interval(np.ones(48000),20000,True)
        self.assertEqual(b.anchor_ids,(0,20000))
        self.assertEqual(len(b.sample),48000)
        b.observe_interval(np.ones(60000)*2,70000,True)
        self.assertEqual(b.anchor_ids,(0,20000))
        self.assertTrue(np.all(b.sample==1/32768))

    def test_contaminated_and_short_samples(self):
        b=bank()
        b.observe_interval(np.ones(6300),0,True)
        b.enc.inspect_guard=lambda data,**kw:probe(len(data)//2,.19)
        b.observe_interval(np.ones(50000),6300,True)
        self.assertFalse(b.candidates)
        self.assertIsNone(b.sample)

    def test_disagreement_cannot_create_anchors(self):
        b=bank()
        b.enc.consistent=lambda a,b:False
        for i in range(2):
            b.observe_interval(np.ones(48000),i*48000,True)
        self.assertFalse(b.anchors)
        self.assertIsNone(b.sample)

    def test_no_trust_on_live_or_invalid_replay(self):
        for values in ([[2,4],[1,3]],[[0,181]],[[1,1]],[[0,float("nan")]]):
            with self.assertRaises(ValueError):
                Integrated(None,config("H3",values))
        for change in (dict(replay=False),dict(integrated=["H0",[[0,3]]]),
                       dict(endpoint=["F","general"]),dict(integrated=["H9",[]])):
            with self.assertRaises(ValueError):
                Integrated(None,{**config("H3",[[0,3]]),**change})


class TestClock(TestCase):
    def test_no_raw_reread_on_shadow_end(self):
        s=stream("H2")
        s.ev=None
        s.raw.extend(bytes(1000))
        s.activation=100
        s.extracted_read=Mock(return_value="")
        c=dict(end=500/16000,text="shadow",boundary={},id=1,possible_correction_of=2)
        s.review_card(c)
        s.extracted_read.assert_called_once_with(100,500)
        self.assertTrue(c["boundary"]["empty"] and c["boundary"]["raw_shadow_text"])
        self.assertEqual(c["text"],"")
        self.assertEqual(c["recognition"],"VoxLock")
        self.assertEqual(c["endpoint_source"],"raw")
        self.assertNotIn("possible_correction_of",c)

    def test_presence_is_never_action_authority(self):
        s=stream("H3")
        s.activation=0
        s.ev.anchors=(1,2)
        s.ev.anchor_ids=(1,2)
        s.ev.inspect=lambda *args:dict(accepted=True,status="all_windows_match")
        c=dict(id=1,text="words",end=1,boundary=None)
        s.review_card(c)
        self.assertTrue(c["speaker"]["presence"])
        self.assertFalse(c["speaker"]["accepted"])
        self.assertTrue(c["held"])

    def test_delayed_vox_and_partial_block(self):
        for arm in ("H2","H3","H4"):
            s=stream(arm)
            pending=bytearray()
            def lag(data,final,between_turns):
                pending.extend(data)
                n=len(pending) if final else max(0,len(pending)-768)
                out=bytes(pending[:n])
                del pending[:n]
                return out
            s.pipe.feed=lag
            x=np.arange(2*BLOCK+73,dtype="<i2")
            for i in range(0,len(x),2560):
                push(s,x[i:i+2560])
            self.assertLessEqual(s.max_pending,BLOCK+384)
            push(s,np.empty(0),True)
            np.testing.assert_array_equal(pcm(s.routed),x)
            if arm=="H4":
                self.assertEqual([r["start"] for r in s.blocks],[0,BLOCK,2*BLOCK])
            s.discard_audio()
            self.assertFalse(s.raw or s.routed or s.extracted)

    def test_incomplete_flush_and_overshoot_raise(self):
        for out in (b"",bytes(22)):
            s=stream()
            s.pipe.feed=lambda *a,**kw:out
            with self.assertRaises(ValueError):
                push(s,np.ones(10),True)

    def test_veto_preserves_clock_and_unmasked_extraction(self):
        s=stream()
        s.ev.anchors=(1,2)
        push(s,np.ones(BLOCK))
        self.assertFalse(pcm(s.routed).any())
        self.assertTrue(pcm(s.extracted).all())
        self.assertEqual(s.blocks[-1]["reason"],"nonmatch veto")

    def test_uncertainty_never_restores_raw_or_discards_extraction(self):
        b=bank()
        b.anchors=(1,2)
        x=np.ones(BLOCK)
        y=x*2
        b.enc.inspect_guard=lambda data:probe(len(data)//2,.5)
        self.assertIs(b.gate(x,y,0)[0],y)
        b.enc.compare=lambda *args:({},True)
        self.assertIs(b.gate(x,y,0)[0],y)
        self.assertIs(b.gate(x[:500],y,0)[0],y)

    def test_provenance(self):
        self.assertEqual(span_source(0,20,None),"raw")
        self.assertEqual(span_source(0,20,20),"raw")
        self.assertEqual(span_source(10,20,10),"VoxLock")
        self.assertEqual(span_source(0,20,10),"raw then VoxLock")

    def test_opt_in(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"test.html"
            for enabled in (True,False):
                build_page(p,18254,lab=True,endpoint=True,integrated=enabled)
                html=p.read_text("utf8")
                self.assertEqual("function integratedLab(" in html,enabled)
                self.assertIn("Hybrid Bengali conversational endpoint",html)
