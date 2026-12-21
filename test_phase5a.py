from concurrent.futures import Future
from collections import deque
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import numpy as np

from playback import ablation as a


def options(kind="ecapa", mode="on", trusted=None):
    return dict(encoder=kind,isolation=mode,trusted=trusted or [])


class TestAblation(TestCase):
    def test_options(self):
        for enc,iso in a.PRESETS.values():
            a.validate(options(enc,iso))
        for o in [options("native","off"),options("missing"),options(trusted=[[5,1]]),
                  options(trusted=[[1,181]]),options(trusted=[None]),options(trusted=[["0",4]])]:
            with self.assertRaises(ValueError):
                a.validate(o)

    def test_tiles(self):
        parts=list(a.tiles([dict(start=12,end=64013),dict(start=65000,end=66000,tentative=True)]))
        self.assertEqual(len(parts),4)
        self.assertEqual(sum(y-x for x,y,_ in parts),65001)
        self.assertLessEqual(max(y-x for x,y,_ in parts),32000)
        self.assertTrue(parts[-1][-1])

    def test_one_match_cannot_cover_other_speech(self):
        p=dict(turn=0,start=0,end=5,clean=True,match=True,version=1)
        q=dict(p,start=5,end=10)
        self.assertEqual(a.decision([p,q],10,1),("all_windows_match",100))
        for change,expected in [(dict(version=0),"incomplete_coverage"),(dict(match=False),"speaker_conflict"),
                                (dict(turn=2),"invalid_clock"),(dict(start=4),"invalid_clock"),
                                (dict(overlap=True),"overlap"),(dict(match=None),"unscored")]:
            self.assertEqual(a.decision([p,dict(q,**change)],10,1)[0],expected)
        self.assertEqual(a.decision([p],10,1),("incomplete_coverage",50))

    def test_single_policy(self):
        self.assertIsNone(a.negative_limit([],"ecapa"))
        pairs=[dict(kind="different",A=.4,B=.1),dict(kind="different",A=.5,B=.3),
               dict(kind="same",A=.99,B=.99)]
        self.assertEqual(a.negative_limit(pairs,"ecapa"),.5)
        self.assertEqual(a.negative_limit(pairs,"wespeaker"),.3)
        enc=a.Encoders.__new__(a.Encoders)
        enc.kind,enc.verifier,enc.limit="ecapa",None,.5
        def vec(x):
            return dict(ecapa=np.array([x]))
        self.assertFalse(enc.compare([vec(.5),vec(.9)],vec(1),9000)[1])
        enc.limit=None
        self.assertFalse(enc.consistent(vec(1),vec(1)))

    @patch("playback.ablation.VoiceEncoder")
    @patch("playback.ablation.ort.InferenceSession")
    def test_disabled_models(self,load,we):
        for name,count,second in [("native",0,0),("ecapa",2,0),("wespeaker",1,1)]:
            with patch("playback.ablation.lab.ROOT",new=a.DIR):
                a.Encoders(name,a.Profile())
            self.assertEqual((load.call_count,we.call_count),(count,second))
            load.reset_mock()
            we.reset_mock()

    def evidence(self,intervals,kind="ecapa"):
        model=Mock()
        model.speech_regions.side_effect=lambda x:[dict(start=0,end=len(x))]
        with patch("playback.ablation.Encoders") as fake:
            enc=fake.return_value
            enc.kind=kind
            enc.inspect_guard.return_value=({},0,1,0,False,SimpleNamespace(solo=[(0,16000)]))
            enc.consistent.return_value=True
            enc.compare.return_value=({},True)
            return a.Evidence(model,options(kind,trusted=intervals),a.Profile())

    def inspect(self,e,t,n=16000):
        return e.inspect(t,t*16000,np.zeros(n,dtype="<i2"),a.CLOCK())

    def test_recheck_excludes_enrollment(self):
        e=self.evidence([[1,3]])
        for i in range(3):
            self.assertFalse(self.inspect(e,i)["accepted"])
        self.assertEqual(e.anchor_ids,(1,2))
        self.assertEqual(e.retrospective,[dict(turn=0,review="all_windows_match")])
        self.assertTrue(self.inspect(e,3)["accepted"])
        with self.assertRaises(ValueError):
            self.inspect(e,3)
        self.assertEqual(self.evidence([]).anchor_ids,())

    def test_untrusted_opening_and_short(self):
        e=self.evidence([])
        for i in range(8):
            self.inspect(e,i)
        self.assertEqual(len(e.held),6)
        self.assertFalse(e.candidates)
        self.assertIsNone(e.sample)
        e.anchors=({}, {})
        p=self.inspect(e,8,4400)
        self.assertEqual(p["status"],"incomplete_coverage")
        self.assertEqual(p["probes"][0]["skip"],"short")

    def test_mixed_enrollment_blocked(self):
        e=self.evidence([[0,4]])
        e.enc.inspect_guard.return_value=({},.3,1,.12,False,SimpleNamespace(solo=[]))
        self.inspect(e,0,48000)
        self.assertFalse(e.candidates)
        self.assertIsNone(e.sample)
        self.assertTrue(e.risk)

    def test_native_never_verifies(self):
        e=self.evidence([[0,4]],"native")
        self.assertFalse(self.inspect(e,0,48000)["accepted"])
        self.assertEqual(len(e.sample),48000)
        self.assertEqual(self.inspect(e,3)["status"],"native_unverified")
        e.enc.inspect_guard.assert_not_called()

    def test_conditional_flush(self):
        e=self.evidence([])
        e.opts["isolation"]="conditional"
        e.sample=np.ones(48000)
        e.vox=Mock()
        stream=e.vox.stream.return_value
        stream.push.side_effect=lambda x:x[:-2]
        stream.flush.return_value=np.zeros(2)
        pipe=a.Isolation(e)
        x=bytes(320)
        self.assertEqual(pipe.feed(x,final=False,between_turns=True),x)
        e.risk=True
        self.assertEqual(pipe.feed(x,final=False,between_turns=False),x)
        self.assertEqual(len(pipe.feed(x,final=False,between_turns=True)),316)
        e.risk=False
        self.assertEqual(len(pipe.feed(x,final=True,between_turns=True)),324)
        self.assertEqual((pipe.count,pipe.pending),(1,0))

    def test_late_wrong_turn_is_held(self):
        s=a.AblationSession.__new__(a.AblationSession)
        future=Future()
        card=dict(id=1,sample_start=20,text="test")
        s.pending=deque([(card,future)])
        s.opening=deque(maxlen=6)
        self.assertFalse(s.drain(False))
        future.set_result(dict(turn=10,accepted=True))
        self.assertTrue(s.drain(True)[0]["held"])
        self.assertEqual(card["speaker"]["status"],"analysis_error")
