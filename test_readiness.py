import unittest
from playback.caller_review import classify, Designation


class Review(unittest.TestCase):
    def test_clock_and_coverage(self):
        c=dict(text="ok",speaker=dict(status="all_windows_match",presence=True,probes=[dict(start=20)]),
               boundary=dict(offset=50,forced=False),recognition="raw then VoxLock")
        self.assertEqual(classify(c,20,True),"complete")
        self.assertEqual(classify(c,21,True),"unassigned")
        self.assertEqual(classify(c,20,False),"unassigned")
        c["speaker"]["status"]="overlap"
        self.assertEqual(classify(c,20,True),"conflict")
        c["speaker"]["status"]="incomplete_coverage"
        self.assertEqual(classify(c,20,True),"uncertain")
        c["text"]=" "
        self.assertEqual(classify(c,20,True),"empty")

    def test_no_first_voice(self):
        d=Designation()
        with self.assertRaises(ValueError):
            d.confirm(None)

    def test_private_dialogue(self):
        from playback.rehearsal import Rehearsal
        sim=Rehearsal()
        for slot,old,new in (("doctor","Dr A","Dr B"),("datetime","Monday","Tuesday")):
            self.assertEqual(sim.ask("Confirm?",slot),slot)
            sim.hear(old)
            self.assertTrue(sim.interrupted)
            self.assertFalse(sim.playing)
            self.assertIn("confirm",sim.observe(old,"complete"))
            self.assertIn("confirm",sim.observe(new,"complete"))
            self.assertEqual(sim.revisions[-2:],[(slot,old),(slot,new)])
        for state in ("conflict","uncertain","empty","unassigned"):
            self.assertIn("repeat",sim.observe("yes",state))
        self.assertEqual(len(sim.revisions),4)
        sim.ask("Please confirm")
        for _ in range(2):
            sim.observe("yes","complete")
        self.assertEqual(len(sim.revisions),6)
        self.assertFalse(Rehearsal().revisions)

    def test_telephone_clock(self):
        import numpy as np
        from benchmarks.telephone_stress import compand
        for n in (15999,16000):
            self.assertTrue(np.array_equal(compand(np.zeros(n,dtype="<i2")),np.zeros(n)))

    def test_forced_empty_after_decoder_release(self):
        from unittest.mock import patch
        from playback.studio import Studio, Protected
        from playback.rehearsal import Rehearsal
        s=Studio.__new__(Studio)
        s.stream=s.activation=None
        s.routed=b""
        s.dialogue=Rehearsal()
        s.events=[]
        s.role=Designation()
        for word,result in (("","empty"),("word","unassigned")):
            card=dict(sample_end=60,boundary=dict(forced=True),text=word,speaker={})
            with patch.object(Protected,"feed",return_value=dict(draft="",cards=[card])):
                self.assertEqual(s.feed(b"",True)["cards"][0]["state"],result)
        self.assertEqual(len(s.events),2)

    def test_owner_and_gap(self):
        from unittest.mock import Mock
        from playback.studio import Shared,Studio
        engine=Shared()
        engine.session=Mock(spec=Studio)
        engine.owner="a"
        engine.stream=True
        engine.session.ev=None
        with self.assertRaises(ValueError):
            engine.studio("release","b",0,b"")
        self.assertEqual(engine.owner,"a")
        with self.assertRaises(ValueError):
            engine.studio("audio","a",3,b"xx")
        self.assertIsNone(engine.session)
        self.assertIsNone(engine.owner)

    def test_both_channels_required(self):
        from types import SimpleNamespace as NS
        from unittest.mock import Mock
        from test_phase7b import fake_bank
        from playback.caller_review import corroborate
        bank=fake_bank()
        raw={"ecapa":[.3,.4],"wespeaker":[.5,.6]}
        import numpy as np
        bank.anchors=(dict(ecapa=np.array([.5]),wespeaker=np.array([.5])),)*2
        bank.enc.compare=Mock(return_value=({"ecapa":[.4,.5],"wespeaker":[.6,.6]},True))
        s=NS(ev=bank,extracted=bytes(16000))
        c=dict(speaker=dict(probes=[dict(start=0,end=8000,scores=raw)]))
        self.assertTrue(corroborate(s,c))
        raw["ecapa"]=[.21,.22]
        self.assertFalse(corroborate(s,c))
        raw["ecapa"]=[.3,.4]
        raw["wespeaker"][1]=.05
        self.assertFalse(corroborate(s,c))
        raw["wespeaker"][1]=.5
        bank.enc.compare.return_value=({},False)
        self.assertFalse(corroborate(s,c))
        s.extracted=bytes(8000)
        self.assertFalse(corroborate(s,c))
