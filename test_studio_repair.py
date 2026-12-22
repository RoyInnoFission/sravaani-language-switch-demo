"""Negative controls for session and display behavior."""
from unittest import TestCase
from types import SimpleNamespace as NS
import numpy as np
from playback.reference_lock import ReferenceLock,ContinuityError


def state():
    ev=NS(anchors=tuple(dict(ecapa=np.ones(2)) for _ in range(2)),
          anchor_ids=(0,60000),sample=np.zeros(48000))
    return NS(role=NS(confirmed=True),ev=ev,pipe=NS(stream=None,force=True,ev=ev,count=0),
              activation=None,raw=b"abcd")


class Enrolled(TestCase):
    def test_lost_stream(self):
        s=state()
        lock=ReferenceLock(s)
        lock.check(s)
        s.activation=2
        s.pipe.stream=object()
        s.pipe.count=1
        lock.check(s)
        for _ in range(1000):
            s.ev.risk=True
            lock.check(s)
        s.pipe.stream=None
        with self.assertRaises(ContinuityError):
            lock.check(s)

    def test_no_enrollment_replacement(self):
        for item in ("sample","anchors"):
            s=state()
            lock=ReferenceLock(s)
            setattr(s.ev,item,None)
            with self.assertRaises(ContinuityError):
                lock.check(s)
        s=state()
        lock=ReferenceLock(s)
        with self.assertRaises(ValueError):
            s.ev.anchors[0]["ecapa"][0]=4
        s.role.confirmed=False
        with self.assertRaises(ContinuityError):
            lock.check(s)

    def test_strong_frame_cannot_override_local_conflicts(self):
        from playback.caller_review import corroborate
        from test_phase7b import fake_bank
        bank=fake_bank()
        bank.anchors=(dict(ecapa=np.array([.8]),wespeaker=np.array([.8])),)*2
        bank.enc.compare=lambda *args:({"ecapa":[.6,.6],"wespeaker":[.6,.6]},True)
        s=NS(ev=bank,extracted=bytes(64000))
        def tile(a,b,value):
            return dict(start=a,end=b,scores={k:[value,value] for k in ("ecapa","wespeaker")})
        def passed(*probes):
            return corroborate(s,dict(speaker=dict(probes=probes)))
        self.assertTrue(passed(tile(0,16000,.72),tile(16000,32000,.60)))
        self.assertFalse(passed(tile(0,8000,.72),tile(8000,32000,.40)))
        self.assertFalse(passed(tile(0,24000,.99),tile(24000,32000,.19)))
        self.assertFalse(passed(tile(0,8000,float("nan"))))

    def test_activation_clock(self):
        s=state()
        lock=ReferenceLock(s)
        s.pipe.stream=object()
        s.pipe.count=1
        s.activation=1
        with self.assertRaises(ContinuityError):
            lock.check(s)

    def test_preview_never_uses_pre_activation_audio(self):
        from playback.caller_review import preview_supported
        from test_phase7b import fake_bank
        s=NS(ev=fake_bank(),cursor=0,activation=12000,routed=bytes(28000),raw=bytes(28000))
        s.ev.anchors=(1,2)
        self.assertFalse(preview_supported(s))
