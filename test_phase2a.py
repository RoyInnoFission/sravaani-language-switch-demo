"""Synthetic invariants only. No local audio or model weights are required."""
from concurrent.futures import Future, ThreadPoolExecutor
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from benchmarks.phase2a import summarize, trusted
from playback.speech_check import CallerIdentity, MIN_BRIEF_PROBE, MIN_PROBE
from playback.verification_shadow import Draft, Provisional, ShadowGuard, window


class SchedulingTests(unittest.TestCase):
    def guard(self, budget=100, ready=False):
        checks = Mock()
        checks.inspect_async.return_value = Future()
        caller = CallerIdentity(isolate_caller=False,verifier=Mock())
        if ready:
            caller.reference = object()
        guard = ShadowGuard(checks,caller,budget)
        guard.turn = 1
        return guard

    def close(self, guard, length, eos=True):
        x = np.arange(length,dtype="<i2")
        guard.close_probe(1,x,[dict(start=0,end=length)],42,eos,"test")
        return x

    def test_eos_submits_exact_buffer_only_once(self):
        g = self.guard(0)
        x = self.close(g,MIN_PROBE)
        self.close(g,MIN_PROBE)
        g.checks.inspect_async.assert_called_once_with(x.tobytes(),enrolling=True)
        self.assertEqual((g.probe_size,g.probe_start,g.probe_end),(MIN_PROBE,42,42+MIN_PROBE))

    def test_floors_and_baseline(self):
        for ready,n in ((False,MIN_PROBE),(True,MIN_BRIEF_PROBE)):
            g = self.guard(0,ready)
            self.close(g,n-1)
            self.close(g,n,False)
            self.assertFalse(g.checks.inspect_async.called)
            self.close(g,n)
            self.assertTrue(g.checks.inspect_async.called)
        g = self.guard(None)
        self.close(g,MIN_PROBE)
        self.assertFalse(g.checks.inspect_async.called)

    def test_gaps_are_not_voiced_or_removed(self):
        x = np.arange(13000,dtype="<i2")
        regions = [dict(start=0,end=5000),dict(start=8000,end=13000)]
        self.assertEqual(window(x,regions),(0,len(x),10000))
        g = self.guard(0)
        g.close_probe(1,x,regions,0,True,"ok")
        self.assertEqual(g.checks.inspect_async.call_args.args[0],x.tobytes())

    def test_worker_occupied_not_timeout(self):
        g = self.guard()
        g.checks.inspect_async.return_value = None
        self.close(g,MIN_PROBE)
        self.assertEqual(g.stats["eos_busy"],1)
        self.assertEqual(g.stats["deadline"],0)

    def test_timeout_cannot_authorize_or_leak_to_next_turn(self):
        g = self.guard(100)
        self.close(g,MIN_PROBE)
        self.assertEqual(g.stats["deadline"],1)
        self.assertFalse(g.decision(1,has_transcript=True)["accepted"])
        future = g.future
        g.reset_turn()
        future.set_result((np.zeros(192),0.,1.))
        g.collect()
        self.assertEqual(g.evidence,[])

    def test_completed_worker_does_not_wait_full_budget(self):
        g = self.guard(500)
        f = g.checks.inspect_async.return_value
        f.set_result((np.ones(192),0.,1.))
        self.close(g,MIN_PROBE)
        self.assertEqual(len(g.evidence),1)
        self.assertFalse(g.stats["deadline"])

    def test_budget_passed_to_wait(self):
        for ms in (0,100,200,300,500):
            g = self.guard(ms)
            with patch("playback.verification_shadow.wait",return_value=(set(),set())) as wait:
                self.close(g,MIN_PROBE)
                if ms:
                    wait.assert_called_once_with([g.future],timeout=ms/1000)
                else:
                    wait.assert_not_called()

    def test_reference_exclusions(self):
        v = Mock()
        a = Mock(key="a-1",length=16000,clean=True)
        b = Mock(key="b-2",length=16000,clean=True)
        self.assertFalse(trusted(a,b,v))
        self.assertFalse(trusted(a,a,v))
        b.key = "a-2"
        b.clean = False
        self.assertFalse(trusted(a,b,v))

    def test_percentile_summary(self):
        result = summarize([({"clips":1},(20,420)),({"clips":1},(40,840))],2,1)
        self.assertEqual(result["clips"],2)
        self.assertEqual(result["finish_ms"],[30,39])
        self.assertEqual(result["cpu_pct"],50)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.owner = object()
        self.buf = Provisional(self.owner,limit=2,ttl=10)

    def draft(self,i):
        return Draft(self.owner,i,0,8000,8000,bytes(16000),"private draft")

    def test_owner_and_duplicate_replay(self):
        d = self.draft(0)
        self.assertNotIn("private draft",repr(d))
        self.assertFalse(Provisional(object()).hold(d))
        self.assertTrue(self.buf.hold(d))
        self.assertFalse(self.buf.hold(d))
        f = Mock(return_value=True)
        self.assertEqual(self.buf.reconsider(object(),[1,2],f),(0,0))
        self.assertEqual(self.buf.reconsider(self.owner,[1,1],f),(0,0))
        self.assertFalse(f.called)
        self.assertEqual(self.buf.reconsider(self.owner,[1,2],f),(1,1))
        self.assertEqual(self.buf.reconsider(self.owner,[1,2],f),(0,0))
        self.assertFalse(self.buf.hold(d))
        f.assert_called_once_with(d.pcm,d.voiced)

    def test_eviction_and_disjoint_anchors(self):
        for i in range(3):
            self.buf.hold(self.draft(i))
        self.assertEqual(self.buf.reconsider(self.owner,[1,2],Mock()),(0,0))

    def test_expiry_and_shutdown(self):
        self.buf.hold(self.draft(0))
        with patch("playback.verification_shadow.monotonic",return_value=time.monotonic()+12):
            self.assertEqual(self.buf.reconsider(self.owner,[1,2],Mock()),(0,0))
        self.buf.clear()
        self.assertFalse(self.buf.hold(self.draft(1)))

    def test_concurrent_recovery_consumes_once(self):
        self.buf.hold(self.draft(1))
        with ThreadPoolExecutor(2) as pool:
            outcomes = list(pool.map(lambda _:self.buf.reconsider(self.owner,[2,3],lambda *_:True),
                                     range(2)))
        self.assertEqual(sorted(outcomes),[(0,0),(1,1)])
