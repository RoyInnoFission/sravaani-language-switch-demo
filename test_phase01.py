import json
import time
import unittest
from concurrent.futures import ThreadPoolExecutor, Future
from unittest.mock import Mock
import numpy as np

from benchmarks.phase01_metrics import score
from playback.live_server import ClientError, Engine
from playback.retention import Ledger
from playback.speech_check import CallerIdentity, SpeakerGuard
from playback.turn_routing import TurnStream, turn_speech_regions


class AudioTests(unittest.TestCase):
    def test_wrap_expiry_and_sessions(self):
        a, b = Ledger(7), Ledger(7)
        x = np.arange(27,dtype="<i2")
        for chunk in (x[:3], x[3:24], x[24:]):
            a.append(chunk.tobytes())
        self.assertEqual(a.recover(20,27), x[-7:].tobytes())
        with self.assertRaises(ValueError):
            a.recover(19,20)
        with self.assertRaises(ValueError):
            b.recover(0,1)
        with self.assertRaises(ValueError):
            b.append(b"x")

    def test_review_padding_clamped_to_available_samples(self):
        a = Ledger(12000)
        a.append(bytes(32000))
        self.assertEqual(a.context(4100,4200),(4000,8040))
        self.assertEqual(a.context(9000,14000),(5160,16000))
        with self.assertRaises(ValueError):
            a.context(0,4100)

    def test_interval_union_and_rejected_voice(self):
        a = Ledger()
        a.append(bytes(2000))
        for start,stop in [(50,250),(100,400),(500,900),(350,550),(50,250)]:
            a.ctc(start,stop)
        a.observe(0,1000,[dict(start=100,end=700)])
        a.resolve(1000,"overlap")
        self.assertEqual((a.forwarded,a.detected,a.reasons["overlap"]), (850,600,600))
        self.assertEqual(list(a.events),[(0,100,"no_vad"),(100,700,"overlap"),(700,1000,"no_vad")])
        self.assertNotIn("raw",json.loads(json.dumps(a.snapshot())))

    def test_delayed_retry_and_reorder(self):
        e = Engine()
        e.owner, e.touched = "one", time.monotonic()
        stream = e.stream = Mock(speaker_guard=None, audit=Ledger())
        def delayed(data,final):
            time.sleep(.02)
            stream.audit.append(data)
            return {}
        stream.feed.side_effect = delayed
        def send(seq):
            return e.request("audio","one",seq,b"ab",None)
        with self.assertRaises(ClientError):
            send(1)
        with ThreadPoolExecutor(2) as pool:
            replies = list(pool.map(send,[0,0]))
        self.assertEqual(stream.feed.call_count,1)
        self.assertEqual(stream.audit.recover(0,1),b"ab")
        self.assertEqual((stream.audit.duplicates,stream.audit.gaps),(1,1))
        self.assertEqual([r["retention"]["captured"] for r in replies],[1,1])

    def test_delayed_speaker_cannot_authorize(self):
        guard = SpeakerGuard(Mock(), CallerIdentity(isolate_caller=False), require_match=True)
        guard.future, guard.status, guard.turn = Future(), "pending", 1
        result = guard.decision(1,has_transcript=True)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["status"],"verification_pending")

    def test_synthetic_packet_boundaries_and_abrupt_stop(self):
        # A scripted detector, not a speech or language accuracy test.
        for reply,n in zip("হ্যাঁ|না|ঠিক আছে|আচ্ছা|বলুন|শুনছি".split("|"),[311,1601,2559,2561,4000,6401]):
            with self.subTest(reply=reply):
                x = np.r_[np.ones(n),np.zeros(48000),np.ones(n)*2].astype("<i2")
                model = Mock(languages=("bn","hi","en"))
                model.speech_regions.return_value = []
                stream = TurnStream(model)
                stream.audit = Ledger()
                for i in range(0,len(x),2560):
                    stream.feed(x[i:i+2560].tobytes())
                self.assertFalse(stream.feed(b"",final=True)["turns"])
                self.assertEqual(stream.audit.recover(0,len(x)),x.tobytes())
                self.assertEqual(stream.audit.detected,0)
                self.assertEqual(stream.audit.settled,len(x))

    def test_continuous_quiet_and_two_source_mix(self):
        t = np.arange(16000*35)
        for x in (np.sin(t*.08)*20, 1000*np.sin(t*.15)+500*np.cos(t*.22), np.zeros_like(t)):
            pcm = x.astype("<i2")
            a = Ledger()
            for i in range(0,len(t),319):
                a.append(pcm[i:i+319].tobytes())
            self.assertEqual(a.recover(0,len(t)),pcm.tobytes())

    def test_vad_grid(self):
        p = np.array([.4,.6]+[.01]*6)
        self.assertEqual(turn_speech_regions(p,4096),[])
        self.assertEqual(turn_speech_regions(p,4096,minimum=1),[dict(start=0,end=1024)])

    def test_independent_annotations(self):
        labels = dict(caller=[[2,8]],any_speech=[[2,9]],words=[[2,4],[6,8]],
                      short_reply=True,reference="হ্যাঁ না বলুন")
        s = score(10,[(2,7)],[(1,5)],"হ্যাঁ বলুন",labels)
        self.assertEqual(s["retention"],5/6)
        self.assertEqual(s["vad_miss"],.5)
        self.assertEqual(s["non_speech_fp"],1/3)
        self.assertTrue(s["first"])
        self.assertFalse(s["last"] or s["short_complete"])
        self.assertEqual(s["wer"],1/3)
        self.assertEqual(s["deletion"],1/3)
        self.assertEqual(score(10,[],[],"",{}),{})
