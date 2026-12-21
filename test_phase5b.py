"""No microphone or private recordings required."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from playback.ablation import Profile, decision
from playback.realtime import Risk, Trace, Watched, create


def make_trace(arm="D",pipe=None):
    model=NS(asr=Mock())
    model.asr.emissions.return_value=np.zeros((1,2))
    stream=NS(model=model,base=0,turn_id=1,caption=NS(),caller_audio=pipe)
    return Trace(stream,Profile(),arm)


class Delayed:
    def __init__(self):
        self.tail=np.zeros(0,dtype="f")

    def push(self,x):
        full=np.concatenate([self.tail,x])
        self.tail=full[-384:]
        return full[:-384]

    def flush(self):
        return self.tail


def risk():
    ev=NS(profile=Profile(),anchors=({},{}),opts={"isolation":"on"},sample=np.ones(48000),
          vox=Mock(),risk=False,enc=Mock())
    ev.vox.stream.side_effect=lambda _:Delayed()
    pipe=Risk(ev)
    pipe.assess=Mock(return_value="clean")
    return pipe


class TestRealtime(TestCase):
    def test_precise_span_reuse(self):
        t=make_trace()
        t.record(20,"raw")
        for kind in ["caption","span"]:
            t.emissions(kind,0,10,bytes(20))
        self.assertEqual(t.stream.model.asr.emissions.call_count,1)
        self.assertTrue(t.events[1]["cache"])
        # Equal lengths do not imply identical audio, turn, range or routing.
        t.emissions("span",0,10,b"x"*20)
        t.emissions("span",1,11,bytes(20))
        t.stream.turn_id=2
        t.emissions("span",0,10,bytes(20))
        t.fallback="matched_original"
        t.emissions("span",0,10,bytes(20))
        self.assertEqual(t.stream.model.asr.emissions.call_count,5)
        self.assertEqual(t.events[-1]["fallback"],"matched_original")

    def test_unchanged_reference_does_not_reuse(self):
        t=make_trace("A")
        for _ in range(2):
            t.emissions("span",0,10,bytes(20))
        self.assertEqual(t.stream.model.asr.emissions.call_count,2)
        self.assertEqual(t.count["duplicate"],1)

    def test_clock_and_sources(self):
        t=make_trace()
        t.received=100
        t.record(40,"raw")
        t.record(55,"VoxLock")
        t.balance(False)
        with self.assertRaises(ValueError):
            t.balance(True)
        t.record(5,"VoxLock")
        t.balance(True)
        self.assertEqual(t.route(35,55),[dict(source="raw",start=35,end=40),
                                         dict(source="VoxLock",start=40,end=55)])
        t.record(1,"raw")
        with self.assertRaises(ValueError):
            t.balance(False)

    def test_neural_and_buffer_distinct(self):
        t=make_trace()
        vl=NS(chunk=Mock())
        s=NS(vl=vl,push=lambda x:x[:0])
        def flush():
            s.vl.chunk.run(None,{})
            return np.zeros(128)
        s.flush=flush
        w=Watched(s,t)
        w.push(np.ones(128))
        w.flush()
        self.assertEqual([t.count[k] for k in ("push","flush","neural","buffer","extracted")],
                         [1,1,1,1,128])
        self.assertIsNot(s.vl,vl)

    def test_first_intrusion_and_tail(self):
        p=risk()
        p.assess.side_effect=["clean","speaker conflict","clean","clean","clean","clean","unverified"]
        x=np.arange(p.block*6+17,dtype="<i2")
        output=[]
        for i in range(0,len(x),2560):
            output.append(p.feed(x[i:i+2560].tobytes(),between_turns=True,final=False))
            if i==p.block:
                self.assertEqual(output[-1],b"")
            if i==p.block*2-2560:
                self.assertEqual(p.count,1)
                self.assertEqual(p.pending,384)
        output.append(p.feed(b"",between_turns=True,final=True))
        self.assertEqual(b"".join(output),x.tobytes())
        self.assertEqual(p.count,1)
        self.assertEqual(p.pending,0)

    def test_no_bypass_on_overlap_or_weak_audio(self):
        p=risk()
        del p.assess
        data=bytes(p.block*2)
        for overlap,voice,reason in ((.22,1,"overlap or mixed slots"),(0,.2,"insufficient clean evidence")):
            p.ev.enc.inspect_guard.return_value=({},overlap,voice,0,False,NS(solo=[]))
            self.assertEqual(p.assess(data),reason)
        p.ev.anchors=()
        self.assertEqual(p.assess(data),"unverified")

    def test_unknown_opening_stays_raw(self):
        p=risk()
        p.ev.sample=None
        data=bytes(p.block*2)
        self.assertEqual(p.feed(data,final=False,between_turns=True),data)
        self.assertFalse(p.ev.vox.stream.called)

    def test_stale_window_is_ineligible(self):
        q=dict(turn=1,start=0,end=10,version=1,clean=True,match=True)
        self.assertEqual(decision([q],10,2)[0],"incomplete_coverage")

    def test_no_lightweight_arm_or_inherited_trust(self):
        config=dict(mode="C",speaker="off",noise="off",isolate=False,adaptive=True,
                    language=True,smart=True,replay=False)
        for arm in ("F","E"):
            with self.assertRaises(ValueError):
                create(None,None,config,arm,[[0,2]])

    def test_early_job_captures_original_routing(self):
        t=make_trace()
        t.record(4000,"VoxLock")
        task=t.call("bn early",[(0,4000)],lambda x:None)
        t.stream.turn_id=5
        t.fallback="matched_original"
        task(np.ones(4000))
        self.assertEqual(t.events[0]["turn"],1)
        self.assertEqual(t.events[0]["ranges"][0]["source"],"VoxLock")
        self.assertFalse(t.events[0]["fallback"])

    def test_lab_releases_previous_encoder_and_restores_threads(self):
        from unittest.mock import patch
        from playback.realtime import lab_encoder
        import onnxruntime as ort
        def session(options):
            return NS(_model_path="example",get_session_options=lambda:options)
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=4
        model=NS(asr=NS(encoder=session(opts)))
        calls=[]
        def load(path,options,providers):
            self.assertIsNone(model.asr.encoder)
            calls.append(options.intra_op_num_threads)
            return session(options)
        with patch("playback.realtime.ort.InferenceSession",side_effect=load):
            for arm in ("A","C","D","E",None):
                lab_encoder(model,arm)
        self.assertEqual(calls,[2,4])
