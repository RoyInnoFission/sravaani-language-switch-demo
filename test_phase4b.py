"""Private lab regression checks. No microphone or patient fixtures."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import numpy as np

from playback import live_lab as lab
from playback.voice_fusion import combine
from run_live_test import build_page


def config(mode="C", **kwargs):
    options = dict(mode=mode, speaker="off", smart=mode not in "AB", adaptive=mode not in "AB",
                   language=mode not in "AB", noise="off", isolate=False, pair=str(uuid.uuid4()),
                   context="faq", scenario=0, capture={}, retain=False, replay=False)
    options.update(kwargs)
    return options


def fake():
    return SimpleNamespace(asr=SimpleNamespace(transcribe=lambda pcm, lang: "fixture"),
                           speech_regions=lambda x:[dict(start=0,end=8000)] if x.any() else [],
                           completion_model=SimpleNamespace(session=True))


class LiveLabTests(unittest.TestCase):
    def test_latest_rating_per_turn(self):
        from benchmarks.phase4b_summary import summarize
        row = dict(session="one", turn=dict(id=1), config=config(), tags=["missing"])
        counts = summarize([row, dict(row, tags=["correct"])])
        self.assertEqual(list(counts.values()), [{"correct":1, "rated":1}])

    def test_only_lab_page_gets_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp)/"demo.html"
            build_page(page, 12345)
            self.assertNotIn("Live ASR lab",page.read_text("utf8"))
            build_page(page,12345,lab=True)
            html=page.read_text("utf8")
            self.assertIn("Live ASR lab",html)
            self.assertNotIn("/api/dialogue",html)
            self.assertIn('architecture").value="C"',html)

    def test_unsupported_combinations(self):
        for bad in (config("A",speaker="strict"),config("B",adaptive=True),
                    config(isolate=True),config(noise="neural"),config(adaptive=False),
                    config(replay=True),config(language="false"),config(assistant=True)):
            with self.assertRaises(ValueError):
                lab.validate(bad)

    def test_raw_clock_and_no_vad(self):
        model=fake()
        model.speech_regions=None
        run=lab.Session(model,None,config("A"))
        out=run.feed(bytes(16000))
        self.assertEqual(out["draft"],"fixture")
        out=run.feed(b"",True)
        self.assertEqual(out["cards"][0]["reason"],"stop")
        self.assertEqual(run.samples,8000)
        self.assertIsNone(run.stream)

    def test_silero_real_gap_no_phantom_tail(self):
        run=lab.Session(fake(),None,config("B"))
        self.assertFalse(run.feed(b"xx"*17599)["cards"])
        self.assertEqual(run.feed(bytes(2))["cards"][0]["reason"],"silence")
        self.assertFalse(run.feed(bytes(200),True)["cards"])

    def test_fixed_pause(self):
        obj=SimpleNamespace(fixed_pause=True, last_voice=None, base=0, shadow=None)
        regions=[dict(start=0,end=3200)]
        self.assertEqual(lab.LabTurns.pause_boundary(obj,bytes(12800),regions),(3200,12800))
        self.assertEqual(lab.LabTurns.pause_boundary(obj,bytes(12799),regions),(3200,None))

    def test_missing_smart_never_simulated(self):
        model=fake()
        model.completion_model=None
        with self.assertRaises(lab.server.ClientError):
            lab.Session(model,None,config())

    def test_two_encoder_cosines_use_prior_anchors(self):
        a=np.ones(192)/np.sqrt(192)
        b=np.ones(256)/np.sqrt(256)
        anchor=combine(a,b,None)
        g=object.__new__(lab.DiagnosticGuard)
        g.identity=SimpleNamespace(reference=None,confirmation=None)
        g.evidence=[(combine(a,-b,None),)]
        self.assertEqual(g.scores(),{})
        g.identity.reference=anchor
        self.assertEqual(g.scores(),dict(ecapa=1.,wespeaker=-1.))

    def test_conditional_asr_does_not_pass_shadow_to_guarded_path(self):
        shadow=SimpleNamespace(caller_audio=None)
        with patch.object(lab.TurnStream,"__init__",return_value=None) as init:
            stream=lab.LabTurns(fake(),config(speaker="conditional"),shadow)
            self.assertIs(stream.shadow,shadow)
            self.assertIsNone(init.call_args.kwargs["speaker_guard"])
            stream=lab.LabTurns(fake(),config(speaker="strict"),shadow)
            self.assertIsNone(stream.shadow)
            self.assertIs(init.call_args.kwargs["speaker_guard"],shadow)

    def test_complete_packet_idempotence_and_local_observation(self):
        e=lab.LabEngine()
        e.model=fake()
        owner=str(uuid.uuid4())
        settings=config("A")
        e.request("start",owner,0,b"",json.dumps(settings))
        e.request("audio",owner,0,bytes(16000),None)
        with self.assertRaises(lab.server.ClientError):
            e.request("audio",owner,2,bytes(200),None)
        out=e.request("finish",owner,1,b"",None)
        self.assertIs(out,e.request("finish",owner,1,b"",None))
        payload=dict(id=1,tags=["missing","early"],expected="test")
        with tempfile.TemporaryDirectory() as tmp, patch.object(lab,"LOG",Path(tmp)/"ratings.jsonl"):
            with self.assertRaises(lab.server.ClientError):
                e.rate("different",payload)
            with self.assertRaises(ValueError):
                e.rate(owner,dict(payload,tags=["unsupported"]))
            self.assertFalse(lab.LOG.exists())
            e.rate(owner,payload)
            saved=json.loads(lab.LOG.read_text("utf8"))
            self.assertEqual(saved["config"],settings)
            self.assertEqual(saved["tags"],payload["tags"])
            self.assertEqual(saved["turn"]["text"],"fixture")
            self.assertIn("timestamp",saved["turn"])
            self.assertNotIn("pcm",saved)
        e.request("release",owner,2,b"",None)
        self.assertIsNone(e.session)
