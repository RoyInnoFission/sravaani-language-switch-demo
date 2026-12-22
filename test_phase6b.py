"""Phase 6B synthetic evidence only. No microphone recordings or review records."""
import os
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from benchmarks.phase6a import score
from benchmarks.phase6b import intact_text
from benchmarks.phase6b_cues import repairs
from playback import hybrid_endpoint as h
from playback import live_lab
from playback.endpoint_lab import CONTEXT, EndpointTurns, Session, policy


def decision(text, kind="general", score=.95, *, cue="standard", pace=130,
             gaps=(), wait=1000, voiced=450, weak=False, stable=True):
    prior=dict(cue=cue, pace_wpm=pace, wait_ms=wait)
    return h.decide(kind, score, h.tokens(text), prior, list(gaps), voiced, weak, stable)


class TestHybrid(TestCase):
    def test_weak_acknowledgments(self):
        for word in ("না।", "নাহ", "ধন্যবাদ!", "জি thanks", "ঠিক আছে", "হ্যাঁ",
                     "হ্যাঁজি", "জি না", "जी नहीं", "ठीक है", "THANK YOU", "হবে", "পারবো"):
            with self.subTest(word=word):
                result=decision(word,"confirmation",.08,cue="hesitation",wait=4000)
                self.assertEqual(result["wait_ms"],640)
                self.assertEqual(result["cue"],"stable short answer")
                self.assertIn(["adaptive hesitation",4000],result["alternatives"])
                self.assertEqual(decision(word,"confirmation")["wait_ms"],500)

    def test_no_fast_path_on_text_alone(self):
        for change in (dict(stable=False),dict(weak=True),dict(voiced=159)):
            self.assertGreaterEqual(decision("না","confirmation",.08,**change)["wait_ms"],1600)
        for text in ("হুম","", "না মানে", "সময়"):
            self.assertGreaterEqual(decision(text,"confirmation",.08)["wait_ms"],1600)

    def test_stability_requires_same_evidence_and_clock(self):
        s=h.Stability()
        self.assertFalse(s.observe(1,h.tokens("ঠিক আছে"),5000))
        self.assertFalse(s.observe(1,h.tokens("ঠিক আছে"),7559))
        self.assertTrue(s.observe(1,h.tokens("ঠিক আছে।"),7560))
        self.assertFalse(s.observe(2,h.tokens("ঠিক আছে"),10120))
        self.assertFalse(s.observe(2,h.tokens("ঠিক"),13000))
        self.assertFalse(s.observe(2,h.tokens("ঠিক"),2000))
        self.assertFalse(s.observe(2,(),6000))
        self.assertFalse(s.observe(2,(),9000))

    def test_unicode(self):
        self.assertEqual(h.tokens("  ডা\u200dক্তার—ছয়!"),h.tokens("ডাক্তার ছয়"))
        self.assertEqual(h.tokens("NO…"),("no",))

    def test_high_score_is_fallible(self):
        for tail in ("আমি কালকে", "আর","কিন্তু","মানে","কারণ","আমার আমার","কাছে",
                     "আমি দেখাতে", "but", "लेकिन","আসলে","সংশোধন"):
            self.assertGreater(decision(tail,score=.99)["wait_ms"],1850)
        self.assertGreaterEqual(decision("আ",cue="hesitation",wait=3400)["wait_ms"],3400)
        self.assertLess(decision("আমি আসব",cue="unfinished",wait=3800)["wait_ms"],1200)

    def test_question(self):
        self.assertEqual(decision("appointment আছে কি?", "question")["wait_ms"],500)
        self.assertEqual(decision("কত লাগবে?", "question",.12)["wait_ms"],2000)

    def test_entity_repair_and_grace_limit(self):
        for kind,prefix,final in [("doctor","ডাক্তার ক","ডাক্তার খ"),
                                  ("datetime","কাল","পরশু সকাল দশটায়")]:
            self.assertEqual(decision(prefix,kind)["wait_ms"],1000)
            for marker in ("না","মানে","আসলে","সংশোধন"):
                mid=f"{prefix} {marker}"
                self.assertGreaterEqual(decision(mid,kind)["wait_ms"],2100)
                self.assertEqual(decision(f"{mid} {final}",kind)["wait_ms"],1000)
        self.assertGreater(decision("ডাক্তার","doctor")["wait_ms"],1000)
        self.assertGreater(decision("না","datetime")["wait_ms"],1600)

    def test_number_groups(self):
        for t in ("এক দুই তিন","০১২ 34 ५", "এক দুই তিন চার পাঁচ ছয় সাত আট নয়", "0"*11):
            self.assertGreaterEqual(decision(t,"phone")["wait_ms"],2400)
        for t in ("০১২ 34 ५ six सात আট নয়", "এক দুই তিন চার পাঁচ ছয় সাত আট নয় শূন্য"):
            self.assertEqual(decision(t,"phone")["number_state"],"ten")
            self.assertEqual(decision(t,"phone")["wait_ms"],1000)

    def test_descriptions(self):
        sentence="ব্যথা করছে"
        a=decision(sentence,"description")
        self.assertGreater(a["wait_ms"],1750)
        self.assertGreater(decision(sentence,"description",pace=65)["wait_ms"],a["wait_ms"])
        b=decision(sentence,"description",gaps=(700,2150))
        self.assertGreater(b["wait_ms"],2150)
        self.assertEqual(b["pauses"],[700,2150])
        self.assertEqual(decision("আমি দেখাতে চাই","description")["wait_ms"],1400)

    def test_bound_and_telemetry(self):
        for kind in CONTEXT:
            for p in (None,0,.49,.50,.99):
                for text in ("", "আসলে", "সকাল","ঠিক আছে"):
                    a=decision(text,kind,p,gaps=(6500,),pace=35,wait=4000)
                    self.assertTrue(500<=a["wait_ms"]<=3600)
                    self.assertTrue(a["alternatives"])
                    self.assertTrue(a["draft_flags"])
                    self.assertEqual(a["completion_score"],p)
                    self.assertEqual(a["entity"],kind in {"doctor","phone","datetime"})

    def test_scripted_repairs_have_a_finite_horizon(self):
        for gap,count in [(850,12),(1150,0)]:
            cases=list(repairs(gap))
            self.assertEqual(len(cases),12)
            self.assertEqual(sum(row["G"] for row in cases),count)

    def test_text_requires_both_boundaries_and_no_internal_cut(self):
        spans=[(0,500,750),(750,1200,1500)]
        def event(at,empty=False,forced=False):
            return dict(type="end",at=at,empty=empty,forced=forced)
        def measure(*events):
            return intact_text(dict(spans=spans,events=events))
        self.assertEqual(measure(event(500),event(1400)),2)
        self.assertEqual(measure(event(600,True),event(1450)),1)
        self.assertEqual(measure(event(100,True),event(520),event(1450,forced=True)),0)
        self.assertEqual(measure(event(1250)),0)

    def test_marks_and_ratings_cannot_enter_stream_setup(self):
        config=dict(mode="C",context="faq",noise="off",speaker="off",adaptive=True,
                    smart=True,isolate=False,language=True,retain=True,replay=True,
                    scenario=0,pair="0"*36,capture={},endpoint=["G","doctor"])
        with patch.dict(os.environ,SRAVAANI_EN_FINAL="off",SRAVAANI_VERIFY_ENGLISH="0"):
            for key in ("marks","tags","expected","expected_samples"):
                with self.assertRaisesRegex(ValueError,"Missing lab options"):
                    Session(None,{**config,key:[1]})

    def test_live_wait_changes_only_after_stability(self):
        t=EndpointTurns.__new__(EndpointTurns)
        t.arm="G"
        t.expected="confirmation"
        t.base=0
        t.pause_key=((0,4000,False),)
        t.completion_scores={t.pause_key:.08}
        t.pause_result=([dict(text="না")],{})
        t.pause_policy=dict(cue="explicit_reply",wait_ms=200,pace_wpm=None)
        t.stability=h.Stability()
        with patch.object(live_lab.LabTurns,"paused_candidates",return_value=[]):
            for through,wait in [(6000,1600),(8560,640),(11120,640)]:
                t.paused_candidates(range(through),[dict(start=0,end=4000)])
                self.assertEqual(t.pause_samples,wait*16)
                self.assertEqual(t.pause_policy["hybrid_source"]["wait_ms"],200)
            self.assertTrue(t.details["stable"])
            self.assertEqual(t.details["voiced_ms"],250)
            t.pause_policy.update(cue="possible_onset",wait_ms=768)
            t.pause_samples=768*16
            t.paused_candidates(range(13680),[dict(start=0,end=4000)])
            self.assertEqual(t.pause_samples,768*16)

    def test_controls(self):
        self.assertEqual([policy(k,"confirmation",.08,"না",140,0)[0] for k in "BCDEF"],
                         [600,2000,1600,1600,1600])

    def test_empty_early_end_counts_even_if_later_text(self):
        cuts=[dict(type="end",at=800,empty=True,forced=False),
              dict(type="end",at=2000,empty=False,forced=False)]
        a=score(cuts,[(0,1800,2200)],[(700,900)])
        self.assertEqual([a[k] for k in ("correct","premature","fragmented","intact","protected")],
                         [1,1,1,0,0])

    def test_correction_link_is_local_and_non_destructive(self):
        def session(arm):
            s=Session.__new__(Session)
            s.config={"endpoint":[arm,"datetime"]}
            s.stream=SimpleNamespace(frames=[],events=[],current={},processed=1)
            s.prior_text_id=None
            return s
        def send(s,i,text):
            c=dict(id=i,text=text,end=i)
            with patch.object(live_lab.Session,"feed",return_value={"cards":[c]}):
                return s.feed(b"")["cards"][0]
        s=session("G")
        a=send(s,1,"কাল")
        send(s,2,"")
        self.assertEqual(send(s,3,"না পরশু")["possible_correction_of"],1)
        self.assertEqual(a["text"],"কাল")
        self.assertNotIn("possible_correction_of",send(s,4,"না"))
        self.assertNotIn("possible_correction_of",send(session("G"),1,"না পরশু"))
        ctrl=session("E")
        send(ctrl,1,"কাল")
        self.assertNotIn("possible_correction_of",send(ctrl,2,"না পরশু"))
