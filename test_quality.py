from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from playback.asr_events import AsrEvents
from playback.final_reading import apply_reading, polarity
from playback.speech_check import CallerIdentity, SpeakerGuard, changed_floor
from playback.turn_endpoint import endpoint_pause_ms


class QualityTests(unittest.TestCase):
    def test_small_boundary_correction_updates_word_votes(self):
        row = dict(text="यहाँ आज बहुत ठंड", language="hi", start=0., end=2., raw_ctc={"text": "raw"})
        rows, vote = apply_reading(row, {"language": "hi"}, "यहाँ आज बहुत ठंड है", "hi_precision")
        self.assertEqual(vote["words"], 5)
        self.assertEqual(vote["counts"]["hi"], 5)
        self.assertIs(rows[0]["raw_ctc"], row["raw_ctc"])

    def test_negation_and_cancellation_are_protected(self):
        for old, new in [("I can't go", "I can go"), ("do not cancel", "cancel"),
                         ("मेरा नाम नहीं है", "मेरा नाम है"), ("जी हाँ", "जी ना")]:
            row = {"text": old}
            self.assertEqual(apply_reading(row, {}, new, "test")[0], [row])
        self.assertEqual(polarity("I don't know"), polarity("I dont know"))
        self.assertEqual(polarity("I can't go"), polarity("I cannot go"))

    def test_short_question_requires_closure(self):
        wait = lambda text, **kw: endpoint_pause_ms([dict(text=text)], **kw)
        self.assertEqual(wait("आपको क्या चाहिए"), 800)
        self.assertEqual(wait("आपको क्या चाहिए", field="phone"), 1500)
        self.assertEqual(wait("क्या आप आज"), 1000)
        self.assertEqual(wait("क्या आपको आज और"), 1500)

    def test_transition_needs_both_sides_and_preserves_resumption(self):
        checks = Mock()
        model = checks.load_models.return_value
        model.voice_transition.return_value = True
        guard = SpeakerGuard(checks, CallerIdentity(isolate_caller=False))
        guard.detect_changes = True
        regions = [dict(start=1000, end=40000), dict(start=48000, end=65000)]
        pcm = np.zeros(65000, dtype=np.int16)
        self.assertIsNone(guard.transition(pcm[:52000], regions, 0))
        self.assertEqual(guard.transition(pcm, regions, 0), (40000,46000))
        self.assertEqual(guard.transition(pcm, regions, 0), (40000,46000))
        model.voice_transition.assert_called_once()
        regions[1]["tentative"] = True
        self.assertIsNone(guard.transition(pcm, regions, 0))

    def test_speaker_transition_does_not_use_absolute_slot_ids(self):
        a = np.array([.01,.96,.01,.01,.01,0,0])
        b = np.array([.01,.01,.96,.01,.01,0,0])
        self.assertTrue(changed_floor(a,b))
        self.assertTrue(changed_floor(b,a))
        self.assertFalse(changed_floor(a,a))

    def test_enrollment_holds_confirmed_long_overlap(self):
        identity = CallerIdentity(isolate_caller=False)
        evidence = [(np.array([1., 0.]), .43, .93, 32000, .32, False)]
        result = identity.decide(evidence,"checked",during_playback=False,
                                 activity_spans=dict(caller_ms=0, other_ms=0, overlap_ms=850))
        self.assertFalse(result["accepted"])
        self.assertEqual(result["status"],"overlap")

    def test_two_weak_probes_cannot_assemble_a_match(self):
        identity = CallerIdentity(isolate_caller=False)
        guard = SpeakerGuard(None, identity, require_match=True)
        identity.reference = np.array([1., 0., 0.])
        identity.confirmation = np.array([0., 1., 0.])
        def sample(x,y):
            return (np.array([x,y,np.sqrt(1-x*x-y*y)]), 0., .9, 20000)
        self.assertFalse(guard.corroborated([sample(.8,.23),sample(.23,.8)]))
        self.assertTrue(guard.corroborated([sample(.57,.45)]))
        self.assertFalse(guard.corroborated([(sample(.57,.45)[0],None,None,20000)]))

    def test_report_input_lookahead_and_unknowns(self):
        meta = AsrEvents.endpoint_info(dict(endpoint_s=8.,last_speech_s=7.5,processed_through_s=8.96))
        self.assertEqual(meta["audio_beyond_endpoint_ms"],960)
        self.assertEqual(meta["audio_after_speech_ms"],500)
        self.assertIsNone(AsrEvents.endpoint_info({})["audio_beyond_endpoint_ms"])
