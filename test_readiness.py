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
