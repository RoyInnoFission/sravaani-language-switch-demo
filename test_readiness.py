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
