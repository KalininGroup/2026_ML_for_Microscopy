"""Control V4 classifier tests (unchanged logic; import path adjusted to the vendored copy)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import unittest
from factory.vendor.failure_classifier_v4 import classify,RULES
class Diagnosis(unittest.TestCase):
    def test_all_categories(self):
        flags=dict(initialization_failed=True,duplicate=True,acquisitions=8,budget=6,blank=True,
            invalid_vector=True,limit_exceeded=True,confidence=6,clipped=True,start=-2,end=-4,
            moved=True,calibration_mismatch=True,error='did not converge')
        self.assertEqual({x['category'] for x in classify('mock',flags)},{r[0] for r in RULES.values()})
    def test_credit_with_exception(self):
        r=classify('height',dict(ok=True,error='No reliable initial parallax'))
        self.assertEqual(len(r),2)
        self.assertFalse(r[-1]['autonomous_repair_appropriate'])
    def test_no_false_alarm(self):
        self.assertEqual(classify('mock',dict(ok=True,start=1,end=.2,confidence=12,moved=True)),[])
