import unittest
import numpy as np
from membrane.morphology import extract_features
from membrane.ai_explorer import width_summary,ai_data,guard_width

class WidthReporting(unittest.TestCase):
    def test_scale(self):
        m=np.zeros((60,130),np.uint8)
        m[20:30,15:115]=255
        self.assertEqual(extract_features(m,5)['edt_median_nm'],50)
    def test_distribution(self):
        m=np.zeros((80,130),np.uint8)
        m[10:20,15:115]=1
        m[40:56,15:115]=1
        metrics,samples,_=extract_features(m,5,details=True)
        s=width_summary(metrics)
        np.testing.assert_allclose([s[k] for k in ('Min','P5','P95','Max')],np.percentile(samples[:,3],[0,5,95,100]),atol=.001)
    def test_empty(self):
        self.assertEqual(width_summary(extract_features(np.zeros((40,40),np.uint8),5)),{})
    def test_agent(self):
        self.assertEqual(ai_data({'edt_mean_nm':76.2})['final_full_width_nm']['Mean'],76.2)
        self.assertNotIn('152',guard_width('Mean width 152 nm'))
        self.assertEqual(guard_width('5.51 nm/px'),'5.51 nm/px')
