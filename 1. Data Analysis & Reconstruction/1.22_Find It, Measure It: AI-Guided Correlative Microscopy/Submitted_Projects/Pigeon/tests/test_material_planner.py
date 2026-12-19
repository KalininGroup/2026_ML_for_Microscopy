import unittest
import numpy as np
from afmflow.io import Grid
from afmflow.material_planner import POLICIES, percentile_map, gradient_percentiles, score_channels, rank_regions, quality_notes

class TestMaterialPlanner(unittest.TestCase):
    def test_constant_blocks(self):
        with self.assertRaises(ValueError): percentile_map(np.ones((8,8)))
    def test_nan_preserved(self):
        a=np.arange(36,dtype=float).reshape(6,6);a[1,2]=np.nan
        self.assertTrue(np.isnan(percentile_map(a)[1,2]))
    def test_fire_gradient(self):
        a=np.zeros((30,30));a[:,15:]=1
        g=gradient_percentiles(a)
        self.assertGreater(g[10,14],g[10,3])
    def test_joint_same_grid(self):
        g=Grid(0,0,1,1,10,10);a=np.arange(100).reshape(10,10)
        s,_=score_channels(POLICIES['wire_700um_survey'],{'EDS Nb':a,'EDS Sn':a},{'EDS Nb':g,'EDS Sn':g})
        np.testing.assert_allclose(s,percentile_map(a))
    def test_joint_mismatch_blocks(self):
        a=np.arange(100).reshape(10,10)
        with self.assertRaisesRegex(ValueError,'joint ranking blocked'):
            score_channels(POLICIES['wire_700um_survey'],{'EDS Nb':a,'EDS Sn':a},{'EDS Nb':Grid(0,0,1,1,10,10),'EDS Sn':Grid(2,0,1,1,10,10)})
    def test_roi_budget_nonoverlap(self):
        a=np.arange(1600).reshape(40,40)/1600
        p,n=rank_regions(a,5,3);self.assertEqual(len(p),5);self.assertGreater(n,0)
        xy=p[['x_native_px','y_native_px']].to_numpy()
        for i in range(len(xy)):
            self.assertTrue(all(np.max(np.abs(xy[i]-q))>6 for q in xy[:i]))
        self.assertTrue((xy>=3).all() and (xy<=36).all())
    def test_invalid_coverage(self):
        p,n=rank_regions(np.full((40,40),np.nan),5,3);self.assertEqual(len(p),0);self.assertEqual(n,0)
    def test_wire_guard(self):
        self.assertIn('BLOCKED',quality_notes('wire_afm',{'registration_flag':'verified'})[0])
    def test_survey_guard(self):
        self.assertIn('NO_AFM',quality_notes('wire_700um_survey',{})[0])
