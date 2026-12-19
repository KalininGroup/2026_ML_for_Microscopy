"""No-data tests for the measurement planner's retrospective evaluation."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from afmflow.measurement_benchmark import benchmark, select


def fixture():
    y,x=np.indices((22,22))
    coords=dict(x_pixel=np.arange(22),y_pixel=np.arange(22),
                x_stage_sem_frame=np.arange(22,dtype=float),y_stage_sem_frame=np.arange(22,dtype=float))
    ml=dict(**coords,survey_oof_score=x/21.,bsd_height_std=y/21.,
            survey_coverage=np.ones((22,22),bool), survey_fold=np.zeros((22,22),int),
            valid_mask=np.ones((22,22),bool),low_yield_mask=np.zeros((22,22),bool),
            labels=(x>10).astype(int),survey_outside_train_range=np.zeros((22,22),bool))
    grids=[dict(**coords,valid=np.ones((22,22),bool),height=x*.02,coverage=np.ones((22,22))) for _ in range(2)]
    return ml,*grids


def go(ml,a,b,**kw):
    return benchmark(ml,a,b,budget=3,radius=2,min_separation=6,random_repeats=20,**kw)


class TestMeasurementBenchmark(unittest.TestCase):
    def test_deterministic_and_nonoverlapping(self):
        a,b,c=fixture()
        r=go(a,b,c); s=go(a,b,c)
        pd.testing.assert_frame_equal(r["summary"],s["summary"])
        for _,q in r["rois"].groupby("policy"):
            pts=q[["x_eds_pixel","y_eds_pixel"]].to_numpy()
            d=np.linalg.norm(pts[:,None]-pts[None,:],axis=-1)
            assert np.all(d[np.triu_indices(3,k=1)]>=6)


    def test_hidden_outcomes_do_not_change_rank(self):
        ml,saved,offset=fixture()
        r=go(ml,saved,offset)
        ml["labels"]=1-ml["labels"]
        saved["height"]=np.zeros_like(saved["height"])
        offset["height"]=np.zeros_like(offset["height"])
        q=go(ml,saved,offset)
        cols=["policy","priority","x_eds_pixel","y_eds_pixel","score"]
        pd.testing.assert_frame_equal(r["rois"][cols],q["rois"][cols])
        assert not q["rois"].joint_both.any()


    def test_variant_sensitivity(self):
        ml,saved,offset=fixture()
        offset["height"]=np.zeros_like(offset["height"])
        r=go(ml,saved,offset)
        assert r["rois"].joint_saved.any()
        assert not r["rois"].joint_offset.any()
        assert not r["rois"].joint_both.any()


    def test_unresolved_is_not_copper_hit(self):
        ml,saved,offset=fixture()
        ml["labels"][:]=2
        r=go(ml,saved,offset)
        assert not r["rois"].chemistry_resolved.any()
        assert not r["rois"].cu_hit.any()
        assert not r["rois"].joint_both.any()


    def test_common_support_and_coverage(self):
        ml,a,b=fixture()
        b["valid"][:,:7]=False
        r=go(ml,a,b)
        assert not r["eligible"][:,:7].any()
        assert (r["rois"].common_coverage>=.8).all()
        assert (r["rois"].x_eds_pixel>=7).all()


    def test_mismatched_coordinates_fail_loudly(self):
        ml,a,b=fixture()
        b["x_stage_sem_frame"]=b["x_stage_sem_frame"]+1
        with self.assertRaisesRegex(ValueError,"Different AFM/EDS grids"):
            go(ml,a,b)


    def test_not_enough_centers(self):
        ml,a,b=fixture()
        a["valid"][:]=False
        with self.assertRaisesRegex(ValueError,"No common evaluable ROI centers"):
            go(ml,a,b)

if __name__ == "__main__":
    unittest.main()
