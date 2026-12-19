"""No-data regression tests for request planning and retrospective reveal."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from afmflow.request_planner import plan, parse_request, reveal_plan, SURVEY_KEYS


def fixture():
    y,x=np.indices((40,40))
    p=(x+1.)/40
    o=(x>=32)&(y>=20)
    p[o]=1.
    survey=dict(survey_oof_score=p,survey_fold=np.zeros_like(x),survey_coverage=np.ones_like(x,bool),
                survey_outside_train_range=o,bsd_height_std=(y+1.)/40)
    return survey


class TestRequestPlanner(unittest.TestCase):
    def test_exact_request_and_refuse_unknown(self):
        self.assertEqual(parse_request("Find Cu-rich regions with notable surface relief and recommend where to measure roughness!"),"cu_with_relief")
        self.assertEqual(parse_request("Find high-relief regions"),"relief")
        with self.assertRaisesRegex(ValueError,"Unsupported"):
            parse_request("Move stage to 10,20")
        with self.assertRaises(ValueError):
            parse_request("Find Cu-poor regions with notable surface relief")

    def test_budget_and_separation(self):
        r=plan(fixture())
        self.assertEqual(len(r["plan"]),5)
        self.assertEqual((r["plan"].category=="target hypothesis").sum(),3)
        xy=r["plan"][["x_eds_pixel","y_eds_pixel"]].to_numpy()
        d=np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)
        self.assertTrue(np.all(d[np.triu_indices(5,k=1)]>=8))

    def test_extrapolation_never_promoted_to_chemistry_target(self):
        r=plan(fixture())
        target=r["plan"].query("category == 'target hypothesis'")
        diag=r["plan"].query("category == 'diagnostic exploration'")
        self.assertTrue((target.outside_training_fraction==0).all())
        self.assertTrue((diag.first_measurement=="Local EDS map/spectra").all())
        self.assertTrue((diag.outside_training_fraction>0).any())
        self.assertTrue(r["plan"].execution_status.str.contains("NO STAGE COMMAND").all())

    def test_all_outside_abstains(self):
        s=fixture()
        s["survey_outside_train_range"][:]=True
        r=plan(s)
        self.assertTrue((r["plan"].category=="diagnostic exploration").all())
        self.assertFalse(r["pool"].target_gate_pass.any())

    def test_planner_does_not_read_hidden_channels(self):
        class Whitelist(dict):
            def __getitem__(self,k):
                if k not in SURVEY_KEYS:
                    raise AssertionError(f"Forbidden planner input: {k}")
                return super().__getitem__(k)
        s=fixture()
        first=plan(Whitelist(s))["plan"]
        s["labels"]=np.ones((40,40))
        s["afm_measured_um"]=np.random.default_rng(42).normal(size=(40,40))
        second=plan(Whitelist(s))["plan"]
        pd.testing.assert_frame_equal(first,second)

    def test_relief_only_can_work_without_finite_chemistry(self):
        s=fixture()
        s["survey_oof_score"][:]=np.nan
        r=plan(s,"relief")
        self.assertTrue(len(r["plan"])>0)
        self.assertTrue((r["plan"].first_measurement=="AFM topography").all())
        self.assertTrue(r["plan"].oof_cu_score_roi_median.isna().all())
        with self.assertRaisesRegex(ValueError,"No survey support"):
            plan(s,"cu_higher")

    def test_uncertainty_request_is_diagnostic(self):
        r=plan(fixture(),"uncertain_chemistry")
        self.assertTrue((r["plan"].category=="diagnostic exploration").all())

    def test_reveal_unknown_not_false(self):
        shape=(12,12)
        yy,xx=np.indices(shape)
        coords=dict(x_pixel=np.arange(12),y_pixel=np.arange(12),
                    x_stage_sem_frame=np.arange(12.),y_stage_sem_frame=np.arange(12.))
        ml=dict(**coords,labels=np.ones(shape,int),valid_mask=np.ones(shape,bool),
                low_yield_mask=np.zeros(shape,bool),survey_coverage=np.ones(shape,bool),
                survey_oof_score=np.ones(shape),survey_fold=np.zeros(shape,int),bsd_height_std=np.ones(shape))
        a=dict(**coords,height=xx*.1,valid=np.ones(shape,bool),coverage=np.ones(shape))
        b=dict(**coords,height=xx*.1,valid=np.ones(shape,bool),coverage=np.ones(shape))
        b["valid"][:6,:]=False
        rows=pd.DataFrame([dict(priority=i+1,category="target hypothesis",x_eds_pixel=5,y_eds_pixel=y,radius_pixels=2)
                           for i,y in enumerate([2,8])])
        r=reveal_plan(rows,ml,a,b)
        self.assertFalse(bool(r.iloc[0].evaluable))
        self.assertTrue(pd.isna(r.iloc[0].joint_both))
        self.assertTrue(bool(r.iloc[1].joint_both))

    def test_invalid_budget_rejected(self):
        with self.assertRaises(ValueError):
            plan(fixture(),budget=1,exploration=2)

if __name__=="__main__":
    unittest.main()
