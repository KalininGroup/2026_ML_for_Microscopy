"""Offline unit checks for approved fixes. No LLM requests or deployment needed."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from ctf_analysis import correct_ctf
from tem_metrics import paired_validation
from generate_predictions import ctf_part, compare, COLS
from visual_diagnostics import saved_case_prediction
from benchmark_center_refinement import simulate, estimate_center

HERE=Path(__file__).resolve().parent
class TestReliability(unittest.TestCase):
    def test_explicit_legacy_clipping(self):
        live=correct_ctf(-44.9,57.6,75.4,fit_score=.212)
        self.assertEqual(live["astigmatism_nm"],57.6)
        self.assertTrue(live["requires_review"])
        old=correct_ctf(-44.9,57.6,75.4,fit_score=.212,clip=True)
        self.assertEqual(old["astigmatism_nm"],40.)
        self.assertTrue(old["astigmatism_clipped"])
        self.assertEqual(old["unclipped_astigmatism_nm"],57.6)
    def test_missing_and_invalid_scores(self):
        self.assertTrue(correct_ctf(-80,20,45)["requires_review"])
        with self.assertRaises(ValueError):correct_ctf(-80,20,45,fit_score=1.1)
        with self.assertRaises(ValueError):correct_ctf(float("nan"),20,45)
        with self.assertRaises(ValueError):correct_ctf(-80,-20,45)
    def test_group_validation(self):
        stats,groups,paired=paired_validation(pd.read_csv(HERE/"independent_validation.csv"))
        self.assertEqual(stats["independent_groups"],8)
        self.assertEqual(stats["groups_improved"],7)
        self.assertEqual(stats["true_positives"],4)
        self.assertEqual(stats["false_negatives"],0)
        self.assertAlmostEqual(stats["accepted_mae_nm"],.2964657318962523)
        self.assertEqual(len(paired),32)
        self.assertEqual(len(groups),8)
    def test_pair_mask(self):
        df=pd.DataFrame({"group":[1,1,2,2],"defocus_AE":[2,np.nan,3,4],
            "corrected_AE":[1,0,np.nan,2],"score":[.6,.7,.8,.3]})
        s,_,_=paired_validation(df,n_boot=100)
        self.assertEqual(s["paired_simulated_images"],2)
        self.assertEqual(s["excluded_unpaired_rows"],2)
        self.assertEqual(s["original_defocus_MAE_nm"],3.)
        self.assertEqual(s["corrected_defocus_MAE_nm"],1.5)
    def test_identical_file_aliases(self):
        for name,phase in [("diff-024 / diff-028","au"),("diff-026 / diff-029","sto")]:
            self.assertEqual(saved_case_prediction(name,HERE)["specimen"],phase)
        self.assertIsNone(saved_case_prediction("diff-024 / diff-026",HERE))
        self.assertIsNone(saved_case_prediction("diff-024 / missing",HERE))
        p=saved_case_prediction("ctf-001",HERE)
        self.assertEqual(p["original_fit_score"],.212)
        self.assertTrue(p["historical_clipping"])
    def test_reproduce_ctf(self):
        pred,audit=ctf_part(HERE/"baseline_ctf_results.csv")
        diff,skipped=compare(pd.DataFrame(pred,columns=COLS),HERE/"predictions.csv")
        self.assertEqual(len(pred),60)
        self.assertEqual(len(diff),0)
        self.assertEqual(len(skipped),32)
        self.assertEqual([r["case"] for r in audit if r["fit_score"]<.4],
                         ["ctf-000","ctf-001","ctf-027","ctf-041"])
    def test_center_candidate(self):
        c0=np.array([127.5,127.5])
        vec=np.array([[50,0],[-50,0],[0,50],[0,-50],[42,42],[-42,-42],[42,-42],[-42,42]])
        for shift in (0,2,5,8):
            truth=c0+[shift,0]
            p=simulate("si",5.431,truth,0,np.random.default_rng(408),256,.00856654,1000)
            center,pairs,how=estimate_center(p,truth+vec,.00856654)
            self.assertLess(np.linalg.norm(center-truth),.15)
        p=simulate("si",5.431,c0+[8,0],0,np.random.default_rng(408),256,.00856654,1000,False)
        center,pairs,how=estimate_center(p,c0+[8,0]+vec,.00856654)
        self.assertTrue(how.startswith("geometric"))

if __name__=="__main__":unittest.main()
