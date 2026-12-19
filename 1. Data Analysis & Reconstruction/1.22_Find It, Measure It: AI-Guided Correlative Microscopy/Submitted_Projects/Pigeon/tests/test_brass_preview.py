"""Small no-data tests; run alongside the existing afmflow tests."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0,str(SRC))
from afmflow.brass_preview import match_candidates, plot_decision_map
from run_brass_preview import NAMES, NOTEBOOKS, preview_notebook

def fixtures():
    afm = pd.DataFrame([
        dict(rank=1,source="AFM",x_sem_um=0.,y_sem_um=0.,conclusion="shape",next_measurement="AFM",
             confidence=.8,supporting_channels="AFM",evidence="synthetic"),
        dict(rank=2,source="BSD composition",x_sem_um=10.,y_sem_um=0.,conclusion="mixed",next_measurement="EDS",
             confidence=.7,supporting_channels="BSD",evidence="synthetic"),
    ])
    e = pd.DataFrame([
        dict(priority=1,x_stage_sem_frame=2.,y_stage_sem_frame=0.,radius_pixels=1,score=.9,
             recommended_measurement="AFM + EDS",evidence="synthetic",preview_afm_pixels=5,preview_mean_afm_um=-.1),
        dict(priority=2,x_stage_sem_frame=10.,y_stage_sem_frame=0.,radius_pixels=1,score=.8,
             recommended_measurement="EDS",evidence="synthetic",preview_afm_pixels=0,preview_mean_afm_um=np.nan),
    ])
    return afm,e

class TestBrassPreview(unittest.TestCase):
    def test_offset_only_matches_are_not_merged(self):
        a,e=fixtures()
        table,audit=match_candidates(a,e,1.0,(2,0))
        self.assertEqual(len(table),3)
        self.assertEqual(table.set_index("candidate_id").loc["EDS_1","match_status"],"Possible registration-dependent overlap")
        self.assertEqual(table.set_index("candidate_id").loc["AFM_2","match_status"],"Match under both variants")
        self.assertEqual(json.loads(audit.iloc[0].offset_matches),[1])
        self.assertEqual(json.loads(audit.iloc[0].saved_matches),[])
        self.assertTrue(table.registration_status.eq("PROVISIONAL").all())

    def test_many_to_one_is_not_merged(self):
        a,e=fixtures()
        e.loc[0,"x_stage_sem_frame"]=10
        table,_=match_candidates(a,e,1.0,(2,0))
        self.assertEqual(len(table),4)
        self.assertFalse(table.match_status.eq("Match under both variants").any())

    def test_no_match_is_preserved(self):
        a,e=fixtures()
        e.loc[0,"x_stage_sem_frame"]=100
        table,_=match_candidates(a,e,1.0,(2,0))
        self.assertEqual(table.set_index("candidate_id").loc["EDS_1","match_status"],"No match within radius")

    def test_notebook_contract(self):
        with tempfile.TemporaryDirectory() as d:
            for name,mode in zip(NAMES,["prepare"]*4+["04","05"]):
                dest=Path(d)/name
                preview_notebook(NOTEBOOKS/name,dest,mode)
                notebook=json.loads(dest.read_text())
                for cell in notebook["cells"]:
                    if cell["cell_type"]=="code":
                        self.assertEqual(cell["outputs"],[])
                        self.assertIsNone(cell["execution_count"])
                        compile("".join(cell["source"]),name,"exec")
                code="\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="code")
                if mode=="04":
                    self.assertIn("afm_reviewed=False,afm_preview=True",code)
                    self.assertIn("afm_on_eds_offset",code)
                if mode=="05":
                    self.assertNotIn("Review aligned AFM; targeted EDS spectrum",code)
                    self.assertIn('manifest["afm_reviewed"] = False',code)

    def test_render_synthetic(self):
        a,e=fixtures()
        x=np.arange(12.); y=np.arange(4.)
        eds=dict(x_stage_sem_frame=x,y_stage_sem_frame=y,total_signal=np.ones((4,12)))
        h=np.zeros((4,12)); h[1,2]=-.2
        v=np.ones_like(h,dtype=bool); v[0]=False
        reg=dict(x0=0.,y0=0.,dx=1.,dy=1.,nx=12,ny=4)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"map.png"
            plot_decision_map(a,e,eds,dict(height=h,valid=v),reg,h,path,3)
            self.assertGreater(path.stat().st_size,1000)

if __name__=="__main__":
    unittest.main()
