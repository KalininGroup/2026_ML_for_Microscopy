import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import apply_dev_calibration as A


def test_apply_uses_dev_fit_unchanged_and_skips_missing():
    fit = {"best_signal": "b_physics_margin", "platt": {"a": 10.0, "b": -1.0, "input": "raw signal"}}
    preds = {"x": {"candidates": [{"smiles": "a", "p": .8}, {"smiles": "b", "p": .2}]},
             "y": {"candidates": [{"smiles": "a", "p": .5}, {"smiles": "b", "p": .5}]},
             "z": {"candidates": [{"smiles": "a", "p": .9}]}}            # one candidate -> no margin
    pc = pd.DataFrame({"case_id": ["x", "y", "z", "w"], "kind": ["exact", "exact", "exact", "expert"],
                       "answered": [True, True, True, True], "correct": [True, False, True, False],
                       "conf": [.8, .5, .9, .4]})
    r = A.apply(fit, preds, pc)
    assert r["n_exact_answered"] == 3 and r["missing"] == ["z"] and r["calibrated"]["n"] == 2
    p_y = [c for c in r["per_case"] if c["case_id"] == "y"][0]["calibrated"]
    assert abs(p_y - 1 / (1 + 2.718281828 ** 1.0)) < 1e-3                 # margin 0 -> sigmoid(b)
