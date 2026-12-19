import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import confidence_signals as C


def test_signals_from_prediction():
    d = {"confidence": {"core": .5, "side_groups": .2, "whole": .3},
         "candidates": [{"smiles": "a", "p": .8}, {"smiles": "b", "p": .2}],
         "ranking": [{"ssim": .6, "heights_near_best": "2/3"}, {"ssim": .5}]}
    assert C.agent_conf(d) == .3
    assert abs(C.physics_margin(d) - .1) < 1e-9
    assert abs(C.height_consistency(d) - 2 / 3) < 1e-9
    del d["ranking"]  # fall back to p-ratio, T=0.02
    assert abs(C.physics_margin(d) - .02 * math.log(4)) < 1e-9 and C.height_consistency(d) is None


def test_auroc_and_analyse():
    assert C.auroc([0, 0, 1, 1], [.1, .2, .8, .9]) == 1.0
    assert C.auroc([1, 1], [.1, .2]) is None
    rows = [{"correct": c, "a_agent_conf": a, "b_physics_margin": m, "c_height_consistency": None}
            for c, a, m in [(0, .1, .01), (0, .3, .02), (1, .8, .05), (1, .9, .04), (0, .6, .03), (1, .7, .06)]]
    r = C.analyse(rows)
    assert r["signals"]["a_agent_conf"]["auroc"] == 1.0 and r["signals"]["c_height_consistency"]["auroc"] is None
    assert r["best_signal"] in ("a_agent_conf", "b_physics_margin") and "a" in r["platt"]
