"""Cross-examination: what would a calibration with TEM-view as shipped get wrong on a microscope that obeys the physics
the shipped twin gets wrong?

We have no real data, so the stand-in for reality is our repaired twin from the 3.9 audit (six physics fixes; see
https://github.com/tammy357/microscopy-challenge-3.9/tree/main/fixes). It records the same three acquisitions with a known
profile, Poisson noise is added exactly as in mystery-A, and the pipeline then calibrates that data with TEM-view as
shipped. Every parameter that comes back shifted is a bias that the shipped twin's physics would put into a real calibration.

    python -m calib37.crossexam generate --root /path/to/repaired-twin --out results/crossexam_data.npz
    python -m calib37.crossexam fit --data results/crossexam_data.npz
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def generate(root, out, profile_path, seed, reality="the repaired twin (six physics fixes)"):
    os.environ["TEMVIEW_ROOT"] = str(Path(root).resolve())
    from . import twin as T
    truth = json.loads(Path(profile_path).read_text())
    base = T.base_profile()
    pr = {**base, **{k: truth[k] for k in T.FIT}}
    rng = np.random.default_rng(seed)
    np.savez_compressed(out, series=np.array([T.noisy(x, rng) for x in T.sim_tem(pr)]), defoci=np.array(T.DEFOCI),
                        diffraction=T.noisy(T.sim_diffraction(pr), rng), stem=T.noisy(T.sim_stem(pr), rng),
                        truth=json.dumps({k: truth[k] for k in T.FIT}), root=str(root), reality=reality)
    print("wrote", out)


def fit(data_path, tag="all"):
    from . import estimate as E
    from . import run as R
    from . import twin as T
    z = np.load(data_path)
    truth = json.loads(str(z["truth"]))
    data = dict(series=z["series"], defoci=list(map(float, z["defoci"])), diffraction=z["diffraction"], stem=z["stem"])
    profile, out = R.fit_all(data, T.base_profile(), log=lambda s: print(s, flush=True))
    mine = {k: profile[k] for k in T.FIT}
    D_true = E.focal_spread(truth["Cc"], truth["dE"])
    rows = {k: dict(truth=truth[k], fitted=mine[k], shift=mine[k] - truth[k], sd=out["sd"].get(k)) for k in T.FIT}
    rows["focal_spread_A"] = dict(truth=D_true, fitted=out["tem"]["focal_spread_A"], shift=out["tem"]["focal_spread_A"] - D_true,
                                  sd=out["sd"].get("focal_spread_A"))
    res = dict(reality=str(z["reality"]) if "reality" in z.files else "the repaired twin (six physics fixes)", calibrated_with="TEM-view as shipped", rows=rows,
               deviance_per_px={k: out[k]["deviance_per_px"] for k in ("tem", "stem", "diffraction")},
               score=R.SCORE.score(mine, truth))
    (RES / ("crossexam.json" if tag == "all" else f"crossexam_{tag}.json")).write_text(json.dumps(res, indent=1) + "\n")
    for k, v in rows.items():
        print(f"{k:>15}: truth {v['truth']:.4f} fitted {v['fitted']:.4f} shift {v['shift']:+.4f} (sd {v['sd'] if v['sd'] is None else round(v['sd'], 5)})")
    print("deviance per pixel", res["deviance_per_px"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["generate", "fit"])
    ap.add_argument("--root")
    ap.add_argument("--out", default=str(RES / "crossexam_data.npz"))
    ap.add_argument("--profile", default=str(RES / "mystery-A.profile.json"))
    ap.add_argument("--data", default=str(RES / "crossexam_data.npz"))
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--tag", default="all")
    ap.add_argument("--reality", default="the repaired twin (six physics fixes)")
    a = ap.parse_args()
    generate(a.root, a.out, a.profile, a.seed, a.reality) if a.what == "generate" else fit(a.data, a.tag)
