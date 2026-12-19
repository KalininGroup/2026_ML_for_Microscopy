"""Blind test: draw random instruments from the allowed ranges, render the same three datasets with Poisson noise
(200 e/px mean, like mystery-A), run the pipeline, and score with the official score_profile.py."""
import json, os, sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tv" / "TEM-view-hackathon-2026" / "challenges" / "01-twin-vs-reality"))
from score_profile import score
from pipeline import Fitter, run
RANGES = {"CsUnc": (0.8, 2.8), "Cc": (1.0, 3.0), "dE": (0.3, 1.2), "convTEM": (0.03, 0.15), "magCal": (0.92, 1.08), "camLCal": (0.9, 1.1),
          "ellip": (0.0, 0.04), "ellipAng": (-90, 90), "sourceSize": (0.4, 1.5), "scanAspect": (0.95, 1.05), "scanShear": (-3, 3)}
def noisy(a, rng): a = np.clip(a, 0, None); return rng.poisson(a * 200.0 / a.mean()).astype(np.float32)
def make(f, truth, out, rng):
    os.makedirs(out, exist_ok=True)
    dfs = np.array([-150, -120, -90, -60, -30.0])
    imgs = f.tem_series({**f.base, **truth, "corrector": False}, dfs)
    np.savez(f"{out}/tem_focal_series.npz", images=np.array([noisy(i, rng) for i in imgs]), defocus_nm_nominal=dfs)
    P = f._sim({**f.base, **truth, "corrector": False}, mode="diff", specimen="au", kV=200, camera_length_mm=1000, dose=400)["pattern"]
    np.savez(f"{out}/diffraction_au.npz", pattern=noisy(P, rng))
    I = f._sim({**f.base, **truth, "corrector": True}, mode="stem", specimen="sto", kV=200, corrector=True, fov_nm=5, convergence_mrad=22, dose=400, detector="haadf")["image"]
    np.savez(f"{out}/stem_haadf_sto.npz", image=noisy(I, rng))
if __name__ == "__main__":
    n = int(sys.argv[1]); f = Fitter(); res = []
    for i in range(n):
        rng = np.random.default_rng(100 + i)
        truth = {k: float(np.round(rng.uniform(*v), 4)) for k, v in RANGES.items()}
        d = f"synthetic/s{i}"; make(f, truth, d, rng); json.dump({"profile": truth}, open(f"{d}/ANSWER.json", "w"), indent=1)
        prof, diag = run(d, f"{d}/fit.profile.json", f)
        sc = score(prof, truth); res.append(sc); print(i, json.dumps(sc), flush=True)
    tot = [r["total"] for r in res]; print("MEAN TOTAL", np.mean(tot))
    keys = res[0]["per_parameter"].keys(); print({k: round(np.mean([r["per_parameter"][k] for r in res]), 1) for k in keys})
    json.dump(res, open("synthetic/summary.json", "w"), indent=1)
