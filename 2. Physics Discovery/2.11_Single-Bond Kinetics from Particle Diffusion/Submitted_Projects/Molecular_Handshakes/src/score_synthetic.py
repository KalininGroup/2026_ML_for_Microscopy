"""Official score.py on simulated movies with known parameters.

HMM: results/synthetic_recovery.csv (10 simulated movies, final model). Spectroscopy:
results/fcs_sim.csv leave-one-out calibrated lambda (rates sum only). kdig = 0 in the simulations,
so koff is scored against gamma and kdig is not scored. Writes results/scores_params_synthetic.csv.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(__import__("os").environ.get("BONDKIN_DATA", ROOT / "data/public"))  # organiser data (Zenodo 24957323)
RES = ROOT / "results"
SCORE = DATA_ROOT / "score.py"
S = pd.read_csv(RES / "synthetic_recovery.csv")
S["movie_id"] = [f"SIM{i:02d}" for i in range(len(S))]
ans = pd.DataFrame(dict(movie_id=S.movie_id, kon=S.true_kon, koff=S.true_gamma, D_anchor=S.true_D_anchor))
sub = pd.DataFrame(dict(movie_id=S.movie_id, kon=S.fit_kon, koff=S.fit_gamma, D_anchor=S.fit_D_anchor))
ans.to_csv(RES / "tmp_ans.csv", index=False)
sub.to_csv(RES / "tmp_sub.csv", index=False)
out = subprocess.run([sys.executable, "-I", str(SCORE), "params", RES / "tmp_ans.csv", RES / "tmp_sub.csv"],
                     capture_output=True, text=True).stdout
l = [x for x in out.splitlines() if x.strip()]
r = dict(zip(l[-2].split(), l[-1].split()))
F = pd.read_csv(RES / "fcs_sim.csv")
rows = [dict(method="HMM", **r),
        dict(method="spectroscopy (lambda = kon c + gamma, LOO)", movies=len(F),
             lambda_mean_abs_log10_err=float(np.mean(np.abs(np.log10(F.lam_cal_loo_ratio)))))]
pd.DataFrame(rows).to_csv(RES / "scores_params_synthetic.csv", index=False)
(RES / "tmp_ans.csv").unlink()
(RES / "tmp_sub.csv").unlink()
print(pd.DataFrame(rows).to_string())
