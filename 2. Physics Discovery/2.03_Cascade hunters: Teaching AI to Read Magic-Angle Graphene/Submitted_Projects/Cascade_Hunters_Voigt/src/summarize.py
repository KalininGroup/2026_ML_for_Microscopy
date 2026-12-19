"""Collect all scores into results.json (figures: make_figures.py)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if os.path.basename(os.path.dirname(os.path.abspath(__file__)))=="_checks" else os.path.dirname(os.path.abspath(__file__)))
import common, json, os, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cascade_hunters as ch
from cascade_hunters import score as S
O = common.SOL; P = O + "/predictions"
A = ch.dev_answers()
dev = {"baseline (organiser, reproduced)": S.score(S._read(P + "/baseline_dev.csv"), A),
       "cnn_sbi (ours, near-hit decision)": S.score(S._read(P + "/cnn_near_dev.csv"), A),
       "cnn_sbi (ours, MAP decision)": S.score(S._read(P + "/cnn_map_dev.csv"), A)}
if os.path.exists(P + "/templatefit_dev.csv"):
    dev["template_fit (ours, physics nuisance fit)"] = S.score(S._read(P + "/templatefit_dev.csv"), A)
cnn = json.load(open(P + "/cnn_scores.json"))
real = json.load(open(P + "/real_fits/real_fits.json")) if os.path.exists(P + "/real_fits/real_fits.json") else []
res = dict(
    task="MIC Hackathon 3, task 2.3 Cascade hunters: identify (theta, eps, w0/w1) of STM pseudo-experiments",
    metric_definitions=dict(
        exact="fraction with theta, eps, w0w1 all equal to the generating grid point",
        near="fraction with |dtheta|<=0.02 deg, |deps|<=1, same w0w1",
        overall="near-hit rate weighted easy 1 : medium 2 : hard 3 (official score)",
        mean_dtheta="mean |theta_pred - theta_true| in degrees", mean_deps="mean |eps_pred - eps_true| (dimensionless)",
        coverage_2sigma="share of items with |dtheta|<=2 theta_sigma and |deps|<=2 eps_sigma"),
    dev_split=dict(n=60, note="official dev split with answers, scored with the vendored official score.py", scores=dev),
    synthetic_val=dict(n=6000, note="NOT the official data: 6000 fresh pseudo-experiments from the organisers' generator "
                       "(same profiles, levels, jitter) with an independent seed; ground truth known; baseline not run here",
                       scores={"cnn_sbi near": cnn["synval_near"], "cnn_sbi MAP": cnn["synval_map"]},
                       cnn_near_by_profile=cnn.get("synval_near_by_profile")),
    test_split=dict(n=240, note="answers hidden; submission file predictions/submission_test.csv; organiser-reported baseline on test: overall 0.842"),
    real_experiments=real)
json.dump(res, open(O + "/results.json", "w"), indent=1, default=float)
# figures/dev_scores.png is drawn by make_figures.py
print(json.dumps({n: r["overall"] for n, r in dev.items()}, indent=1))
