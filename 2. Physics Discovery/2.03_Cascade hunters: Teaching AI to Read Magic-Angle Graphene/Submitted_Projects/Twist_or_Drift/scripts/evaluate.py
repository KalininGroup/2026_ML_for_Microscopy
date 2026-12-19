"""Evaluation path (reads labels): scores predictions from fit results with the official scorer.

    python scripts/evaluate.py --fits work/fits/v1_tune.json --truth work/sims/tune/truth.csv --tau-scan
    python scripts/evaluate.py --fits work/fits/v1_dev.json  --truth dev --kappa 100
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cascade_hunters as ch
from cascade_hunters.score import score, report
from chid.posterior import library, log_post, near_matrix, decide, sigmas, KAPPA


def load_truth(t):
    if t == "dev":
        return {k: dict(v) for k, v in ch.dev_answers().items()}
    with open(t) as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def predict_all(fits, kappa=None, rule="near", mode="sum", profiles=None):
    names, P = library()
    cands, near, exact = near_matrix(P)
    out = {}
    for pid, f in fits.items():
        lp = log_post(f["chi2"], names, f["npix"], kappa or KAPPA, profiles, mode)
        pred, pnear, p = decide(lp, P, cands, near, exact, rule)
        st, se, sw = sigmas(pred, p, P)
        out[pid] = dict(theta=float(pred[0]), eps=float(pred[1]), w0w1=float(pred[2]), theta_sigma=st, eps_sigma=se,
                        w0w1_sigma=sw, p_near=pnear, lp=lp)
    return out, names


def nll_true(fits, truth, kappa, mode="sum"):
    names, _ = library()
    pos = {n: i for i, n in enumerate(names)}
    v = [-log_post(f["chi2"], names, f["npix"], kappa, None, mode)[pos[truth[pid]["cascade"]]] for pid, f in fits.items()]
    return float(np.mean(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--kappa", type=float, default=None)
    ap.add_argument("--tau-scan", action="store_true")
    ap.add_argument("--rule", default="near")
    ap.add_argument("--mode", default="sum")
    a = ap.parse_args()
    fits = json.load(open(a.fits)); truth = load_truth(a.truth)
    if a.tau_scan:
        for k in (1, 10, 100, 1000, 3000):
            print(f"kappa {k:5.0f}  NLL(true cascade) {nll_true(fits, truth, k, a.mode):.3f}")
    for k in [a.kappa or KAPPA]:
        pr, _ = predict_all(fits, k, a.rule, a.mode)
        res = score(pr, truth)
        print(f"--- kappa={k} rule={a.rule} mode={a.mode}")
        print(report(res))


if __name__ == "__main__":
    main()
