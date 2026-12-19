"""Leave-one-cascade-out (LOCO): drop the true cascade from the library and re-decide from the stored fits.
Emulates a pseudo-experiment whose generating point is not in the library (off-grid truth).
Per-sample temperature: tau_i = kappa * chi2_min_i / npix_i (residual variance), kappa scanned here."""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scipy.special import logsumexp
from chid.posterior import library, near_matrix, decide, sigmas
from evaluate import load_truth
from cascade_hunters.score import score, report

ap = argparse.ArgumentParser(); ap.add_argument("--fits"); ap.add_argument("--truth"); ap.add_argument("--kappas", default="1,10,30,100,300,1000,3000")
a = ap.parse_args()
fits = json.load(open(a.fits)); truth = load_truth(a.truth)
names, P = library(); cands, near, exact = near_matrix(P); pos = {n: i for i, n in enumerate(names)}
for kappa in [float(k) for k in a.kappas.split(",")]:
    pr, nll, pn = {}, [], []
    for pid, f in fits.items():
        M = np.array([[f["chi2"][n][p] for p in f["chi2"][n]] for n in names])
        t = pos[truth[pid]["cascade"]]
        keep = np.ones(len(names), bool); keep[t] = False
        cmin = M[keep].min()
        tau = kappa * cmin / f["npix"]
        lp = logsumexp(-(M - cmin) / (2 * tau), axis=1); lp[~keep] = -np.inf; lp -= logsumexp(lp[keep])
        pred, pnear, p = decide(lp, P, cands, near, exact)
        st, se, sw = sigmas(pred, p, P)
        pr[pid] = dict(theta=pred[0], eps=pred[1], w0w1=pred[2], theta_sigma=st, eps_sigma=se)
        tr = truth[pid]; ok = abs(pred[0]-float(tr["theta"])) <= .021 and abs(pred[1]-float(tr["eps"])) <= 1.0001 and abs(pred[2]-float(tr["w0w1"])) < 1e-6
        pn.append((pnear, ok))
    res = score(pr, truth)
    pnv = np.array(pn, float)
    print(f"kappa {kappa:6.0f}  LOCO weighted near {res['overall']:.3f}  mean predicted p_near {pnv[:,0].mean():.3f}  observed {pnv[:,1].mean():.3f}  "
          + " ".join(f"{l}:near {res[l]['near']:.2f} cov {res[l]['coverage_2sigma']:.2f}" for l in ('easy','medium','hard')))
