"""Confidence that the top-ranked graph is right when the true molecule may not be in the library at all.

    python scripts/open_set_confidence.py ResolveFusion/fusion_results/predictions.csv [out.json]

(predictions.csv is on the feature/resolvefusion-ai branch; any CSV with columns stage, split, truth, rank,
margin, missing_margin works.)

A score margin cannot by itself tell "right" from "the truth is missing": with the truth removed, the
runner-up often still leads clearly. So the probability needs a stated prior, pi = P(truth is in the library):

    P(right | m) = pi * r(m) * P(right | m, present) / (pi * r(m) + (1 - pi)),   r(m) = f_present(m) / f_absent(m)

Both pieces are logistic in log(margin), fitted on calibration families only: P(right | m, present) from
margin and rank; r(m) from telling margins with the truth present from margins with it removed
(missing_margin). Tested on held-out families at pi = 1, 0.75, 0.5, each test case entering once with the
truth present (weight pi) and once removed (weight 1 - pi; the top pick is then wrong by construction).
"""
import json, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize

EPS = 1e-9
def fit(x, y, w=None):
    w = np.ones(len(x)) if w is None else w
    nll = lambda p: -np.sum(w * (y * -np.logaddexp(0, -(p[0] + p[1] * x)) + (1 - y) * -np.logaddexp(0, p[0] + p[1] * x))) + 1e-3 * p[1] ** 2
    return minimize(nll, [0.0, 1.0], method="BFGS").x
sig = lambda p, x: 1 / (1 + np.exp(-(p[0] + p[1] * x)))
lg = lambda m: np.log(np.maximum(m, 0) + EPS)

def fit_stage(cal):
    right = fit(lg(cal.margin.values), (cal["rank"] == 1).values.astype(float))
    x = np.concatenate([lg(cal.margin.values), lg(cal.missing_margin.values)])
    pres = fit(x, np.concatenate([np.ones(len(cal)), np.zeros(len(cal))]))       # equal classes, so odds = density ratio
    return right, pres
def p_right(model, margin, pi):
    right, pres = model
    r = np.exp(pres[0] + pres[1] * lg(margin))
    return pi * r * sig(right, lg(margin)) / (pi * r + (1 - pi))

if __name__ == "__main__":
    d = pd.read_csv(sys.argv[1]); rng = np.random.default_rng(0); out = []
    for stage, g in d.groupby("stage", sort=False):
        cal, te = g[g.split == "cal"], g[g.split == "test"]
        model = fit_stage(cal); yt = (te["rank"] == 1).values.astype(float)
        ids = te.truth.values; uniq = np.unique(ids); idx = {u: np.where(ids == u)[0] for u in uniq}
        for pi in (1.0, 0.75, 0.5):
            p = np.concatenate([p_right(model, te.margin.values, pi), p_right(model, te.missing_margin.values, pi)])
            y = np.concatenate([yt, np.zeros(len(te))]); w = np.concatenate([np.full(len(te), pi), np.full(len(te), 1 - pi)])
            def summ(sel):
                s2 = np.concatenate([sel, sel + len(te)]); ww = w[s2] / w[s2].sum(); pp = np.clip(p[s2], 1e-6, 1 - 1e-6); yy = y[s2]
                hi = pp >= 0.9
                return dict(claimed=float(np.sum(ww * pp)), right=float(np.sum(ww * yy)), log_loss=float(-np.sum(ww * (yy * np.log(pp) + (1 - yy) * np.log(1 - pp)))),
                            base_log_loss=float(-(np.sum(ww * yy) * np.log(np.sum(ww * yy)) + (1 - np.sum(ww * yy)) * np.log(1 - np.sum(ww * yy)))),
                            share_over_90=float(np.sum(ww * hi)), right_over_90=float(np.sum(ww * hi * yy) / max(np.sum(ww * hi), 1e-12)))
            full = summ(np.arange(len(te)))
            boots = [summ(np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])) for _ in range(1000)]
            gap = [b["claimed"] - b["right"] for b in boots]; r90 = [b["right_over_90"] for b in boots if b["share_over_90"] > 0]
            row = dict(stage=stage, pi=pi, n_test=len(te), **full, gap_ci95=[float(np.quantile(gap, q)) for q in (.025, .975)],
                       right_over_90_ci95=[float(np.quantile(r90, q)) for q in (.025, .975)] if r90 else None)
            out.append(row)
            if stage in ("Independent", "Shared", "Single"):
                print(f"{stage:11s} pi={pi:.2f} claimed {full['claimed']:.3f} right {full['right']:.3f} (gap CI {row['gap_ci95'][0]:+.3f},{row['gap_ci95'][1]:+.3f}) | log loss {full['log_loss']:.3f} vs constant {full['base_log_loss']:.3f}"
                      f" | says >=90% for {100 * full['share_over_90']:.0f}% of cases, right {100 * full['right_over_90']:.0f}%" + (f" (CI {100 * row['right_over_90_ci95'][0]:.0f}-{100 * row['right_over_90_ci95'][1]:.0f})" if r90 else ""))
    if len(sys.argv) > 2: open(sys.argv[2], "w").write(json.dumps(out, indent=1))
