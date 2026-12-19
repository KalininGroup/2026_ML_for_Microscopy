"""Offline (no twin): which probabilistic model predicts 'stable repulsive' better on A's
SAVED tuning lines?  Within each sample, leave one line out, fit on the rest, predict it.

  GP-margin   GP regression on the phase margin, P(stable) = Phi((mu - 3) / sd)
  logistic    logistic regression on (ln A0, r, interaction), needs both classes
  constant    the class frequency of the training lines (baseline)

Stable = all readings repulsive and margin >= 3 deg.  Scores: Brier, log-loss, and the
calibration of GP-margin's probabilities in 5 bins.  Also: GP ln(force) prediction error.

  py -3.14 scripts/c2x_models.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from afmac.c2x import gp  # noqa: E402

OUT = ROOT / "results" / "c2x" / "offline"
M_REQ = 3.0


def main():
    res, allp = {}, {"gp": [], "logit": [], "const": [], "y": []}
    ferr = []
    for p in sorted((ROOT / "results" / "bench").glob("c0*_c2.json")):
        T = json.loads(p.read_text(encoding="utf8"))["tuning_lines"]
        T = [s for s in T if abs(s["gain"] - 15) < 1e-9]
        A = np.array([s["A0"] for s in T]); R = np.array([s["r"] for s in T])
        M = np.array([90 - s["phase_max"] for s in T]); F = np.array([s["fmax"] for s in T])
        y = np.array([(s["rep_frac"] == 1.0) and (90 - s["phase_max"] >= M_REQ) for s in T])
        box = gp.Box(A.min() * 0.8, A.max() * 1.25)
        pg, pl, pc = [], [], []
        for i in range(len(T)):
            m = np.ones(len(T), bool); m[i] = False
            mg = gp.MarginGP(box).fit(A[m], R[m], M[m])
            pg.append(float(mg.p_stable(A[i:i + 1], R[i:i + 1], M_REQ)[0]))
            try:
                pl.append(float(gp.StableClassifier(box).fit(A[m], R[m], y[m]).p_stable(A[i:i + 1], R[i:i + 1])[0]))
            except ValueError:
                pl.append(float(y[m].mean()))
            pc.append(float(y[m].mean()))
            rep = m & (M > 0)
            if y[i] and rep.sum() >= 4:
                fg = gp.ForceGP(box).fit(A[rep], R[rep], F[rep])
                mu, sd = fg.predict(A[i:i + 1], R[i:i + 1])
                ferr.append((float(np.log(F[i]) - mu[0]), float(sd[0])))
        pg, pl, pc = map(np.array, (pg, pl, pc))
        score = {}
        for k, q in (("gp", pg), ("logit", pl), ("const", pc)):
            qq = np.clip(q, 1e-3, 1 - 1e-3)
            score[k] = dict(brier=float(np.mean((q - y) ** 2)), logloss=float(-np.mean(y * np.log(qq) + (1 - y) * np.log(1 - qq))))
            allp[k] += list(q)
        allp["y"] += list(y)
        res[p.stem[:-3]] = dict(lines=len(T), stable=int(y.sum()), **score)
    y = np.array(allp["y"], float)
    pooled = {}
    for k in ("gp", "logit", "const"):
        q = np.array(allp[k]); qq = np.clip(q, 1e-3, 1 - 1e-3)
        pooled[k] = dict(brier=float(np.mean((q - y) ** 2)), logloss=float(-np.mean(y * np.log(qq) + (1 - y) * np.log(1 - qq))))
    q = np.array(allp["gp"])
    bins = np.linspace(0, 1, 6)
    calib = [dict(bin=f"{a:.1f}-{b:.1f}", n=int(((q >= a) & (q < b + 1e-9)).sum()),
                  observed=float(y[(q >= a) & (q < b + 1e-9)].mean()) if ((q >= a) & (q < b + 1e-9)).any() else None)
             for a, b in zip(bins[:-1], bins[1:])]
    fe = np.array(ferr)
    force = dict(n=len(fe), median_abs_log_error=float(np.median(np.abs(fe[:, 0]))),
                 within_2sd=float(np.mean(np.abs(fe[:, 0]) <= 2 * fe[:, 1])))
    out = dict(per_sample=res, pooled=pooled, gp_calibration=calib, force_gp=force)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model_comparison.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    for k, v in res.items():
        print(f"{k:15s} lines {v['lines']:2d} stable {v['stable']:2d}  Brier gp {v['gp']['brier']:.3f} logit {v['logit']['brier']:.3f} const {v['const']['brier']:.3f}")
    print("pooled:", {k: {m: round(x, 3) for m, x in v.items()} for k, v in pooled.items()})
    print("GP P(stable) calibration:", calib)
    print("force GP:", force)


if __name__ == "__main__":
    main()
