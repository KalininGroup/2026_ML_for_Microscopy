"""Score A3 variants (and the official baseline, when stored) on labeled training draws.

Usage: .venv/bin/python approaches/a3/evaluate_train.py REFS.npz TRAIN.npz FIT.json OUT.json [--boot]

Uses the same Matcher as the worker with the predeclared variant params. Metrics follow the official scorer:
exact (all equal), near (|dtheta| <= 0.02 deg, |deps| <= 1, equal w0w1, same 0.021/1.0001 tolerances as the pinned
scorer, never optimized), weighted S = (easy + 2 medium + 3 hard)/6. With --boot, paired percentile bootstrap of
Delta S versus the baseline: resample draws within each level with the same indices for both methods, 10,000
replicates, seed 3103. Writes aggregates only (no per-draw rows).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from matcher import Matcher  # noqa: E402
from variants import ORDER, params_for  # noqa: E402

LEVELS = ("easy", "medium", "hard")
WEIGHTS = {"easy": 1, "medium": 2, "hard": 3}
PROFILES = ("noisy-tip", "warm-broad", "miscalibrated", "mixed")


def hits(pred, tr):
    dt = np.abs(pred[:, 0] - tr["theta"])
    de = np.abs(pred[:, 1] - tr["eps"])
    same = np.abs(pred[:, 2] - tr["w0w1"]) < 1e-6
    near = (dt <= 0.021) & (de <= 1.0001) & same
    exact = (dt < 1e-6) & (de < 1e-6) & same
    return near, exact, dt, de, same


def weighted(near, level):
    return sum(WEIGHTS[l] * near[level == l].mean() for l in LEVELS) / 6


def summary(pred, tr):
    near, exact, dt, de, same = hits(pred, tr)
    lv, pr = tr["level"], tr["profile"]
    out = {"S": float(weighted(near, lv)), "levels": {}, "profiles": {}}
    for l in LEVELS:
        m = lv == l
        out["levels"][l] = dict(n=int(m.sum()), near=int(near[m].sum()), exact=int(exact[m].sum()),
                                near_rate=float(near[m].mean()), exact_rate=float(exact[m].mean()),
                                mean_dtheta=float(dt[m].mean()), mean_deps=float(de[m].mean()),
                                r_correct=float(same[m].mean()))
    for p in PROFILES:
        for l in LEVELS:
            m = (pr == p) & (lv == l)
            out["profiles"][f"{p}/{l}"] = dict(n=int(m.sum()), near_rate=float(near[m].mean()),
                                               r_correct=float(same[m].mean()))
    rs = (0.7, 0.8, 0.9)
    out["r_confusion"] = [[int(((np.abs(tr["w0w1"] - a) < 1e-6) & (np.abs(pred[:, 2] - b) < 1e-6)).sum())
                           for b in rs] for a in rs]
    return out


def bootstrap(near_a, near_b, level, reps=10000, seed=3103):
    rng = np.random.default_rng(seed)
    groups = {l: np.flatnonzero(level == l) for l in LEVELS}
    diffs = np.empty(reps)
    for k in range(reps):
        s = 0.0
        for l, g in groups.items():
            idx = g[rng.integers(0, g.size, g.size)]
            s += WEIGHTS[l] * (near_a[idx].mean() - near_b[idx].mean())
        diffs[k] = s / 6
    return dict(estimate=float(weighted(near_a, level) - weighted(near_b, level)),
                lo=float(np.percentile(diffs, 2.5)), hi=float(np.percentile(diffs, 97.5)),
                reps=reps, seed=seed, method="paired percentile bootstrap within levels")


def predict_all(variant, refs, tr, fit):
    rows = [dict(theta=float(a), eps=float(b), w0w1=float(c)) for a, b, c in zip(refs["theta"], refs["eps"],
                                                                                    refs["w0w1"])]
    names = list(refs["features"])
    m = Matcher(rows, refs["mu"], names, params_for(variant, fit))
    preds, fell, ncoord, default = [], {}, [], 0
    for row in tr["F"]:
        f = dict(zip(names, row))
        p, best, J, fb = m.select(f)
        preds.append(p)
        default += best is None
        ncoord.append(len(J))
        for fam in fb:
            fell[fam] = fell.get(fam, 0) + 1
    n = len(preds)
    return np.array(preds), dict(fallback_rate={k: v / n for k, v in sorted(fell.items())},
                                 default_rate=default / n, mean_coordinates=float(np.mean(ncoord)))


def main(refs_path, train_path, fit_path, out_path, boot):
    refs, tr = np.load(refs_path), np.load(train_path)
    fit = json.loads(Path(fit_path).read_text())
    res = {"n": int(len(tr["F"])), "index_range": [int(tr["index"].min()), int(tr["index"].max()) + 1],
           "variants": {}}
    base = tr["baseline"] if tr["baseline"].size else None
    nb = hits(base, tr)[0] if base is not None else None
    if base is not None:
        res["baseline"] = summary(base, tr)
    for v in ORDER:
        pred, info = predict_all(v, refs, tr, fit)
        res["variants"][v] = dict(summary(pred, tr), **info)
        if boot and nb is not None:
            res["variants"][v]["delta_vs_baseline"] = bootstrap(hits(pred, tr)[0], nb, tr["level"])
    Path(out_path).write_text(json.dumps(res, indent=1, sort_keys=True))
    hdr = f"{'method':12s}   S     " + "  ".join(f"{l:>14s}" for l in LEVELS) + "   r-correct  fallback"
    print(hdr)
    rows = ([("baseline", res["baseline"])] if base is not None else []) + list(res["variants"].items())
    for name, s in rows:
        lv = "  ".join(f"{s['levels'][l]['near']:4d}/{s['levels'][l]['n']:<4d}ex{s['levels'][l]['exact']:4d}"
                       for l in LEVELS)
        rc = np.mean([s["levels"][l]["r_correct"] for l in LEVELS])
        fb = s.get("fallback_rate", {})
        d = s.get("delta_vs_baseline")
        extra = f"  dS {d['estimate']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}]" if d else ""
        print(f"{name:12s} {s['S']:.3f}  {lv}   {rc:.3f}  {fb}{extra}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(*args[:4], boot="--boot" in sys.argv)
