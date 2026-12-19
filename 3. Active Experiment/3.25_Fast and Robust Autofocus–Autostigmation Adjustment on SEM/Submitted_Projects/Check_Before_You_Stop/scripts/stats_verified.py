"""95% bootstrap CIs and paired per-volume tests for the verified-stop results.
Usage: python scripts/stats_verified.py   (reads results/, writes results/stats_summary.md)"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

SPLITS = {"5-fold CV": ("cv5/methods", "cv5/methods_b25"), "Session split": ("session/methods", "session/methods_b25")}
BASE, OURS = "quadratic_line_search", "quadratic_line_search_verified_strict"
RL = {("5-fold CV", 50): 0.805, ("5-fold CV", 25): 0.661, ("Session split", 50): 0.730, ("Session split", 25): 0.594}
rng = np.random.default_rng(0); B = 10000

def per_volume(sub, method, cap):
    out = {}
    for f in sorted((Path("results") / sub / method).glob("fold*/budget_curve.json")):
        out.update(json.loads(f.read_text())[str(cap)]["per_grid_success"])
    return out

def ci(x):
    m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(axis=1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)

L = ["# Statistics: line search + verified stop (strict) vs line search and RL", "",
     f"Per-volume success, {B} bootstrap resamples over volumes (seed 0). RL values: Zhang et al., in preparation.", ""]
for split, (s50, s25) in SPLITS.items():
    L += [f"## {split}", "", "| Budget | Line search | Ours [95% CI] | Ours - line search [95% CI] | Better/worse/tied | Wilcoxon p | RL | Ours - RL [95% CI] |", "|---|---|---|---|---|---|---|---|"]
    for cap, sub in ((50, s50), (25, s25)):
        a, b = per_volume(sub, BASE, cap), per_volume(sub, OURS, cap)
        v = sorted(set(a) & set(b)); x = np.array([a[k] for k in v]); y = np.array([b[k] for k in v]); d = y - x
        lo, hi = ci(y); dlo, dhi = ci(d); bt, wr = int((d > 1e-12).sum()), int((d < -1e-12).sum())
        p = wilcoxon(y, x).pvalue if bt + wr else float("nan"); rl = RL[(split, cap)]
        L.append(f"| {cap} | {x.mean():.3f} | {y.mean():.3f} [{lo:.3f}, {hi:.3f}] | {d.mean():+.3f} [{dlo:+.3f}, {dhi:+.3f}] | {bt}/{wr}/{len(v)-bt-wr} | {p:.2g} | {rl:.3f} | {y.mean()-rl:+.3f} [{lo-rl:+.3f}, {hi-rl:+.3f}] |")
    L.append("")
L.append("Note: means are over volumes; the README session table averages over the 7 sessions, as the preprint does.")
Path("results/stats_summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
