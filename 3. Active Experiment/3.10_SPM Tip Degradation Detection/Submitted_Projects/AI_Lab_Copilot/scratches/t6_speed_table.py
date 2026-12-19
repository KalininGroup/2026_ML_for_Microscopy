"""Track T: does the line rate vary in the training lists, and does the tip-shape error depend on it? From existing results
(results/track_t/t3_tip_removed.json, per scan, t3_doubletip); no new inference."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.official import datasets

for name in ("train", "train_sparse", "tune", "tune_sparse"):
    r = np.array([datasets.label(name, i)["line_rate_hz"] for i in range(datasets.LISTS[name]["n"])])
    print(f"{name}: line rate {r.min():.2f}..{r.max():.2f} Hz, median {np.median(r):.2f}, distinct {len(np.unique(r.round(3)))}")
rows = json.loads((Path(__file__).resolve().parents[1] / "results/track_t/t3_tip_removed.json").read_text())["rows"]
cls = {1: "blunting", 2: "fracture", 3: "double tip", 4: "debris"}
for r in rows:
    r["hz"] = datasets.label(r["list"], r["entry"])["line_rate_hz"]
print("list | class | line rate (Hz) | scans | tip-shape error network median (nominal) nm | Spearman rho (rate, error)")
from scipy.stats import spearmanr
for lst in ("tune", "tune_sparse"):
    for c, cn in cls.items():
        sel = [r for r in rows if r["list"] == lst and r["cls"] == c]
        if not sel:
            continue
        hz = np.array([r["hz"] for r in sel]); e = np.array([r["tip_rms"] for r in sel]); n = np.array([r["tip_rms_nominal"] for r in sel])
        if np.ptp(hz) < 1e-6:
            print(f"{lst} | {cn} | all {hz[0]:.2f} | {len(sel)} | {np.median(e):.2f} ({np.median(n):.2f}) | rate constant"); continue
        q = np.quantile(hz, [0, 1/3, 2/3, 1])
        for a, b in zip(q[:-1], q[1:]):
            k = (hz >= a) & (hz <= b)
            print(f"{lst} | {cn} | {a:.2f}-{b:.2f} | {k.sum()} | {np.median(e[k]):.2f} ({np.median(n[k]):.2f}) |")
        rho, p = spearmanr(hz, e); print(f"{lst} | {cn} | all | {len(sel)} | | rho {rho:+.2f} (p {p:.2f})")
