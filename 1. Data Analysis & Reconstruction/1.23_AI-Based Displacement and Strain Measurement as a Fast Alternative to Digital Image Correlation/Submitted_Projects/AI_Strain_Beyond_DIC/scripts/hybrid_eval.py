"""Confidence-triggered fallback: AI everywhere, classical IC-GN only where confidence < thr.

Evaluated on the held-out half of the synthetic test set (cache from benchmark_synth.py).
"""
import glob, pickle, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aidic.dic import SubsetDIC  # noqa: E402
from aidic.uncertainty import features  # noqa: E402

cal = pickle.load(open(ROOT / "models/calibrator.pkl", "rb"))
files = sorted(glob.glob(str(ROOT / "results/cache/synth_[0-9]*.npz")))
dic = SubsetDIC(subset=31, step=8, search=3, device="cuda")
rows = []
for i, f in enumerate(files):
    if i % 2 == 0:
        continue  # calibration half
    z = np.load(f)
    ref, de = z["ref"].astype(np.float32) / 255, z["deff"].astype(np.float32) / 255
    ai = z["ens"]
    conf = cal.predict(features(ref, de, ai, z["ens_sa"], z["ens_se"], z["ens_bwd"]))
    xs, ys = z["xs"], z["ys"]
    gt = z["gt"][:, ys, xs]
    ok = z["valid"][ys, xs] & ~z["disc"][ys, xs]
    aig = ai[:, ys, xs]
    dicg = np.stack([z["dic_u"], z["dic_v"]])
    for thr in [0.3, 0.5, 0.7]:
        low = conf < thr
        hyb = aig.copy()
        n_fb = int(low[ys, xs].sum())
        t = 0.0
        if n_fb:
            r = dic.run(ref, de, roi=low, init=ai)
            t = r.time_s
            rep = np.isfinite(r.u) & low[ys, xs]
            hyb[0][rep], hyb[1][rep] = r.u[rep], r.v[rep]
        for name, fld in [("AI (RefineNet x3)", aig), ("DIC (IC-GN)", dicg), (f"hybrid thr={thr}", hyb)]:
            if name != f"hybrid thr={thr}" and thr != 0.5:
                continue
            e = np.sqrt(((fld - gt) ** 2).sum(0))
            m = ok & np.isfinite(e)
            rows.append(dict(i=i, kind=str(z["kind"]), method=name, rmse_px=float(np.sqrt(np.mean(e[m] ** 2))),
                             p99_px=float(np.percentile(e[m], 99)),
                             frac_dic_points=n_fb / xs.size if "hybrid" in name else (1.0 if "DIC" in name else 0.0),
                             dic_time_s=t if "hybrid" in name else np.nan))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results/tables/hybrid_fallback.csv", index=False)
s = df.groupby("method").agg(median_rmse=("rmse_px", "median"), mean_rmse=("rmse_px", "mean"), median_p99=("p99_px", "median"),
                             frac_dic_points=("frac_dic_points", "mean"))
print(s.round(4).to_string())
print(df.pivot_table(index="kind", columns="method", values="rmse_px", aggfunc="median").round(4).to_string())
s.to_csv(ROOT / "results/tables/hybrid_summary.csv")
