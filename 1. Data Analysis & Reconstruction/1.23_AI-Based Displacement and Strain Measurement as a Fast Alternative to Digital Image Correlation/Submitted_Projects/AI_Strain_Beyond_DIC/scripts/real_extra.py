"""GT-free diagnostics on the real pairs: point-to-point roughness of each field on the DIC grid and
AI-vs-DIC agreement after smoothing both to the same resolution."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi
ROOT = Path(__file__).resolve().parents[1]


def rough(g):
    out = []
    for k in range(2):
        a = g[k].copy(); m = np.isfinite(a); a[~m] = np.nanmedian(a)
        out.append((a - ndi.gaussian_filter(a, 1.5))[m])
    return float(np.median(np.sqrt(out[0] ** 2 + out[1] ** 2)))


rows = []
for name in ["bmp_x2500", "tif_x1000"]:
    z = np.load(ROOT / f"results/real/{name}.npz"); xs, ys = z["xs"], z["ys"]
    ok = np.isfinite(z["dic"]).all(0)
    r = dict(pair=name, rough_dic_px=rough(z["dic"]), rough_ai_px=rough(z["ai"][:, ys, xs]),
             rough_dis_px=rough(z["dis"][:, ys, xs]), rough_raft_px=rough(z["raft"][:, ys, xs]),
             mean_confidence_ai=float(z["conf"].mean()))
    for s in [0, 2]:
        if s:
            D = np.stack([ndi.gaussian_filter(np.nan_to_num(z["dic"][k], nan=np.nanmedian(z["dic"][k])), s) for k in range(2)])
            A = np.stack([ndi.gaussian_filter(z["ai"][k][ys, xs], s) for k in range(2)])
        else:
            D, A = z["dic"], z["ai"][:, ys, xs]
        d = np.sqrt(((A - D) ** 2).sum(0))[ok]
        r[f"median_ai_dic_px_smooth{s}"] = float(np.median(d))
        r[f"bias_u_px_smooth{s}"], r[f"bias_v_px_smooth{s}"] = [float(x) for x in np.nanmean((A - D)[:, ok], axis=1)]
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results/tables/real_diagnostics.csv", index=False)
print(df.round(4).T.to_string())
