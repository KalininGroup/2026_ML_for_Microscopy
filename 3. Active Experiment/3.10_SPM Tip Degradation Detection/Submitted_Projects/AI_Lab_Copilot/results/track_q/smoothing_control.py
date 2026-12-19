"""Does the raw-data check fire when the real files are smoothed by us?
conda run -n microhack python -I results/track_q/smoothing_control.py <repo root> <data folder>

Analysis script as used on 2026-12-15 (track Q), kept for reruns."""
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import numpy as np
from scipy.ndimage import gaussian_filter
from copilot.quality import metrics, nhf
res = {}
for p in nhf.list_files(Path(sys.argv[2])):
    d = nhf.load_nhf(p)
    for name, sig in [("raw", 0), ("x0.3", (0, .3)), ("x0.5", (0, .5)), ("xy0.5", .5), ("x1", (0, 1)), ("xy1", 1), ("xy2", 2), ("y1 only", (1, 0))]:
        h = [gaussian_filter(d[k], sig) if sig else d[k] for k in ("height_trace", "height_retrace")]
        m = metrics.analyse(*h, d["error_trace"], d["error_retrace"], pixel_size_nm=d["pixel_size_nm"])
        res.setdefault(name, []).append([m["raw_ratio"], m["err_est_nolines_nm"], m["lambda_h_nm"]])
for k, v in res.items():
    v = np.array(v)
    print(f"{k:8s} raw_ratio {v[:,0].min():.3g}..{v[:,0].max():.3g}  below 0.5: {np.mean(v[:,0] < .5):.0%}  err_est_nolines median {np.median(v[:,1]):.4f}  lambda_h median {np.median(v[:,2]):.1f}")
