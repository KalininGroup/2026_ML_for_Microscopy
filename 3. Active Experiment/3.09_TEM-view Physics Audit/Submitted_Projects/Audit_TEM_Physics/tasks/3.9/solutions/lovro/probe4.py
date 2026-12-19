"""3.9: separate global normalization from within-image contrast in the HAADF findings.
For each specimen and thickness (and for STO at three camera lengths) print the global level (mean, max) and the
within-image contrast (p95/p5, the bright-column to dark-background ratio). Writes f_split.json. ~1 min, TEM-view only."""
from env import *
import temview_kit as tk, numpy as np, json
tem = tk.connect(); out = []
def row(**kw):
    tem.set(mode="stem", corrector=True, fov_nm=5, convergence_mrad=22, detector="haadf", **kw)
    I = tem.acquire().arrays["image"].astype(float); p5, p95 = np.percentile(I, [5, 95])
    r = dict(kw, mean=round(I.mean(), 4), max=round(I.max(), 4), contrast=round(p95 / max(p5, 1e-9), 2),
             detector_mrad=tem.state()["detector_mrad"]); out.append(r); print(r)
for sp in ("sto", "si", "au"):
    for t in (2, 10, 40, 80): row(specimen=sp, thickness_nm=t)
for L in (300, 1000, 4000): row(specimen="sto", thickness_nm=10, camera_length_mm=L)
json.dump(out, open("f_split.json", "w"), indent=1)
