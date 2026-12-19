"""Streak-ness of the lag-corrected Forward-Backward residual on DEVELOPMENT fields (Positions 1, 2).

Row (y) neighbour correlation >> column (x) neighbour correlation of the residual means scan-line-correlated noise.
Also compares the residual noise level in topography with that of the other channels (relative to channel signal std).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, shift as nd_shift
from skimage.registration import phase_cross_correlation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.smartscan_io import read_smartscan  # noqa: E402

DATA = ROOT.parents[1] / "2026_SKKU_Hackathon" / "organizer_upload_f4c949c"
CH = {"SDM": ["Z Height", "Aux4 In", "Aux5 In"], "PFM": ["Z Height", "Aux2 In", "Aux3 In"]}
rows = []
for mod, chs in CH.items():
    for ch in chs:
        for m in ("HZO", "HfO2", "ZrO2"):
            for p in ("Position 1", "Position 2"):
                f = {d: read_smartscan(next((DATA / m / p / mod).glob(f"*{ch}_{d}_*.tiff"))).values for d in ("Forward", "Backward")}
                a, b = f["Forward"], f["Backward"]
                sh, _, _ = phase_cross_correlation(a - a.mean(), b - b.mean(), upsample_factor=20)
                b = nd_shift(b, sh, order=1, mode="nearest")
                a, b = a[4:-4, 4:-4], b[4:-4, 4:-4]
                mean, diff = (a + b) / 2, a - b
                gx = np.gradient(gaussian_filter(mean, 1.0), axis=1)
                resid = diff - np.sum(diff * gx) / np.sum(gx * gx) * gx
                resid = resid - gaussian_filter(resid, 6)  # remove slow structure
                r = lambda u, v: float(np.corrcoef(u.ravel(), v.ravel())[0, 1])
                rows.append(dict(modality=mod, channel=ch, material=m, position=p, row_neighbour_corr=r(resid[:-1], resid[1:]),
                                 col_neighbour_corr=r(resid[:, :-1], resid[:, 1:]), resid_std_over_signal_std=float(resid.std() / mean.std())))
out = pd.DataFrame(rows)
out.round(4).to_csv(ROOT / "docs" / "p3_dev_noise_adjacency.csv", index=False, mode="x")
print(out.groupby(["modality", "channel"])[["row_neighbour_corr", "col_neighbour_corr", "resid_std_over_signal_std"]].median().round(3).to_string())
