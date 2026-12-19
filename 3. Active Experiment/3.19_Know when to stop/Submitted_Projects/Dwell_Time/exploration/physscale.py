"""Blur defined in physical units (micrometres) using acquisition magnification metadata.

Pixel size comes from the dataset metadata workbook (Detail 3250x ~19.2 nm/px, Overview 600x
~104 nm/px). The data guide notes absolute calibration of registered frames is unspecified, so
we rely on the relative scale between magnifications, which is what matters for choosing a
consistent physical blur.
"""
import json
import numpy as np
import pandas as pd
import cv2
from skimage.filters import threshold_otsu

ROOT = "/home/claude/ext/michack3-reliable-sem"
DATA = f"{ROOT}/data/processed"
SIG_UM = [0.1, 0.2, 0.3, 0.45, 0.65, 1.0, 1.5]
VIEWS = ["bse_low", "bse_high", "se_low", "se_high"]


def pixel_sizes():
    meta = pd.read_excel(f"{ROOT}/data/raw/Metadata_All_Samples.xlsx")
    sel = pd.read_csv(f"{ROOT}/data/selection.csv").merge(meta, left_on="file_id", right_on="File Name")
    # nominal size per magnification (one ROI has a 0.2% variant; use the per-file value)
    return {(r.roi, r.view): float(r["Pixel Size"]) * 1e6 for _, r in sel.iterrows()}  # micrometres


def load_f(roi, view):
    im = np.load(f"{DATA}/images/{roi}__{view}.npy").astype(np.float32)
    lo, hi = np.percentile(im, [1, 99])
    return np.clip((im - lo) / (hi - lo + 1e-6), 0, 1)


def main():
    px = pixel_sizes()
    idx = json.load(open(f"{DATA}/index.json"))
    out = {}
    for reg in idx["regions"]:
        roi = reg["roi"]
        out[roi] = {}
        for v in VIEWS:
            im = load_f(roi, v)
            res = {"px_um": px[(roi, v)]}
            for s in SIG_UM:
                sp = s / px[(roi, v)]
                sm = cv2.GaussianBlur(im, (0, 0), sp)
                res[f"G{s}"] = float((sm < threshold_otsu(sm)).mean())
            out[roi][v] = res
        print(roi, {k: round(val, 3) for k, val in out[roi]["bse_low"].items()}, flush=True)
    json.dump(out, open("/home/claude/kws/phys_cache.json", "w"), indent=1)


if __name__ == "__main__":
    main()
