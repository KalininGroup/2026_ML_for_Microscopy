"""Precompute every candidate measurement and diagnostic for every ROI and view.

Nothing here looks at labels except the reference fraction, which is stored
separately and only used by the evaluation code for training-specimen selection
and final scoring.
"""
import json
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

DATA = "/home/claude/ext/michack3-reliable-sem/data/processed"
VIEWS = ["bse_low", "bse_high", "se_low", "se_high"]
SIGMA_I = [2, 4, 8, 16, 24]                 # blur scale for intensity method
TEX = [(1, 8), (2, 8), (4, 8), (4, 16), (6, 16)]   # (fine scale, energy window) for texture method


def load(roi, view):
    im = np.load(f"{DATA}/images/{roi}__{view}.npy").astype(np.float32)
    lo, hi = np.percentile(im, [1, 99])
    return np.clip((im - lo) / (hi - lo + 1e-6), 0, 1)


def otsu_dark(x):
    t = threshold_otsu(x)
    return x < t


def separability(x):
    """Otsu between-class variance divided by total variance (0..1)."""
    t = threshold_otsu(x)
    a, b = x[x < t], x[x >= t]
    w = a.size / x.size
    return float(w * (1 - w) * (a.mean() - b.mean()) ** 2 / (x.var() + 1e-12))


def thin_fraction(mask, r=4):
    """Share of a mask that disappears under opening: thin rims and grooves, not blobs."""
    if mask.sum() == 0:
        return 0.0
    opened = ndi.binary_opening(mask, structure=np.ones((3, 3)), iterations=r)
    return float(1 - opened.sum() / mask.sum())


def main():
    idx = json.load(open(f"{DATA}/index.json"))
    out = {"regions": [], "ref": {}, "cost": {}}
    for reg in idx["regions"]:
        roi = reg["roi"]
        out["regions"].append({"roi": roi, "specimen": reg["specimen"]})
        out["ref"][roi] = float(np.load(f"{DATA}/labels/{roi}.npy").mean())
        out["cost"][roi] = {v: reg["views"][v]["dwell_s"] * 1e6 * 1024 * 1024 for v in VIEWS}
        for v in VIEWS:
            im = load(roi, v)
            rec = {}
            for s in SIGMA_I:
                sm = ndi.gaussian_filter(im, s)
                rec[f"I{s}"] = float(otsu_dark(sm).mean())
                if s == 8:
                    rec["sep8"] = separability(sm)
            for a, b in TEX:
                d = im - ndi.gaussian_filter(im, a)
                lv = np.log(ndi.gaussian_filter(d * d, b) + 1e-6)
                rec[f"T{a}_{b}"] = float((lv < threshold_otsu(lv)).mean())
            raw_dark = otsu_dark(ndi.gaussian_filter(im, 1.5))
            rec["thin"] = thin_fraction(raw_dark)
            rec["noise"] = float((im - ndi.uniform_filter(im, 3)).std())
            out.setdefault("feat", {}).setdefault(roi, {})[v] = rec
            print(roi, v, "done", flush=True)
    json.dump(out, open("/home/claude/kws/features.json", "w"), indent=1)


if __name__ == "__main__":
    main()
