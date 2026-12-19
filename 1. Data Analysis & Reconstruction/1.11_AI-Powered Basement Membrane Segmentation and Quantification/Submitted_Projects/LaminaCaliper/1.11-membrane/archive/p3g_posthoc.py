"""P3g POST-HOC (added after the results were seen; not pre-registered; changes no gate or parameter).

1. Error breakdown of the saved held-out predictions: F1 at 25/50/100 nm (metric_v2) and where the
   drawn pixels / expert pixels lie relative to each other.
2. Code check on synthetic images with a known answer, using the same stage 1-3 functions:
   A = one dark line on the marked centre; B = two dark lines 58 nm either side of an unmarked,
   bright centre (the shape reported for the real membrane).
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import filters as F

import p3g_method as G

M, PX = G.M, G.PX
BINS = [0, 25, 50, 75, 150, np.inf]
LAB = ["0-25", "25-50", "50-75", "75-150", ">150"]


def breakdown():
    preds = np.load(G.OUT / "p3g_predictions.npz")
    rows = []
    for iid in G.TRAIN:
        d = G.get_data(iid)
        P = np.argwhere(M.skel(preds[iid], PX))
        drawn = d.tree.query(P)[0] * PX
        found = G.cKDTree(P).query(d.G)[0] * PX
        r = dict(kind="real", image=f"TEM {iid}", pixel_nm=G.NATIVE_PX[iid])
        for tol in (25, 50, 100):
            r[f"f1_{tol}"] = M.centreline_f1(preds[iid], d.gt, PX, tol)["f1"]
        for name, v in (("drawn", drawn), ("expert", found)):
            share = np.histogram(v, BINS)[0] / len(v)
            r.update({f"{name}_share_{k}nm": s for k, s in zip(LAB, share)})
        rows.append(r)
    return rows


def synthetic(x):
    """x = the fitted point chosen by most folds; also re-run at the two largest scales."""
    n = 1100
    s = np.linspace(0, 1, 6000)
    cx, cy = 80 + 940 * s, 550 + 160 * np.sin(2 * np.pi * 1.2 * s)
    on = np.zeros((n, n), bool)
    on[np.round(cy).astype(int), np.round(cx).astype(int)] = True
    dist = ndi.distance_transform_edt(~on) * PX
    line = lambda offset: np.exp(-0.5 * ((dist - offset) / (14 / 2.355)) ** 2)
    rows = []
    tmp = Path(tempfile.mkdtemp())
    real_cache, G.CACHE = G.CACHE, tmp
    for case, offset in (("A_one_line_on_centre", 0.0), ("B_two_lines_58nm_off", 58.0)):
        rng = np.random.default_rng(G.SEED)
        img = 140 - 60 * line(offset) + ndi.gaussian_filter(rng.normal(0, 1, (n, n)), 1) * 20
        for sigma in (x[1], 36.0, 60.0):
            iid = f"{case}_{sigma:g}"
            d = tmp / iid
            d.mkdir()
            np.save(d / "gt.npy", dist <= M.BRUSH_NM / 2)
            r = getattr(F, x[0])(img, sigmas=[sigma / PX], black_ridges=True)
            srt = np.sort(r, axis=None)
            np.save(d / f"rank_{x[0]}_{sigma:g}.npy",
                    np.floor(np.searchsorted(srt, r, side="left") / r.size * 65535).astype(np.uint16))
            data = G.ImageData(iid)
            pred = G.detect(G.components(data, x[0], sigma, x[2]), data.gt.shape, *x[3:])
            m = M.centreline_f1(pred, data.gt, PX, 50)
            P = np.argwhere(M.skel(pred, PX))
            off = np.median(data.tree.query(P)[0]) * PX if len(P) else np.nan
            rows.append(dict(kind="synthetic", image=case, sigma_nm=sigma, f1_50=m["f1"],
                             precision=m["precision"], recall=m["recall"], median_drawn_offset_nm=off))
    G.CACHE = real_cache
    return rows


if __name__ == "__main__":
    G.log("POST-HOC start, seed", G.SEED)
    folds = pd.read_csv(G.OUT / "p3g_folds.csv")
    cols = list(G.NAMES)
    x = folds.groupby(cols).size().idxmax()
    x = (x[0], float(x[1]), *(float(v) for v in x[2:]))
    R = pd.DataFrame(breakdown())
    S = pd.DataFrame(synthetic(x))
    pd.concat([R, S]).to_csv(G.OUT / "p3g_posthoc.csv", index=False)
    pd.set_option("display.width", 200)
    print(R[["image", "f1_25", "f1_50", "f1_100"] + [f"drawn_share_{k}nm" for k in LAB]].round(2).to_string(index=False))
    print(R[["image"] + [f"expert_share_{k}nm" for k in LAB]].round(2).to_string(index=False))
    print("synthetic at", x)
    print(S[["image", "sigma_nm", "f1_50", "precision", "recall", "median_drawn_offset_nm"]].round(2).to_string(index=False))
    G.log("wrote", G.OUT / "p3g_posthoc.csv")
