"""Metric v2 (P2): tolerance-based centreline metric + synthetic self-test.

Library:  skel, centreline_f1, cl_dice, area_ratio, dice_bin
Script:   python metric_v2.py     -> runs the synthetic self-test only (no real data),
                                    writes results/p2_metric/p2_synthetic_checks.csv

Everything is measured on a pixel grid of px_nm nm; the tolerance is given in nm, so it is the
same physical distance on every image. Criteria: results/p2_metric/p2_metric_criteria.json.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parents[1]
P2 = ROOT / "results" / "p2_metric"
MIN_COMP_NM = 500          # same rule as detector_v5_rf.clean
SEED = 0
PX_NM = 5.51
BRUSH_NM = 84


# ------------------------------------------------------------------ library
def skel(binary, px_nm):
    """Skeleton after dropping connected components whose centreline is shorter than 500 nm."""
    b = np.asarray(binary).astype(bool)
    if not b.any():
        return np.zeros_like(b)
    sk = skeletonize(b)
    lab, n = ndi.label(b, structure=np.ones((3, 3)))
    L = ndi.sum(sk, lab, np.arange(1, n + 1)) * px_nm
    keep = np.r_[False, L >= MIN_COMP_NM][lab]
    return sk & keep


def _frac_within(a_sk, b_sk, r_px):
    """Share of pixels of skeleton a lying within r_px of any pixel of skeleton b."""
    if a_sk.sum() == 0:
        return float("nan")
    if b_sk.sum() == 0:
        return 0.0
    d = ndi.distance_transform_edt(~b_sk)
    return float((d[a_sk] <= r_px).mean())


def _hm(p, r):
    if not (np.isfinite(p) and np.isfinite(r)) or p + r == 0:
        return 0.0 if (np.isfinite(p) and np.isfinite(r)) else float("nan")
    return float(2 * p * r / (p + r))


def centreline_f1(pred, gt, px_nm, tol_nm=50):
    sp, sg = skel(pred, px_nm), skel(gt, px_nm)
    r = tol_nm / px_nm
    p, rc = _frac_within(sp, sg, r), _frac_within(sg, sp, r)
    return dict(precision=p, recall=rc, f1=_hm(p, rc), n_pred=int(sp.sum()), n_gt=int(sg.sum()))


def cl_dice(pred, gt, px_nm):
    pred, gt = np.asarray(pred).astype(bool), np.asarray(gt).astype(bool)
    sp, sg = skel(pred, px_nm), skel(gt, px_nm)
    tp = float((sp & gt).sum() / sp.sum()) if sp.sum() else float("nan")
    ts = float((sg & pred).sum() / sg.sum()) if sg.sum() else float("nan")
    return _hm(tp, ts)


def area_ratio(pred, gt):
    g = np.asarray(gt).sum()
    return float(np.asarray(pred).sum() / g) if g else float("nan")


def dice_bin(a, b):
    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


# ------------------------------------------------------------------ synthetic cases
N = 1000


def _curve(n=20000):
    """Smooth sinusoidal centreline in pixels, with unit normals and arc length (px)."""
    s = np.linspace(0, 1, n)
    x = 60 + 880 * s
    y = 500 + 140 * np.sin(2 * np.pi * 1.5 * s)
    dx, dy = np.gradient(x), np.gradient(y)
    nrm = np.hypot(dx, dy)
    tx, ty = dx / nrm, dy / nrm
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    return x, y, -ty, tx, arc


def _paint(xs, ys, width_nm):
    """Band of width_nm around the polyline points (rounded caps)."""
    pts = np.zeros((N, N), bool)
    ix, iy = np.round(xs).astype(int), np.round(ys).astype(int)
    ok = (ix >= 0) & (ix < N) & (iy >= 0) & (iy < N)
    pts[iy[ok], ix[ok]] = True
    return ndi.distance_transform_edt(~pts) <= (width_nm / PX_NM) / 2


def gt_band(shift_nm=0.0, width_nm=BRUSH_NM, drop=None):
    """GT band; shift_nm moves it across the band (along the normal); drop=(a,b) removes that
    fraction range of the arc length."""
    x, y, nx, ny, arc = _curve()
    keep = np.ones(len(x), bool)
    if drop:
        f = arc / arc[-1]
        keep = ~((f >= drop[0]) & (f <= drop[1]))
    off = shift_nm / PX_NM
    return _paint((x + off * nx)[keep], (y + off * ny)[keep], width_nm), arc[-1] * PX_NM


def noise_blobs(gt, rng, n_blobs=30, length_nm=600):
    """n_blobs straight false bands of ~length_nm, placed away from GT and from each other."""
    occ = ndi.distance_transform_edt(~gt) <= 45          # keep >= ~250 nm from the true band
    out = np.zeros_like(gt)
    L = length_nm / PX_NM
    placed, tries = 0, 0
    while placed < n_blobs and tries < 20000:
        tries += 1
        c = rng.uniform(70, N - 70, 2); a = rng.uniform(0, np.pi)
        t = np.linspace(-L / 2, L / 2, 400)
        b = _paint(c[0] + t * np.cos(a), c[1] + t * np.sin(a), BRUSH_NM)
        if (b & occ).any():
            continue
        out |= b; placed += 1
        occ = occ | (ndi.distance_transform_edt(~b) <= 22)
    return out, placed


def jitter_band(sigma_nm, rng, spacing_nm=BRUSH_NM, width_nm=BRUSH_NM):
    """S6 jitter: the centreline is displaced along its normal by independent Gaussian draws
    (std sigma_nm) at control points spaced spacing_nm apart (= the brush width), joined by a
    smooth monotone (PCHIP) curve, so the band width stays width_nm while the errors vary
    along the line (unlike the rigid shift of S1, where every point moves by the same amount)."""
    from scipy.interpolate import PchipInterpolator
    x, y, nx, ny, arc = _curve()
    ctrl = np.r_[np.arange(0, arc[-1], spacing_nm / PX_NM), arc[-1]]
    d = rng.normal(0, sigma_nm / PX_NM, len(ctrl)) if sigma_nm > 0 else np.zeros(len(ctrl))
    off = PchipInterpolator(ctrl, d)(arc)
    return _paint(x + off * nx, y + off * ny, width_nm)


def cases():
    rng = np.random.default_rng(SEED)
    gt, length_nm = gt_band()
    out = [("S1_shift", f"{s}", gt_band(shift_nm=s)[0], s) for s in (0, 20, 40, 60, 80, 120, 200)]
    out.append(("S2_gap", "20pct_removed", gt_band(drop=(0.40, 0.60))[0], np.nan))
    out.append(("S3_fat", "3x_width", gt_band(width_nm=3 * BRUSH_NM)[0], np.nan))
    out.append(("S4_noise", "30_blobs", None, np.nan))
    out.append(("S5_thin", "1px_line", skeletonize(gt), np.nan))
    nb, placed = noise_blobs(gt, rng)
    out = [(a, b, (gt | nb) if c is None else c, d) for a, b, c, d in out]
    return gt, length_nm, placed, out


def run_selftest():
    t0 = time.strftime("%Y-%m-%d %H:%M:%S")
    print(t0, "metric_v2 synthetic self-test; args", sys.argv[1:], "seed", SEED, "px_nm", PX_NM, flush=True)
    gt, length_nm, placed, cs = cases()
    print(f"GT band: width {BRUSH_NM} nm, centreline ~{length_nm:.0f} nm; noise blobs placed {placed}/30", flush=True)
    rows = []
    for case, variant, pred, shift in cs:
        r = dict(case=case, variant=variant, shift_nm=shift, dice=dice_bin(pred, gt),
                 clDice=cl_dice(pred, gt, PX_NM), area_ratio=area_ratio(pred, gt))
        for tol in (25, 50, 100):
            m = centreline_f1(pred, gt, PX_NM, tol)
            r[f"f1_{tol}"] = m["f1"]
            if tol == 50:
                r["precision_50"], r["recall_50"] = m["precision"], m["recall"]
        rows.append(r)
    rng6 = np.random.default_rng(SEED + 6)            # separate stream: S1-S5 numbers do not change
    for sg in (0, 10, 20, 30, 50, 80):
        pred = jitter_band(sg, rng6)
        r = dict(case="S6_jitter", variant=f"{sg}", shift_nm=np.nan, dice=dice_bin(pred, gt),
                 clDice=cl_dice(pred, gt, PX_NM), area_ratio=area_ratio(pred, gt))
        for tol in (25, 50, 100):
            m = centreline_f1(pred, gt, PX_NM, tol)
            r[f"f1_{tol}"] = m["f1"]
            if tol == 50:
                r["precision_50"], r["recall_50"] = m["precision"], m["recall"]
        rows.append(r)
    D = pd.DataFrame(rows)
    P2.mkdir(parents=True, exist_ok=True)
    fn = P2 / "p2_synthetic_checks.csv"
    D.to_csv(fn, index=False)
    print(D.round(3).to_string(index=False), flush=True)

    s1 = D[D.case == "S1_shift"].set_index("shift_nm")
    g2, g3 = D[D.case == "S2_gap"].iloc[0], D[D.case == "S3_fat"].iloc[0]
    g4, g5 = D[D.case == "S4_noise"].iloc[0], D[D.case == "S5_thin"].iloc[0]
    G = {
        "G1": bool((s1.loc[[0, 20, 40], "f1_50"] >= 0.95).all()),
        "G2": bool(s1.loc[80, "f1_50"] <= 0.50 and s1.loc[200, "f1_50"] <= 0.10),
        "G3": bool(abs((1 - g2.recall_50) - 0.20) <= 0.05 and g2.precision_50 >= 0.95),
        "G4": bool(g4.precision_50 < 0.60 and g4.recall_50 >= 0.90),
        "G5": bool(g3.f1_50 >= 0.90 and g5.f1_50 >= 0.90 and abs(g3.dice - g5.dice) > 0.30),
    }
    print(f"G2 detail: F1@50 at 200 nm = {s1.loc[200, 'f1_50']:.3f} (stop rule: > 0.30 means matching is wrong)")
    print(f"G3 detail: recall fall = {100*(1-g2.recall_50):.1f} points, precision {g2.precision_50:.3f}")
    print(f"G5 detail: fat F1 {g3.f1_50:.3f} Dice {g3.dice:.3f}; thin F1 {g5.f1_50:.3f} Dice {g5.dice:.3f}")
    print("VERDICT", {k: ("PASS" if v else "FAIL") for k, v in G.items()}, flush=True)
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "end; file written:", fn, flush=True)
    return G


if __name__ == "__main__":
    run_selftest()
