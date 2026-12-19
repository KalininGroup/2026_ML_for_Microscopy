"""Planted-truth generator: synthetic FIB-SEM lamella images with known masks
and known, quantified degradations.

Writes a directory that has exactly the layout of the real release, so the
production entry point (src/score.py) reads it unchanged:

    <out>/labels_mono.csv      one candidate per image, family + level known
    <out>/labels_recov.csv     four candidates per image, one is "proofread"
    <out>/labels_corrupt.csv   deliberately broken masks plus a clean twin
    <out>/truth_*.csv          the planted answer, read only by the battery
    <out>/data/...             .tif images and masks

Nothing here reads key.csv or any real pixel. The degradation amounts are
written down first and the images are produced from them.
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np
import tifffile
from scipy import ndimage as ndi

H = W = 384
CLASS_MEAN = {0: 0.12, 1: 0.46, 2: 0.63, 3: 0.86}     # vacuum, bulk, lamella, Pt
CLASS_TEX = {0: 0.025, 1: 0.055, 2: 0.045, 3: 0.040}


# ------------------------------------------------------------ truth geometry

def make_truth(rng: np.random.Generator) -> np.ndarray:
    """Ground-truth label map of a cryo-FIB lamella: vacuum, bulk, lamella, Pt."""
    m = np.ones((H, W), dtype=np.int32)                      # bulk
    x = np.arange(W)
    y0 = (0.22 * H + 6 * np.sin(2 * np.pi * x / (W / 1.7) + rng.uniform(0, 6))
          + rng.uniform(-10, 10)).astype(int)
    yy = np.arange(H)[:, None]
    m[yy < y0[None, :]] = 0                                  # vacuum above
    pt = int(rng.integers(9, 15))
    for i, y in enumerate(y0):
        m[y:y + pt, i] = 3                                   # platinum cap
    lam_w = int(rng.integers(34, 56))
    cx = W // 2 + int(rng.integers(-30, 30))
    depth = int(rng.integers(130, 190))
    trench = int(rng.integers(60, 95))
    for i, y in enumerate(y0):
        top = y + pt
        if abs(i - cx) <= lam_w // 2:
            m[top:top + depth, i] = 2                        # lamella
        elif lam_w // 2 < abs(i - cx) <= lam_w // 2 + trench:
            m[top:top + depth, i] = 0                        # milled trench
    for _ in range(int(rng.integers(3, 8))):                 # contamination
        r = int(rng.integers(3, 7))
        cy, cxx = int(rng.integers(r, H - r)), int(rng.integers(r, W - r))
        yg, xg = np.ogrid[-r:r + 1, -r:r + 1]
        m[cy - r:cy + r + 1, cxx - r:cxx + r + 1][yg ** 2 + xg ** 2 <= r * r] = 3
    return m


def render(mask: np.ndarray, rng: np.random.Generator,
           noise: float = 0.035) -> np.ndarray:
    """Render an SEM-like image from the truth mask: class contrast, texture,
    curtaining stripes, slow shading, blur, detector noise."""
    img = np.zeros((H, W), dtype=np.float64)
    for v, mu in CLASS_MEAN.items():
        sel = mask == v
        if sel.any():
            img[sel] = mu + rng.normal(0, CLASS_TEX[v], int(sel.sum()))
    stripes = 0.03 * np.sin(2 * np.pi * np.arange(W) / rng.uniform(5, 11))
    img += stripes[None, :] * (mask == 0)
    gy, gx = np.mgrid[0:H, 0:W]
    img += 0.06 * (gx / W) - 0.03 * (gy / H)
    img = ndi.gaussian_filter(img, 1.4)
    img += rng.normal(0, noise, img.shape)
    return img.astype(np.float32)


# -------------------------------------------------------------- degradations
# level 0 is always the identity; the amount grows with level.

def _disk(k: int) -> np.ndarray:
    yg, xg = np.ogrid[-k:k + 1, -k:k + 1]
    return (yg ** 2 + xg ** 2) <= k * k


def deg_dilate(m, lvl, rng):
    k = [0, 1, 2, 4, 8][lvl]
    if k == 0:
        return m.copy()
    out = m.copy()
    for v in sorted(np.unique(m)):
        if v == 0:
            continue
        out[ndi.binary_dilation(m == v, _disk(k))] = v
    return out


def deg_erode(m, lvl, rng):
    k = [0, 1, 2, 4, 8][lvl]
    if k == 0:
        return m.copy()
    out = m.copy()
    for v in sorted(np.unique(m)):
        if v == 0:
            continue
        lost = (m == v) & ~ndi.binary_erosion(m == v, _disk(k))
        out[lost] = 0
    return out


def deg_jitter(m, lvl, rng):
    a = [0.0, 1.5, 3.0, 6.0, 12.0][lvl]
    if a == 0:
        return m.copy()
    dy = ndi.gaussian_filter(rng.normal(0, 1, m.shape), 18) * 40 * a
    dx = ndi.gaussian_filter(rng.normal(0, 1, m.shape), 18) * 40 * a
    yg, xg = np.mgrid[0:H, 0:W]
    return ndi.map_coordinates(m, [np.clip(yg + dy, 0, H - 1),
                                   np.clip(xg + dx, 0, W - 1)],
                               order=0, mode="nearest").astype(np.int32)


def deg_shift(m, lvl, rng):
    d = [0, 2, 4, 8, 16][lvl]
    return np.roll(np.roll(m, d, axis=0), d, axis=1) if d else m.copy()


def deg_false(m, lvl, rng):
    n = [0, 1, 3, 6, 12][lvl]
    out = m.copy()
    vals = [v for v in np.unique(m) if v != 0]
    for _ in range(n):
        r = int(rng.integers(8, 22))
        cy, cx = int(rng.integers(r, H - r)), int(rng.integers(r, W - r))
        yg, xg = np.ogrid[-r:r + 1, -r:r + 1]
        patch = out[cy - r:cy + r + 1, cx - r:cx + r + 1]
        patch[(yg ** 2 + xg ** 2) <= r * r] = int(rng.choice(vals))
    return out


def deg_confuse(m, lvl, rng):
    n = [0, 1, 2, 4, 8][lvl]
    out = m.copy()
    vals = [v for v in np.unique(m)]
    for _ in range(n):
        s = 48
        cy, cx = int(rng.integers(0, H - s)), int(rng.integers(0, W - s))
        patch = out[cy:cy + s, cx:cx + s]
        here = np.unique(patch)
        src = int(rng.choice(here))
        dst = int(rng.choice([v for v in vals if v != src]))
        patch[patch == src] = dst
    return out


FAMILIES = {"dilate": deg_dilate, "erode": deg_erode, "jitter": deg_jitter,
            "shift": deg_shift, "false": deg_false, "confuse": deg_confuse}
N_LEVELS = 5


def true_dice(a: np.ndarray, b: np.ndarray) -> float:
    """Macro Dice, written here independently of the module under test."""
    ds = []
    for c in sorted(set(np.unique(a)).union(np.unique(b))):
        ta, tb = (a == c), (b == c)
        s = int(ta.sum()) + int(tb.sum())
        if s:
            ds.append(2.0 * int((ta & tb).sum()) / s)
    return float(sum(ds) / len(ds)) if ds else 0.0


# ------------------------------------------------------------------- writing

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bases", type=int, default=3)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261217)
    a = ap.parse_args()
    root = a.out
    os.makedirs(os.path.join(root, "data"), exist_ok=True)
    rng = np.random.default_rng(a.seed)

    def put(rel, arr):
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tifffile.imwrite(p, arr)
        return rel

    # ---- 1. monotonicity set: one candidate per image_id
    mono, tmono = [], []
    for b in range(a.bases):
        truth = make_truth(rng)
        img = render(truth, rng)
        ip = put(f"data/mono/base{b}_image.tif", img)
        put(f"data/mono/base{b}_truth.tif", truth.astype(np.uint8))
        for fi, (fam, fn) in enumerate(FAMILIES.items()):
            for lvl in range(N_LEVELS):
                sub = np.random.default_rng(a.seed + 1000 * b + 100 * fi + lvl)
                m = fn(truth, lvl, sub).astype(np.uint8)
                iid = f"mono_{fam}_{lvl}_b{b}"
                lp = put(f"data/mono/{iid}.tif", m)
                mono.append({"image_id": iid, "slot": "A", "image": ip, "label": lp})
                tmono.append({"image_id": iid, "family": fam, "level": lvl,
                              "base": b, "dice_to_truth": true_dice(truth, m)})

    # ---- 2. recovery sets: four candidates, one proofread, three models.
    # Slot order comes from this generator's own RNG, never from key.csv.
    # Two difficulty tiers. "easy": model degradation levels 2-4, the regime the
    # pre-registered P2 gate was written for. "hard": levels 1-2, where the
    # models are only slightly worse than the proofread mask.
    sets = {"recov": (2, 5), "recovhard": (1, 3)}
    out_sets: dict[str, tuple[list, list]] = {}
    for tag, (lo, hi) in sets.items():
        recov, trecov = [], []
        for t in range(a.trials):
            truth = make_truth(rng)
            img = render(truth, rng)
            ip = put(f"data/{tag}/t{t:03d}_image.tif", img)
            put(f"data/{tag}/t{t:03d}_truth.tif", truth.astype(np.uint8))
            cands = {}
            # proofread: human-corrected, close to truth but not pixel-perfect
            cands["proofread"] = deg_jitter(truth, 1, rng)
            fams = list(rng.choice(list(FAMILIES), size=3, replace=False))
            for i, fam in enumerate(fams, start=1):
                lvl = int(rng.integers(lo, hi))
                cands[f"model_{i}"] = FAMILIES[fam](truth, lvl, rng)
            roles = list(cands)
            rng.shuffle(roles)
            iid = f"{tag}_t{t:03d}"
            for slot, role in zip("ABCD", roles):
                m = cands[role].astype(np.uint8)
                lp = put(f"data/{tag}/{iid}_{slot}.tif", m)
                recov.append({"image_id": iid, "slot": slot,
                              "image": ip, "label": lp})
                trecov.append({"image_id": iid, "slot": slot, "role": role,
                               "dice_to_truth": true_dice(truth, m)})
        out_sets[tag] = (recov, trecov)
    recov, trecov = out_sets["recov"]

    # ---- 3. corruption set: each must be caught; clean twin must pass
    corr, tcorr = [], []
    truth = make_truth(rng)
    img = render(truth, rng)
    ip = put("data/corrupt/image.tif", img)
    bad = {
        "clean_twin": truth.astype(np.uint8),
        "empty": np.zeros((H, W), np.uint8),
        "constant": np.full((H, W), 7, np.uint8),
        "noise": rng.integers(0, 4, (H, W)).astype(np.uint8),
        "wrong_shape": truth[: H // 2, : W // 2].astype(np.uint8),
    }
    for name, m in bad.items():
        lp = put(f"data/corrupt/{name}.tif", m)
        corr.append({"image_id": f"corrupt_{name}", "slot": "A",
                     "image": ip, "label": lp})
        tcorr.append({"image_id": f"corrupt_{name}", "case": name,
                      "expect": "pass" if name == "clean_twin" else "caught"})
    # non-finite image, clean mask
    bad_img = img.astype(np.float32).copy()
    bad_img[10:20, 10:20] = np.nan
    ipn = put("data/corrupt/image_nan.tif", bad_img)
    lp = put("data/corrupt/for_nan.tif", truth.astype(np.uint8))
    corr.append({"image_id": "corrupt_nonfinite_image", "slot": "A",
                 "image": ipn, "label": lp})
    tcorr.append({"image_id": "corrupt_nonfinite_image",
                  "case": "nonfinite_image", "expect": "caught"})

    def dump(name, rows):
        p = os.path.join(root, name)
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {p} rows={len(rows)}")

    dump("labels_mono.csv", mono)
    dump("truth_mono.csv", tmono)
    dump("labels_recov.csv", recov)
    dump("truth_recov.csv", trecov)
    dump("labels_recovhard.csv", out_sets["recovhard"][0])
    dump("truth_recovhard.csv", out_sets["recovhard"][1])
    dump("labels_corrupt.csv", corr)
    dump("truth_corrupt.csv", tcorr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
