"""Phase 3B supplementary diagnostics: pairwise, noise-normalised change analysis.

These label-free measurements are *supplementary* to - and never replace or modify -
the frozen 26-feature schema.  They were motivated by the B1 error analysis, which
showed that the frozen case-level summaries lose two physically decisive patterns:

1. **Temporal structure of change across all 10 frame pairs.**  After registration,
   a ``sample`` series differs only by shot noise, an ``instrument`` focus/astigmatism
   step produces a block pattern (pairs straddling the onset differ, pairs on the same
   side do not), and ``beam`` damage accumulates so dissimilarity grows with the time
   separation |i - j|.
2. **Interpolation-limited registration.**  Comparing frames at full resolution after a
   sub-pixel cubic shift leaves residuals hundreds of times above the Poisson level for
   high-count crystalline specimens, burying the physical signal.  Here every
   comparison is done on Gaussian-smoothed frames (smoothing commutes with translation
   and makes cubic interpolation accurate), the residual is normalised by the
   propagated Poisson variance of the smoothed difference, and each frame pair is
   registered by direct residual minimisation near the logged stage prediction.

Image-content convention (verified on all 30 development cases by unconstrained phase
correlation): content in frame k is displaced by ``-stage_k / pixel`` relative to frame 0.

Interpretation limits
---------------------
* Five frames only; a single noisy pair can mimic a step.
* Residual floors still depend on specimen texture and count level; the features are
  therefore mostly *within-case ratios* (step versus floor, end-to-end versus adjacent).
* Drift evidence uses the README stage-readout error (~0.02 nm) as its noise scale;
  interpolation bias and lattice aliasing can inflate it.
* Detector-fixed evidence is weak when stage motion is small.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, shift as nd_shift
from scipy.optimize import minimize

from src.phase3b.config import CASES_CSV, DATA, FEATURES_DIR

STAGE_READOUT_NM = 0.02
SMOOTH_SIGMA = 1.5          # px; Gaussian smoothing before every comparison
SEARCH_RADIUS_PX = 4.0      # px; coarse search window around the stage prediction
EDGE_PAD = 3                # px excluded at overlap borders

SUPPLEMENTARY_FEATURES = [
    "pair_floor_log",                # log1p of median adjacent-pair excess residual (texture/registration floor)
    "adjacent_step_ratio_log",       # log ratio: largest adjacent-pair change / median of the others
    "step_model_gain",               # fraction of pair-matrix variance explained by best single-onset step
    "progressive_model_gain",        # fraction explained by change proportional to |i-j|
    "step_minus_progressive",        # step_model_gain - progressive_model_gain
    "end_to_adjacent_ratio_log",     # log((R04+1)/(median adjacent+1)); accumulation indicator
    "max_pair_excess_log",           # log1p of the largest pair excess residual
    "drift_velocity_sigma",          # |fitted unlogged velocity| in stage-readout sigma per frame
    "drift_linearity",               # fraction of shift-residual variance explained by a linear-in-time drift
    "detector_fixed_pixel_z",        # max persistent detector-coordinate pixel residual (z)
    "detector_fixed_column_z",       # max persistent detector-coordinate column residual (z)
]

DIAGNOSTICS = ["step_onset_frame", "pair_matrix_json", "shift_residual_px_json"]


# --------------------------------------------------------------------------- core helpers
def _overlap(dx: float, dy: float, shape=(112, 112), pad: int = EDGE_PAD) -> np.ndarray:
    h, w = shape
    mask = np.zeros(shape, bool)
    x0, x1 = max(0, int(np.ceil(dx)) + pad), min(w, w + int(np.floor(dx)) - pad)
    y0, y1 = max(0, int(np.ceil(dy)) + pad), min(h, h + int(np.floor(dy)) - pad)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = True
    return mask


def _excess(a_s, b_s, var_s, dx, dy) -> float:
    """Mean chi^2 excess of a vs. b shifted by (dx, dy) on their valid overlap (0 = pure noise)."""
    moved = nd_shift(b_s, (dy, dx), order=3, mode="nearest")
    mask = _overlap(dx, dy)
    if mask.sum() < 400:
        return np.inf
    return float(np.mean((a_s[mask] - moved[mask]) ** 2 / var_s[mask]) - 1.0)


def _register(a_s, b_s, var_s, guess, radius) -> tuple[np.ndarray, float]:
    best = (np.inf, guess[0], guess[1])
    for gx in np.arange(-radius, radius + 1e-9, 0.5):
        for gy in np.arange(-radius, radius + 1e-9, 0.5):
            r = _excess(a_s, b_s, var_s, guess[0] + gx, guess[1] + gy)
            if r < best[0]:
                best = (r, guess[0] + gx, guess[1] + gy)
    res = minimize(lambda p: _excess(a_s, b_s, var_s, p[0], p[1]), [best[1], best[2]], method="Nelder-Mead",
                   options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 400})
    return np.asarray(res.x), float(res.fun)


def _model_gains(R: np.ndarray) -> tuple[float, float, int]:
    """Fraction of pair-matrix variance explained by step and progressive models (on log1p scale)."""
    pairs = list(combinations(range(5), 2))
    y = np.array([np.log1p(max(R[i, j], 0.0)) for i, j in pairs])
    sst = float(np.sum((y - y.mean()) ** 2)) + 1e-9
    best_step, onset = 0.0, 0
    for t in range(1, 5):
        x = np.array([1.0 if i < t <= j else 0.0 for i, j in pairs])
        if x.std() == 0:
            continue
        beta = np.polyfit(x, y, 1)
        if beta[0] <= 0:
            continue
        gain = 1 - float(np.sum((y - np.polyval(beta, x)) ** 2)) / sst
        if gain > best_step:
            best_step, onset = gain, t
    x = np.array([j - i for i, j in pairs], float)
    beta = np.polyfit(x, y, 1)
    prog = 1 - float(np.sum((y - np.polyval(beta, x)) ** 2)) / sst if beta[0] > 0 else 0.0
    return best_step, max(prog, 0.0), onset


def _detector_fixed(frames: np.ndarray, shifts: np.ndarray) -> tuple[float, float]:
    """Persistent residual in detector coordinates after removing the moving specimen.

    The specimen estimate is the median of frames aligned to frame 0; it is shifted back into
    each frame's detector coordinates and subtracted.  Features fixed to the detector stay at
    the same pixel in every residual and add coherently; specimen content does not.
    """
    aligned = np.stack([nd_shift(f, (s[1], s[0]), order=1, mode="nearest") for f, s in zip(frames, shifts)])
    reference = np.median(aligned, axis=0)
    residuals, masks = [], []
    for f, s in zip(frames, shifts):
        back = nd_shift(reference, (-s[1], -s[0]), order=1, mode="nearest")
        mask = _overlap(-s[0], -s[1], pad=EDGE_PAD + 1)
        residuals.append((f - back) / np.sqrt(np.maximum(back, 1.0)))
        masks.append(mask)
    residuals, masks = np.stack(residuals), np.stack(masks)
    valid = masks.all(axis=0)
    if valid.sum() < 400:
        return 0.0, 0.0
    mean_res = residuals.mean(axis=0)
    # robust standardisation of the persistent map
    vals = mean_res[valid]
    mad = np.median(np.abs(vals - np.median(vals))) * 1.4826 + 1e-9
    z = (mean_res - np.median(vals)) / mad
    pixel_z = float(np.max(np.abs(z[valid])))
    cols = [c for c in range(z.shape[1]) if valid[:, c].sum() > 20]
    col_means = np.array([z[valid[:, c], c].mean() for c in cols])
    col_sd = np.median(np.abs(col_means - np.median(col_means))) * 1.4826 + 1e-9
    column_z = float(np.max(np.abs(col_means - np.median(col_means))) / col_sd)
    return pixel_z, column_z


# --------------------------------------------------------------------------- per-case extraction
def extract_case(frames: np.ndarray, stage_nm: np.ndarray, pixel_a: float) -> dict:
    frames = np.asarray(frames, float)
    stage_px = np.asarray(stage_nm, float) * 10.0 / pixel_a
    stage_px = stage_px - stage_px[0]
    sigma_px = STAGE_READOUT_NM * 10.0 / pixel_a
    smoothed = [gaussian_filter(f, SMOOTH_SIGMA) for f in frames]
    # Var of the smoothed difference of two Poisson frames ~ (mean_a + mean_b) / (4 pi s^2)
    var = [2.0 * np.maximum(s, 1.0) / (4 * np.pi * SMOOTH_SIGMA**2) for s in smoothed]

    # 1) register each frame to frame 0 near the logged stage prediction (content moves by -stage;
    #    shifting frame k by +stage brings it back onto frame 0)
    shifts = np.zeros((5, 2))
    for k in range(1, 5):
        shifts[k], _ = _register(smoothed[0], smoothed[k], var[0], stage_px[k], SEARCH_RADIUS_PX)

    # 2) all 10 pairs, each refined locally around the implied relative shift
    R = np.zeros((5, 5))
    for i, j in combinations(range(5), 2):
        _, r = _register(smoothed[i], smoothed[j], var[i], shifts[j] - shifts[i], 0.5)
        R[i, j] = R[j, i] = r

    adjacent = np.array([R[i, i + 1] for i in range(4)])
    adj_pos = np.maximum(adjacent, 0.0)
    k_max = int(np.argmax(adj_pos))
    others = np.delete(adj_pos, k_max)
    step_gain, prog_gain, onset = _model_gains(R)

    # 3) unlogged drift: residual image shift vs. stage, linear in time through frame 0
    resid = shifts - stage_px
    t = np.arange(5, dtype=float)
    v = (t[1:, None] * resid[1:]).sum(axis=0) / np.sum(t[1:] ** 2)
    fitted = t[:, None] * v
    ss_tot = float(np.sum(resid[1:] ** 2)) + 1e-12
    ss_res = float(np.sum((resid[1:] - fitted[1:]) ** 2))
    # sigma of v: each residual carries ~sqrt(2) readout sigma (frame 0 and frame k)
    sigma_v = np.sqrt(2.0) * sigma_px / np.sqrt(np.sum(t[1:] ** 2))
    pixel_z, column_z = _detector_fixed(frames, shifts)

    return {
        "pair_floor_log": float(np.log1p(np.median(adj_pos))),
        "adjacent_step_ratio_log": float(np.log((adj_pos[k_max] + 1.0) / (np.median(others) + 1.0))),
        "step_model_gain": step_gain,
        "progressive_model_gain": prog_gain,
        "step_minus_progressive": step_gain - prog_gain,
        "end_to_adjacent_ratio_log": float(np.log((max(R[0, 4], 0) + 1.0) / (np.median(adj_pos) + 1.0))),
        "max_pair_excess_log": float(np.log1p(max(R.max(), 0.0))),
        "drift_velocity_sigma": float(np.hypot(*v) / sigma_v),
        "drift_linearity": float(1 - ss_res / ss_tot),
        "detector_fixed_pixel_z": pixel_z,
        "detector_fixed_column_z": column_z,
        "step_onset_frame": onset + 1 if onset else 0,  # 1-based frame index where the step appears
        "pair_matrix_json": json.dumps(np.round(R, 4).tolist()),
        "shift_residual_px_json": json.dumps(np.round(resid, 4).tolist()),
    }


def _worker(case: dict) -> dict:
    loaded = np.load(DATA / case["file"])
    values = extract_case(loaded["frames"], loaded["stage_nm"], float(case["pixel_A"]))
    return {"case": case["case"], "specimen": case["specimen"], **values}


def extract(split: str, workers: int = 7) -> pd.DataFrame:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cases = [r for r in csv.DictReader(CASES_CSV.open(encoding="utf-8")) if r["split"] == split]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_worker, cases))
    table = pd.DataFrame(rows).sort_values("case").reset_index(drop=True)
    return table[["case", "specimen", *SUPPLEMENTARY_FEATURES, *DIAGNOSTICS]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Phase 3B supplementary diagnostics (label-free)")
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    table = extract(args.split, args.workers)
    out = FEATURES_DIR / f"{args.split}_features_supplementary.csv"
    table.to_csv(out, index=False)
    print(f"Wrote {len(table)} rows to {out}")


if __name__ == "__main__":
    main()
