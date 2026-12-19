"""Brass: is the package's AFM-to-SEM alignment right, and do the BSD quadrants see the AFM slopes?

Physics used: for a four-quadrant backscatter detector the normalised difference of opposite
sides follows the surface slope along that direction. So the AFM height gradient along x should
match (E - W) / sum and the gradient along y should match (N - S) / sum, up to sign and gain.
The script shifts the AFM gradient maps over the BSD difference maps (and the AFM height over
the SE image) and reports where the normalised cross-correlation peaks. A peak at zero shift
confirms the alignment; a peak elsewhere gives the correction.

Run:  python scripts/brass_registration_check.py <.../data/Brass> [--out outputs/brass_registration.json]
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path

import numpy as np
from scipy import ndimage


def ncc_map(moving: np.ndarray, fixed: np.ndarray, valid: np.ndarray, max_shift: int, min_pixels: int = 2000) -> np.ndarray:
    """Pearson correlation of ``moving`` against ``fixed`` for every integer shift, computed directly.

    Entry [dy + max_shift, dx + max_shift] is the correlation when moving is displaced by (dy, dx);
    only pixels valid in both maps count, and shifts with fewer than ``min_pixels`` give 0.
    """
    ok_fixed = np.isfinite(fixed)
    rows, cols = fixed.shape
    out = np.zeros((2 * max_shift + 1, 2 * max_shift + 1))
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            src = (slice(max(0, -dy), rows - max(0, dy)), slice(max(0, -dx), cols - max(0, dx)))
            dst = (slice(max(0, dy), rows - max(0, -dy)), slice(max(0, dx), cols - max(0, -dx)))
            both = valid[src] & ok_fixed[dst]
            if both.sum() < min_pixels:
                continue
            a, b = moving[src][both], fixed[dst][both]
            a, b = a - a.mean(), b - b.mean()
            out[dy + max_shift, dx + max_shift] = a @ b / np.sqrt((a @ a) * (b @ b) + 1e-30)
    return out


def bin_mean(a: np.ndarray, step: int) -> np.ndarray:
    rows, cols = a.shape[0] // step, a.shape[1] // step
    return a[: rows * step, : cols * step].reshape(rows, step, cols, step).mean(axis=(1, 3))


def peak(c: np.ndarray, max_shift: int) -> dict:
    """Strongest correlation of either sign, the value at zero shift, and how far the peak stands out."""
    iy, ix = np.unravel_index(np.argmax(np.abs(c)), c.shape)
    return {
        "shift_dy_dx_bins": [int(iy - max_shift), int(ix - max_shift)],
        "r_at_peak": round(float(c[iy, ix]), 4),
        "r_at_zero_shift": round(float(c[max_shift, max_shift]), 4),
        "peak_over_std": round(float(np.abs(c[iy, ix]) / c.std()), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("brass", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/brass_registration.json"))
    parser.add_argument("--max-shift", type=int, default=50, help="in bins")
    parser.add_argument("--bin", type=int, default=4, help="SEM pixels per bin")
    parser.add_argument("--smooth", type=float, default=2.0, help="Gaussian sigma (SEM px) before gradients")
    args = parser.parse_args()
    import tifffile

    folder = args.brass / "SEM_BSD_AFM"
    q = {k: tifffile.imread(folder / f"bsd_{k}.tif").astype(float) for k in ("NE", "NW", "SE", "SW")}
    total = sum(q.values())
    east_west = ((q["NE"] + q["SE"]) - (q["NW"] + q["SW"])) / total
    north_south = ((q["NE"] + q["NW"]) - (q["SE"] + q["SW"])) / total
    se = tifffile.imread(folder / "sem_secondary_electron.tif").astype(float)
    result: dict = {"nan_fraction_bsd": {k: round(float(np.isnan(v).mean()), 4) for k, v in q.items()},
                    "bin_px": args.bin, "max_shift_bins": args.max_shift, "smooth_sigma_px": args.smooth, "pairs": {}}
    for name in ("afm_height_trace_processed", "afm_height_retrace_processed"):
        afm = np.load(folder / f"{name}_feature_aligned_to_sem.npy").astype(float)
        valid = ndimage.binary_erosion(np.isfinite(afm), iterations=12)
        z = ndimage.gaussian_filter(np.nan_to_num(afm, nan=float(np.nanmean(afm))), args.smooth)
        gy, gx = np.gradient(z)
        small = functools.partial(bin_mean, step=args.bin)
        valid_small = small(valid.astype(float)) == 1.0
        fixed = {k: small(v) for k, v in
                 {"bsd_east_minus_west": east_west, "bsd_north_minus_south": north_south, "se": se, "bsd_sum": total}.items()}
        pairs = {
            "afm_dz_dx vs bsd_east_minus_west": (gx, fixed["bsd_east_minus_west"]),
            "afm_dz_dy vs bsd_north_minus_south": (gy, fixed["bsd_north_minus_south"]),
            "afm_dz_dx vs bsd_north_minus_south": (gx, fixed["bsd_north_minus_south"]),
            "afm_dz_dy vs bsd_east_minus_west": (gy, fixed["bsd_east_minus_west"]),
            "afm_height vs se": (z, fixed["se"]),
            "afm_height vs bsd_sum": (z, fixed["bsd_sum"]),
            "afm_slope_magnitude vs se": (np.hypot(gx, gy), fixed["se"]),
        }
        result["pairs"][name] = {k: peak(ncc_map(small(a), b, valid_small, args.max_shift), args.max_shift) for k, (a, b) in pairs.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
