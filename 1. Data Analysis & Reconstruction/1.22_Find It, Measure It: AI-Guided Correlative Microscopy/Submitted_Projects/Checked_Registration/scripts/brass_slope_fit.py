"""Brass: fit the BSD quadrant differences as a linear function of the AFM slopes, for every shift.

Model at one shift (dy, dx) of the AFM map on the SEM grid:
    east_minus_west   = a11 * dz/dx + a12 * dz/dy + c1
    north_minus_south = a21 * dz/dx + a22 * dz/dy + c2
The 2x2 matrix holds the detector's gain and its rotation against the scan axes. The shift with
the highest explained variance (mean R^2 of the two equations) is the alignment the slope physics
prefers; R^2 at zero shift is what the package's own alignment gives.

Run:  python scripts/brass_slope_fit.py <.../data/Brass> [--out outputs/brass_slope_fit.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage


def bin_mean(a: np.ndarray, step: int) -> np.ndarray:
    rows, cols = a.shape[0] // step, a.shape[1] // step
    return a[: rows * step, : cols * step].reshape(rows, step, cols, step).mean(axis=(1, 3))


def fit(gx, gy, ew, ns) -> tuple[float, np.ndarray]:
    design = np.column_stack([gx, gy, np.ones_like(gx)])
    r2, rows = [], []
    for target in (ew, ns):
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
        resid = target - design @ coef
        r2.append(1.0 - resid.var() / target.var())
        rows.append(coef[:2])
    return float(np.mean(r2)), np.array(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("brass", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/brass_slope_fit.json"))
    parser.add_argument("--bin", type=int, default=4)
    parser.add_argument("--max-shift", type=int, default=50, help="in bins")
    parser.add_argument("--smooth", type=float, default=2.0)
    args = parser.parse_args()
    import tifffile

    folder = args.brass / "SEM_BSD_AFM"
    q = {k: tifffile.imread(folder / f"bsd_{k}.tif").astype(float) for k in ("NE", "NW", "SE", "SW")}
    total = sum(q.values())
    ew = bin_mean(((q["NE"] + q["SE"]) - (q["NW"] + q["SW"])) / total, args.bin)
    ns = bin_mean(((q["NE"] + q["NW"]) - (q["SE"] + q["SW"])) / total, args.bin)
    ok_bsd = np.isfinite(ew) & np.isfinite(ns)
    result: dict = {"bin_px": args.bin, "max_shift_bins": args.max_shift, "maps": {}}
    for name in ("afm_height_trace_processed", "afm_height_retrace_processed"):
        afm = np.load(folder / f"{name}_feature_aligned_to_sem.npy").astype(float)
        valid = bin_mean(ndimage.binary_erosion(np.isfinite(afm), iterations=12).astype(float), args.bin) == 1.0
        z = ndimage.gaussian_filter(np.nan_to_num(afm, nan=float(np.nanmean(afm))), args.smooth)
        gy_full, gx_full = np.gradient(z)
        gx, gy = bin_mean(gx_full, args.bin), bin_mean(gy_full, args.bin)
        rows, cols = ew.shape
        m = args.max_shift
        r2 = np.full((2 * m + 1, 2 * m + 1), np.nan)
        mats = {}
        for dy in range(-m, m + 1):
            for dx in range(-m, m + 1):
                src = (slice(max(0, -dy), rows - max(0, dy)), slice(max(0, -dx), cols - max(0, dx)))
                dst = (slice(max(0, dy), rows - max(0, -dy)), slice(max(0, dx), cols - max(0, -dx)))
                both = valid[src] & ok_bsd[dst]
                if both.sum() < 0.6 * valid.sum():  # keep most of the AFM field inside the SEM frame
                    continue
                r2[dy + m, dx + m], mats[(dy, dx)] = fit(gx[src][both], gy[src][both], ew[dst][both], ns[dst][both])
        iy, ix = np.unravel_index(np.nanargmax(r2), r2.shape)
        best = (int(iy - m), int(ix - m))
        a = mats[best]
        ranked = np.sort(r2[np.isfinite(r2)])[::-1]
        far = [r2[j + m, i + m] for (j, i) in mats if max(abs(j - best[0]), abs(i - best[1])) > 5]
        result["maps"][name] = {
            "r2_at_package_alignment": round(float(r2[m, m]), 4),
            "best_shift_dy_dx_sem_px": [best[0] * args.bin, best[1] * args.bin],
            "r2_at_best_shift": round(float(ranked[0]), 4),
            "highest_r2_more_than_5_bins_away": round(float(max(far)), 4),
            "median_r2_over_shifts": round(float(np.nanmedian(r2)), 4),
            "matrix_at_best_shift": np.round(a, 4).tolist(),
            "angle_of_east_west_response_deg": round(float(np.degrees(np.arctan2(a[0, 1], a[0, 0]))), 1),
            "angle_of_north_south_response_deg": round(float(np.degrees(np.arctan2(a[1, 1], a[1, 0]))), 1),
            "shifts_tried": int(np.isfinite(r2).sum()),
        }
        np.save(args.out.with_name(f"brass_slope_fit_r2_{name}.npy"), r2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
