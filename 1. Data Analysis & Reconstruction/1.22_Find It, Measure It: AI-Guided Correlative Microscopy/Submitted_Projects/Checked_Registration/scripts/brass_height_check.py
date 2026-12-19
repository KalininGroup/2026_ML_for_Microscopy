"""Brass: how well does the saved BSD shape-from-shading height agree with AFM topography?

Uses the package's own AFM map aligned to the SEM grid (similarity transform anchored on the
inclusion). Both maps get a plane removed over the common valid area, then are compared as
they are and after Gaussian high-pass filtering at several widths (shape-from-shading drifts
at long wavelengths, AFM levelling removes them).

Run:  python scripts/brass_height_check.py <.../data/Brass> [--out outputs/brass_height_check.json]

Is the height scale the same everywhere? With
``--blocks 3`` the scale AFM per BSD is also fitted in each of 3 x 3 parts of the field
(needs PYTHONPATH=src):
      PYTHONPATH=src python scripts/brass_height_check.py <.../data/Brass> --shift -28 84 --blocks 3 --out outputs/brass_height_scale_by_block.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage


def remove_plane(z: np.ndarray, valid: np.ndarray) -> np.ndarray:
    yy, xx = np.nonzero(valid)
    design = np.column_stack([xx, yy, np.ones_like(xx)])
    coef, *_ = np.linalg.lstsq(design, z[valid], rcond=None)
    gy, gx = np.indices(z.shape)
    return z - (coef[0] * gx + coef[1] * gy + coef[2])


def highpass(z: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Subtract a masked Gaussian blur, so the invalid border does not leak in."""
    weight = ndimage.gaussian_filter(valid.astype(float), sigma)
    smooth = ndimage.gaussian_filter(np.where(valid, z, 0.0), sigma) / np.maximum(weight, 1e-6)
    return z - smooth


def shift_map(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.full(a.shape, np.nan)
    rows, cols = a.shape
    out[max(0, dy): rows - max(0, -dy), max(0, dx): cols - max(0, -dx)] = a[max(0, -dy): rows - max(0, dy), max(0, -dx): cols - max(0, dx)]
    return out


def compare(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> dict:
    x, y = a[valid], b[valid]
    x, y = x - x.mean(), y - y.mean()
    slope = float(x @ y / (x @ x))  # AFM = slope * BSD, least squares
    return {
        "pearson_r": round(float(x @ y / np.sqrt((x @ x) * (y @ y))), 4),
        "afm_rms_nm": round(1e3 * float(y.std()), 2),
        "bsd_rms_nm": round(1e3 * float(x.std()), 2),
        "rms_difference_nm": round(1e3 * float((x - y).std()), 2),
        "best_scale_afm_per_bsd": round(slope, 4),
        "rms_difference_after_scale_nm": round(1e3 * float((slope * x - y).std()), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("brass", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/brass_height_check.json"))
    parser.add_argument("--shift", type=int, nargs=2, default=(0, 0), help="extra AFM shift dy dx in SEM pixels (from brass_slope_fit.py)")
    parser.add_argument("--blocks", type=int, default=0, help="also fit the height scale in each of N x N parts of the field")
    args = parser.parse_args()
    folder = args.brass / "SEM_BSD_AFM"
    import tifffile

    result: dict = {"shift_dy_dx_px": list(args.shift), "pixels_sem_grid": None, "comparisons": {}}
    for bsd_name in ("height_shape_from_shading_processed",):  # the raw file contains NaNs
        bsd = tifffile.imread(folder / f"{bsd_name}.tif").astype(float)
        for afm_name in ("afm_height_trace_processed", "afm_height_retrace_processed"):
            afm = shift_map(np.load(folder / f"{afm_name}_feature_aligned_to_sem.npy").astype(float), *args.shift)
            valid = np.isfinite(afm) & np.isfinite(bsd)
            valid = ndimage.binary_erosion(valid, iterations=10)  # stay off the interpolated edge
            result["pixels_sem_grid"] = int(valid.sum())
            afm0, bsd0 = remove_plane(np.nan_to_num(afm), valid), remove_plane(bsd, valid)
            rows = {"plane_removed": compare(bsd0, afm0, valid)}
            for sigma in (100, 30, 10):
                rows[f"highpass_sigma_{sigma}px"] = compare(highpass(bsd0, valid, sigma), highpass(afm0, valid, sigma), valid)
            if args.blocks:
                from corrscope import register  # only this option needs the package on the path

                rows[f"blocks_{args.blocks}x{args.blocks}_um"] = register.scale_by_block(bsd0, afm0, valid, args.blocks)
            result["comparisons"][f"{bsd_name} vs {afm_name}"] = rows
    # how repeatable is the AFM itself (trace against retrace)? This is the floor for any comparison.
    trace = np.load(folder / "afm_height_trace_processed_feature_aligned_to_sem.npy").astype(float)
    retrace = np.load(folder / "afm_height_retrace_processed_feature_aligned_to_sem.npy").astype(float)
    valid = ndimage.binary_erosion(np.isfinite(trace) & np.isfinite(retrace), iterations=10)
    result["afm_trace_vs_retrace"] = compare(remove_plane(np.nan_to_num(trace), valid), remove_plane(np.nan_to_num(retrace), valid), valid)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
