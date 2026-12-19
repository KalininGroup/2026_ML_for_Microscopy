"""Brass: our own height map from the four BSD quadrants, calibrated on half the AFM field, tested on the other half.

Steps:
1. Slope signals from the opposite quadrant pairs found by brass_slope_fit.py: (NE - NW) / total and (SW - SE) / total.
2. Shift the package's AFM-on-SEM map by the correction found by brass_slope_fit.py.
3. On the calibration half of the AFM field, fit the 2x2 matrix that turns the two slope signals
   into dz/dx and dz/dy (least squares, with offsets).
4. Integrate the predicted slope field over the whole frame (Frankot-Chellappa, least squares in
   Fourier space).
5. On the test half, compare with AFM after removing a plane from both, next to the saved
   shape-from-shading map under the same alignment and treatment.

Run:  python scripts/brass_height_reconstruct.py <.../data/Brass> [--shift -28 84]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage


def shift_map(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.full(a.shape, np.nan)
    rows, cols = a.shape
    out[max(0, dy): rows - max(0, -dy), max(0, dx): cols - max(0, -dx)] = a[max(0, -dy): rows - max(0, dy), max(0, -dx): cols - max(0, dx)]
    return out


def integrate(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Frankot-Chellappa: the surface whose gradients are closest to (gx, gy); mirror-padded against wrap-around."""
    gx2 = np.block([[gx, -gx[:, ::-1]], [gx[::-1, :], -gx[::-1, ::-1]]])
    gy2 = np.block([[gy, gy[:, ::-1]], [-gy[::-1, :], -gy[::-1, ::-1]]])
    rows, cols = gx2.shape
    wx = 2 * np.pi * np.fft.fftfreq(cols)[None, :]
    wy = 2 * np.pi * np.fft.fftfreq(rows)[:, None]
    denom = wx**2 + wy**2
    denom[0, 0] = 1.0
    z = np.fft.ifft2((-1j * wx * np.fft.fft2(gx2) - 1j * wy * np.fft.fft2(gy2)) / denom).real
    return z[: gx.shape[0], : gx.shape[1]]


def remove_plane(z: np.ndarray, valid: np.ndarray) -> np.ndarray:
    yy, xx = np.nonzero(valid)
    coef, *_ = np.linalg.lstsq(np.column_stack([xx, yy, np.ones_like(xx)]), z[valid], rcond=None)
    gy, gx = np.indices(z.shape)
    return z - (coef[0] * gx + coef[1] * gy + coef[2])


def agreement(pred: np.ndarray, afm: np.ndarray, valid: np.ndarray) -> dict:
    x, y = remove_plane(pred, valid)[valid], remove_plane(afm, valid)[valid]
    x, y = x - x.mean(), y - y.mean()
    return {"pearson_r": round(float(x @ y / np.sqrt((x @ x) * (y @ y))), 4),
            "rms_difference_nm": round(1e3 * float((x - y).std()), 2),
            "afm_rms_nm": round(1e3 * float(y.std()), 2), "predicted_rms_nm": round(1e3 * float(x.std()), 2)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("brass", type=Path)
    parser.add_argument("--shift", type=int, nargs=2, default=(-28, 84), help="dy dx in SEM pixels (from brass_slope_fit.py)")
    parser.add_argument("--smooth", type=float, default=3.0)
    parser.add_argument("--out", type=Path, default=Path("outputs/brass_height_reconstruct.json"))
    args = parser.parse_args()
    import tifffile

    folder = args.brass / "SEM_BSD_AFM"
    q = {k: np.nan_to_num(tifffile.imread(folder / f"bsd_{k}.tif").astype(float)) for k in ("NE", "NW", "SE", "SW")}
    total = sum(q.values())
    total[total == 0] = np.nan
    s1 = ndimage.gaussian_filter(np.nan_to_num((q["NE"] - q["NW"]) / total), args.smooth)
    s2 = ndimage.gaussian_filter(np.nan_to_num((q["SW"] - q["SE"]) / total), args.smooth)
    saved = tifffile.imread(folder / "height_shape_from_shading_processed.tif").astype(float)
    result: dict = {"shift_dy_dx_px": list(args.shift), "smooth_sigma_px": args.smooth, "maps": {}}
    for name in ("afm_height_trace_processed", "afm_height_retrace_processed"):
        afm = shift_map(np.load(folder / f"{name}_feature_aligned_to_sem.npy").astype(float), *args.shift)
        valid = ndimage.binary_erosion(np.isfinite(afm), iterations=12)
        z = ndimage.gaussian_filter(np.nan_to_num(afm, nan=float(np.nanmean(afm))), args.smooth)
        gy, gx = np.gradient(z)
        cols = np.nonzero(valid.any(axis=0))[0]
        middle = int((cols[0] + cols[-1]) / 2)
        left, right = valid.copy(), valid.copy()
        left[:, middle - 10:] = False  # 20 px gap between the halves
        right[:, : middle + 10] = False
        rows = {}
        for cal_name, cal, test in (("calibrate_left_test_right", left, right), ("calibrate_right_test_left", right, left)):
            design = np.column_stack([s1[cal], s2[cal], np.ones(cal.sum())])
            cx, *_ = np.linalg.lstsq(design, gx[cal], rcond=None)
            cy, *_ = np.linalg.lstsq(design, gy[cal], rcond=None)
            pred = integrate(cx[0] * s1 + cx[1] * s2 + cx[2], cy[0] * s1 + cy[1] * s2 + cy[2])
            rows[cal_name] = {
                "matrix_slope_per_signal": np.round([cx[:2], cy[:2]], 4).tolist(),
                "test_half_ours": agreement(pred, afm, test),
                "test_half_saved_shape_from_shading": agreement(saved, afm, test),
                "test_half_slope_r_dzdx": round(float(np.corrcoef(design_test(s1, s2, test) @ cx, gx[test])[0, 1]), 4),
                "test_half_slope_r_dzdy": round(float(np.corrcoef(design_test(s1, s2, test) @ cy, gy[test])[0, 1]), 4),
                "pixels_calibration": int(cal.sum()), "pixels_test": int(test.sum()),
            }
            np.save(args.out.with_name(f"brass_height_ours_{name}_{cal_name}.npy"), pred.astype(np.float32))
        result["maps"][name] = rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def design_test(s1: np.ndarray, s2: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.column_stack([s1[mask], s2[mask], np.ones(mask.sum())])


if __name__ == "__main__":
    main()
