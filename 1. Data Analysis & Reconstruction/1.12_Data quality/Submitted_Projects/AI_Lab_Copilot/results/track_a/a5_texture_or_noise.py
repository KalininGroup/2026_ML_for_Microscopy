"""Is the pixel-scale structure in the official SimuScan scans surface texture or noise?

Run from the repo root: python results/track_a/a5_texture_or_noise.py
Test: the surface is the same for trace and retrace of a line, the noise is not. h = z[i] - (z[i-1] + z[i+1]) / 2
is the pixel-scale part of a line. Per scan, separately on objects and on the substrate:
  rms of h in the trace; correlation of h between trace and retrace (0 = noise only, towards 1 = surface);
  repeatable part = sqrt(covariance) in nm.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from copilot.official import scoring  # first: sets the DLL folder

import numpy as np

from copilot.official import datasets


def hp(z: np.ndarray) -> np.ndarray:
    return z[:, 1:-1] - 0.5 * (z[:, :-2] + z[:, 2:])


def report(title: str, t: np.ndarray, r: np.ndarray) -> None:
    t, r = t.astype(np.float64), r.astype(np.float64)
    z = np.minimum(t, r)
    lo, hi = np.quantile(z, 0.1, axis=1, keepdims=True), np.quantile(z, 0.99)
    on = (z - lo > 0.3 * (hi - np.median(lo)))[:, 1:-1]
    a, b = hp(t), hp(r)
    parts = []
    for name, m in (("objects", on), ("substrate", ~on)):
        if m.sum() < 1000:
            parts.append(f"{name}: too few pixels")
            continue
        x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
        cov = (x * y).mean()
        parts.append(f"{name}: rms {x.std():.3f} nm, trace/retrace correlation {cov / (x.std() * y.std()):+.2f}, "
                     f"repeatable {np.sqrt(max(cov, 0)):.3f} nm")
    print(f"{title}\n    " + "\n    ".join(parts))


if __name__ == "__main__":
    for split in ("val", "train"):
        for e in scoring.load_entries(split):
            lab = e["labels"]
            if lab["degradation_class"] == 0 and lab["sample_source"] != "analytic":
                t, r, _ = scoring.load_scan(e)
                report(f"official {lab['scan_id']} {lab['sample_source']}/{lab['sample_category']} "
                       f"{lab['pixel_size_nm']:g} nm/px, sensor noise {lab['confounders']['sensor_noise_nm']:.3f} nm", t, r)
    for name, i in (("train", 40), ("train", 45), ("train_sparse", 0), ("train_sparse", 5), ("train_sparse", 30)):
        lab = datasets.label(name, i)
        scan = datasets.generate(lab)
        report(f"ours {lab['scan_id']} {lab['sample_source']}/{lab['sample_category']} {lab['pixel_size_nm']:g} nm/px, "
               f"sensor noise {lab['confounders']['sensor_noise_nm']:.3f} nm (sparse = version 2 with texture)",
               scan["height_trace"], scan["height_retrace"])
        s = scan["true_surface"].astype(np.float64)
        print(f"    true surface, pixel-scale rms: {hp(s).std():.3f} nm")
