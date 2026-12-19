"""Probe before building: does a burst in the line-to-line second difference mark the onset line?

Run from the repo root: python results/track_a/a5_step_probe.py [list] [n_scans]
Idea: the scene changes smoothly from line to line, so e_y = z_y - 2 z_(y-1) + z_(y-2) is small on smooth
objects; an abrupt tip change adds its difference image J(x) to e at the onset line and -J(x) one line later.
B_w(y) = mean over x of max(|boxcar_w(e_y - median)| - 4 sigma_e / sqrt(w), 0), sigma_e robust per line.
Score per damaged scan: how the largest B within 3 lines from the onset ranks among all lines before the onset.
Baseline: the present first-difference measurements up + down.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from copilot.official import scoring  # noqa: F401  first: sets the DLL folder

import numpy as np

from copilot.features.build import load
from copilot.official import datasets

WIDTHS = (1, 4, 16)
FIRST = 103


def job(arg: tuple[str, int]) -> np.ndarray:
    """(n_lines, 2 * len(WIDTHS)): masked burst per line from the second and from the third difference.

    Mask: pixels that were on an object in all earlier lines of the stencil (above the line's 10th percentile by
    more than 6 sigma and 10 % of the line's relief). Mean over the masked pixels, 0 with fewer than 16.
    """
    lab = datasets.label(*arg)
    scan = datasets.generate(lab)
    t, r = scan["height_trace"].astype(np.float64), scan["height_retrace"].astype(np.float64)
    z = np.minimum(t, r + np.median(t - r, axis=1, keepdims=True))
    noise = 1.4826 * np.median(np.abs(t - r - np.median(t - r, axis=1, keepdims=True)), axis=1, keepdims=True)
    lo, hi = np.quantile(z, 0.1, axis=1, keepdims=True), np.quantile(z, 0.99, axis=1, keepdims=True)
    on = z > lo + np.maximum(6 * noise, 0.1 * (hi - lo))
    out = np.zeros((z.shape[0], 2 * len(WIDTHS)))
    for j, (e, m, first) in enumerate((
            (z[2:] - 2 * z[1:-1] + z[:-2], on[1:-1] & on[:-2], 2),
            (z[3:] - 3 * z[2:-1] + 3 * z[1:-2] - z[:-3], on[2:-1] & on[1:-2] & on[:-3], 3))):
        e = e - np.median(e, axis=1, keepdims=True)
        sigma = 1.4826 * np.median(np.abs(e), axis=1, keepdims=True)
        for k, w in enumerate(WIDTHS):
            c = np.cumsum(np.pad(e, ((0, 0), (1, 0))), axis=1)
            box = np.maximum(np.abs((c[:, w:] - c[:, :-w]) / w) - 4 * sigma / np.sqrt(w), 0)
            mk = m[:, w // 2:w // 2 + box.shape[1]]
            count = mk.sum(axis=1)
            out[first:, j * len(WIDTHS) + k] = np.where(count >= 16, (box * mk).sum(axis=1) / np.maximum(count, 1), 0)
    return out


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "tune_sparse"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 240
    F, vis, labels = load(name)
    with ProcessPoolExecutor(10) as pool:
        B = np.stack(list(pool.map(job, [(name, i) for i in range(n)])))
    stats = {**{f"{d} masked, w {w}": B[..., j * len(WIDTHS) + k] for j, d in enumerate(("2nd", "3rd"))
                for k, w in enumerate(WIDTHS)}, "up + down (present)": F[:n, :, 3] + F[:n, :, 4]}
    print(f"{name}, {n} scans. Per class: share of damaged scans whose onset burst is the largest value so far "
          f"/ in the top 1 % of the lines before the onset; n = scans with visible damage and onset > {FIRST + 50}")
    for title, s in stats.items():
        row = []
        for c in (1, 2, 3, 4):
            top, top1, count = 0, 0, 0
            for i in range(n):
                lab = labels[i]
                y0 = lab["onset_line"]
                if lab["degradation_class"] != c or y0 < FIRST + 50 or vis[i].max() <= 0.3:
                    continue
                before = s[i, FIRST:y0]
                burst = s[i, y0:y0 + 3].max()
                count += 1
                top += burst > before.max()
                top1 += burst > np.quantile(before, 0.99)
            row.append(f"c{c}: {top / count:.2f} / {top1 / count:.2f} (n {count})")
        print(f"  {title:>20}: " + "   ".join(row))
    # honest version: a record happens several times in every scan, so ask by how much. R_y = log of B_y over
    # the largest B before it. Clean scans: largest R anywhere. Damaged: largest R within 3 lines from the onset.
    # Recall = share of damaged scans above the value that 5 % of the clean scans reach.
    print("  recall at 5 % false alarms per scan (ratio to the largest value so far):")
    for title, s in stats.items():
        logs = np.log(s[:, FIRST:] + 1e-4)
        R = np.full(logs.shape, -np.inf)
        R[:, 50:] = (logs - np.maximum.accumulate(np.pad(logs, ((0, 0), (1, 0)), constant_values=-np.inf),
                                                  axis=1)[:, :-1])[:, 50:]
        clean = np.array([R[i].max() for i in range(n) if not labels[i]["degradation_class"]])
        thr = np.quantile(clean, 0.95)
        row = []
        for c in (1, 2, 3, 4):
            hit = [R[i, labels[i]["onset_line"] - FIRST:labels[i]["onset_line"] - FIRST + 3].max() > thr
                   for i in range(n) if labels[i]["degradation_class"] == c
                   and labels[i]["onset_line"] >= FIRST + 50 and vis[i].max() > 0.3]
            row.append(f"c{c}: {np.mean(hit):.2f}")
        print(f"  {title:>20}: threshold {thr:.2f}   " + "   ".join(row))
