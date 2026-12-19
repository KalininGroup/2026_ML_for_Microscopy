"""Synthetic case (e): anomalies. False discovery rate (BH) with empirical null vs |z| above 4 robust
deviations with minimum area.

Synthetic residual of 256 x 256: correlated noise (Gaussian filter of 2 px) with scale 10 times the
theoretical null, as when the forward model explains little per pixel; in the signal cases, 3 implanted
disks (radius from 6 to 12 px, shift of 3 to 5 deviations from the real null).
M0: BH with the theoretical null; M1: BH with empirical null (median and robust deviation), connected
regions; M2: empirical |z| above 4 and minimum area of 20 px. A region is false if it does not touch any
implanted disk.

Criterion, written before running (20 seeds, q = 0.05): with noise only, nothing flagged in at least 95%
of the replicates; with signal, average proportion of false regions <= 0.05; the method that passes both
and finds more disks is kept (in case of a tie, M1).

usage: python case_anomalies.py
"""

import io
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import false_discovery_control, norm

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8")

n, Q, SCALE = 256, 0.05, 10.0
Y, X = np.mgrid[0:n, 0:n]


def residual(rng, sign):
    # wrap keeps the noise stationary; the reflect pattern leaves the border with 1.7 times the variance of the core
    r = ndi.gaussian_filter(rng.standard_normal((n, n)), 2.0, mode="wrap")
    r = r / r.std() * SCALE
    disks = []
    if sign:
        while len(disks) < 3:
            c = rng.integers(30, n - 30, 2)
            radius = rng.uniform(6, 12)
            if all(np.hypot(*(c - d[0])) > d[1] + radius + 10 for d in disks):
                disks.append((c, radius))
        for (cy, cx), radius in disks:
            r[np.hypot(Y - cy, X - cx) <= radius] += rng.uniform(3, 5) * SCALE
    return r, disks


def regions(flagged, min_area=1):
    label_map, k = ndi.label(flagged, structure=np.ones((3, 3)))
    areas = ndi.sum(flagged, label_map, range(1, k + 1))
    return [label_map == i + 1 for i in range(k) if areas[i] >= min_area]


def bh(z):
    p = 2 * norm.sf(np.abs(z)).ravel()
    return (false_discovery_control(p, method="bh") <= Q).reshape(n, n)


def methods(r):
    median = np.median(r)
    z_emp = (r - median) / (1.4826 * np.median(np.abs(r - median)))
    return {
        "M0 (BH, theoretical null)": regions(bh(r / 1.0)),
        "M1 (BH, empirical null)": regions(bh(z_emp)),
        "M2 (|z| > 4, area ≥ 20 px)": regions(np.abs(z_emp) > 4, min_area=20),
    }


if __name__ == "__main__":
    null, fdp, findings = {}, {}, {}
    for s in range(20):
        for name, regs in methods(residual(np.random.default_rng(s), False)[0]).items():
            null.setdefault(name, []).append(len(regs) == 0)
        r, disks = residual(np.random.default_rng(1000 + s), True)
        masks = [np.hypot(Y - cy, X - cx) <= radius for (cy, cx), radius in disks]
        for name, regs in methods(r).items():
            unknown_keys = sum(not any((g & m).any() for m in masks) for g in regs)
            fdp.setdefault(name, []).append(unknown_keys / max(len(regs), 1))
            findings.setdefault(name, []).append(np.mean([any((g & m).any() for g in regs) for m in masks]))

    print("20 seeds; q = 0.05")
    passes = {}
    for name in null:
        a, f, d = np.mean(null[name]), np.mean(fdp[name]), np.mean(findings[name])
        passes[name] = a >= 0.95 and f <= Q
        print(
            f"  {name}: nothing flagged with noise alone in {a:.0%} of the replicates; "
            f"average proportion of false regions {f:.3f}; disks found {d:.0%} → "
            f"{'passes' if passes[name] else 'fails'}"
        )
    candidates = [k for k, v in passes.items() if v]
    if candidates:
        best = max(candidates, key=lambda k: (np.mean(findings[k]), k.startswith("M1")))
        print(f"  verdict: {best} is kept")
    else:
        print("  verdict: none passes")
