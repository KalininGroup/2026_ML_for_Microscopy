"""Reproduces Ronchigram findings 1-5 in audit/REPORT.md through temview_kit (TEM-view-hackathon-2026, 8cc3755).

usage (from the repo root): PYTHONUTF8=1 uv run python audit/repro.py
"""
import sys
sys.path.insert(0, "vendor/TEM-view-hackathon-2026/kit")
import numpy as np, temview_kit as tk


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def ronch(m):
    return np.asarray(m.acquire().image, float)


m = tk.connect()

# 1. Same film everywhere: a fresh specimen area (fresh_specimen) gives the identical speckle.
m.set(mode="ronch", corrector=True, defocus_nm=60)
m.aberrations(A1=(0, 0), B2=(0, 0), A2=(0, 0), A3=(0, 0))
a0 = ronch(m)
m.fresh_specimen()
print(f"1. after fresh_specimen(): correlation with before {corr(a0, ronch(m)):.4f}  (film seed 99, js/techniques.js Ronch.film)")

m.set(mode="ronch", corrector=True, defocus_nm=60)
m.aberrations(A1=(0, 0), B2=(0, 0), A2=(0, 0), A3=(0, 0))
a = ronch(m)
b = ronch(m)
print(f"1b. repeat acquisition, same settings: correlation {corr(a, b):.4f}, max |diff| {np.abs(a - b).max():.2e}  (no shot noise)")

# 2. The stage does not move the film.
m.move(500, 500)
c = ronch(m)
print(f"2. after moving the stage 500 nm x 500 nm: correlation with before {corr(a, c):.4f}  (a new area should give ~0)")
m.move(-500, -500)

# 3. Source size and energy spread are ignored in Ronchigram mode (STEM images blur by profile.sourceSize).
p = m.profile()
out = {}
for src, dE in ((0.05, 0.3), (5.0, 1.2)):
    m.set_profile(dict(p, sourceSize=src, dE=dE))
    m.set(mode="ronch", defocus_nm=60)
    out[src] = ronch(m)
m.set_profile(p)
print(f"3. sourceSize 0.05 A / dE 0.3 eV vs 5 A / 1.2 eV: correlation {corr(out[0.05], out[5.0]):.4f}, "
      f"max |diff| {np.abs(out[0.05] - out[5.0]).max():.2e}  (a 5 A source should wash out the speckle)")

# 4. The probe lives in a 99 A periodic box, so past ~110 nm defocus the Ronchigram repeats.
#    Predicted period in pixels: box / D in angle, over 2 * 1.08 * aperture / 256 rad per pixel.
m.set(mode="ronch", defocus_nm=300)
im = ronch(m)
ap = 45  # ronch aperture, mrad (default)
box_A = 512 * 0.02508 / (2 * max(0.065, 1.25 * ap * 1e-3))
pix = 2 * 1.08 * ap * 1e-3 / 256
pred = box_A / 3000 / pix
blk = im[96:160, 30:94]
best = max(((s, corr(blk, im[96:160, 30 + s:94 + s])) for s in range(20, 133)), key=lambda t: t[1])
print(f"4. defocus 300 nm: box {box_A:.0f} A, predicted repeat {pred:.1f} px, best shift {best[0]} px, correlation {best[1]:.2f}")
