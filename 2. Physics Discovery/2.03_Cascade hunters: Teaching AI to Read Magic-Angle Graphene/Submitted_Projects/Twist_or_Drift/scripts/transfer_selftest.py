"""Self-test of the transfer code (no CT-QMC table at 46.4 K needed; a few seconds on one core).

    python scripts/transfer_selftest.py

Checks: the push-forward conserves spectral weight and moves a peak where the map says; the reset-timing warp and its
inverse are inverses and fix the integers; the missing-state rule falls back instead of dropping a row; a known
correction is recovered from synthetic targets; an untouched library is byte-identical and a corrected member keeps
its weight and its filling order.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "src"))
import transfer_common as tc

w = np.arange(-250.0, 250.0 + 1e-9, 0.25)
gauss = lambda c, s: np.exp(-0.5 * ((w - c) / s) ** 2) / (s * np.sqrt(2 * np.pi))

# 1. push-forward: weight conserved, peaks land at s * position, identity map leaves a smooth spectrum unchanged
A = (gauss(-30.0, 3.0) + 2.0 * gauss(20.0, 2.0))[None]
B = tc.pushforward(A, w, tc.energy_map(w, "two_sided", [0.5, 0.8]))
assert abs(np.trapezoid(B[0], w) - np.trapezoid(A[0], w)) < 1e-6
neg, pos = w < 0, w > 0
assert abs(w[neg][np.argmax(B[0][neg])] + 15.0) <= 0.25 and abs(w[pos][np.argmax(B[0][pos])] - 16.0) <= 0.25
assert np.abs(tc.pushforward(A, w, tc.energy_map(w, "identity", [])) - A).max() < 1e-2 * A.max()   # (1, 2, 1)/4 smoothing of the grid

# 2. warp and inverse
q = [0.42, 0.77]
nu = np.linspace(0.0, 3.99, 400)
assert np.allclose(tc.unwarp(tc.warp(nu, q), q), nu, atol=1e-9) and np.allclose(tc.warp(np.arange(4.0), q), np.arange(4.0))
assert np.all(np.diff(tc.warp(nu, q)) > 0) and np.allclose(tc.warp(nu, None), nu)

# 3. missing-state rule: a warped source inside a gap > 0.2 falls back to the unwarped row and is flagged; no row is dropped
grid = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0, 1.1])           # 0.8 and 0.9 missing: gap 0.3
src = tc.Source(dict(T=0.0, nu=grid, w=w, Af=np.array([gauss(10.0 * (1 + v), 4.0) for v in grid]), Ac=np.zeros((len(grid), len(w)))))
rows, fb = src.corrected("C3", [1.0, 1.0, 0.25, 0.93], np.array([0.4, 0.6, 0.7]))
assert np.isfinite(rows).all() and fb.tolist() == [False, True, True], fb     # warp(0.6) = 0.726, warp(0.7) = 0.862: both inside the gap
rows0, _ = src.corrected("C0", [], np.array([0.7]))
assert np.allclose(rows[2], rows0[0])                                           # fallback = no warp, energy map kept (identity here)

# 4. recovery of a known correction (real IPT rows, synthetic target), held-out rows included
ipt = tc.Source(tc.load_ipt(11.6))
tg = tc.TARGETS[ipt.has_row(tc.TARGETS)]
iv = tc.interval_of(tg)
x_true = np.array([0.70, 0.90, 0.38, 0.68])
Q, _ = ipt.predict("C3", x_true, tg)
tr, te = np.where(np.isin(iv, (0, 2)))[0], np.where(np.isin(iv, (1, 3)))[0]
x, c, _ = tc.fit(ipt, "C3", Q, tg, tr)
P, _ = ipt.predict("C3", x, tg[te])
assert np.abs(x - x_true).max() < 2e-3 and c < 1e-4 and tc.tv_rows(P, Q[te]).mean() < 1e-4, (x, c)

# 5. libraries
import transfer_library as tl
from chreal.library import Library
L0, La = Library(), tl.corrected_library(None)
assert all(np.array_equal(a["Af"], b["Af"]) and np.array_equal(a["nu"], b["nu"]) for a, b in zip(L0.items, La.items))
big = Library(wcrop=tl.WSRC)
it = big.items[40]
nu2, Af2, Ac2 = tl.correct_item(it, big.w, "C3", [0.55, 0.80, 0.43, 0.76])
assert np.all(np.diff(nu2) > 0) and np.allclose(nu2[np.abs(it["nu"] - np.round(it["nu"])) < 1e-9], np.round(nu2[np.abs(it["nu"] - np.round(it["nu"])) < 1e-9]))
assert np.allclose(np.trapezoid(Af2, big.w, axis=1), np.trapezoid(it["Af"], big.w, axis=1), rtol=2e-3)
i_pos, i_neg = int(np.argmin(np.abs(it["nu"] - 1.5))), int(np.argmin(np.abs(it["nu"] + 1.5)))
assert np.allclose(nu2[i_neg], -nu2[i_pos])                                    # particle-hole image of the relabelling
print("transfer self-test passed")
