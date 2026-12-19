"""Test the differential shadow-shift fit against the real simulator with reveal() ground truth."""
import sys
import numpy as np
from skimage.registration import optical_flow_ilk, optical_flow_tvl1
sys.path.insert(0, "../TEM-view-hackathon-2026/kit")
import temview_kit as tk
from ronch_lib import *

W_PX, THD = 256, 0.045 * 1.08
c = ((np.arange(W_PX) + 0.5) / W_PX * 2 - 1) * THD
TX, TY = np.meshgrid(c, c)          # [row=y, col=x]
PIX = 2 * THD / W_PX


def acquire(m, p_knob):
    df, cs, ab = p_to_knobs(p_knob)
    m.set(defocus_nm=df)
    m.aberrations(Cs_um=cs, **ab)
    return np.asarray(m.acquire().image, float)


def flow(a, b, method="ilk", radius=7):
    """displacement (dy, dx) in px such that b(r + d) ~ a(r)."""
    a = a / (a.mean() + 1e-9); b = b / (b.mean() + 1e-9)
    if method == "ilk":
        v, u = optical_flow_ilk(a, b, radius=radius)
    else:
        v, u = optical_flow_tvl1(a, b)
    return v, u


def fit_pair(Ia, Ib, Pa, Pb, step=4, rmax=0.044, rmin=0.0, method="ilk"):
    v, u = flow(Ia, Ib, method)
    sl = (slice(step // 2, None, step), slice(step // 2, None, step))
    tx, ty, dx, dy = TX[sl], TY[sl], u[sl] * PIX, v[sl] * PIX
    r = np.hypot(tx, ty)
    ok = (r < rmax) & (r >= rmin) & (np.hypot(tx + dx, ty + dy) < rmax)
    tx, ty, dx, dy = tx[ok], ty[ok], dx[ok], dy[ok]
    G1 = grad_basis(tx + dx, ty + dy)  # (10, 2, N)
    G0 = grad_basis(tx, ty)
    A = (G1 - G0)  # (10,2,N)
    rhs = -(np.tensordot(Pb, G1, 1) - np.tensordot(Pa, G0, 1))  # (2,N)
    A = A.reshape(10, -1).T
    rhs = rhs.reshape(-1)
    # robust: iterative reweighting
    w = np.ones_like(rhs)
    for _ in range(6):
        sw = np.sqrt(w)
        p, *_ = np.linalg.lstsq(A * sw[:, None], rhs * sw, rcond=None)
        res = A @ p - rhs
        s = 1.4826 * np.median(np.abs(res)) + 1e-12
        w = 1 / np.maximum(1, np.abs(res) / (2 * s))
    return p, len(rhs) // 2


if __name__ == "__main__":
    m = tk.connect()
    for seed in [101, 102, 103]:
        m.set(kV=200)
        m.challenge("corrector-ronch", seed=seed)
        ptrue = mis_to_p(m.reveal()["hidden"]["mis"])
        print("seed", seed, "true", np.round(ptrue / 10, 1), "E0", round(max_phase_error(ptrue), 1))
        for delta in [20, 50, 100]:  # Å of C1
            base = np.zeros(10)
            pb = base.copy(); pb[0] += delta
            Ia, Ib = acquire(m, base), acquire(m, pb)
            for meth in ["ilk", "tvl1"]:
                p, n = fit_pair(Ia, Ib, base, pb, method=meth)
                err = p - ptrue
                print(f"  d={delta:4d} {meth:5s} n={n} err(nm/um):", np.round(err / np.array([10, 10, 10, 10, 10, 10, 10, 1e4, 1e4, 1e4]), 1),
                      "E_after", round(max_phase_error(err), 1))
        m.end_challenge()
    m.close()
