"""Proof of concept: coarse-to-fine model fit of the Ronchigram (aperture radius grows each stage). Dev only (uses reveal for checking)."""
import sys, time
import numpy as np
from scipy.optimize import least_squares
import ronch_model as R

D = np.pi / 180
RAD = np.hypot(*np.meshgrid(*[((np.arange(R.W) + 0.5) / R.W * 2 - 1) * R.AP * 1.08] * 2))


def vec_to_params(v):
    """v: [C1(A), C3(A), A1x, A1y, A2x, A2y, B2x, B2y, A3x, A3y] -> ronchigram kwargs (cartesian per n-fold)."""
    C1, C3, a1x, a1y, a2x, a2y, bx, by, a3x, a3y = v
    f = lambda x, y, n: (np.hypot(x, y), np.degrees(np.arctan2(y, x)) / n)
    A1, A1a = f(a1x, a1y, 2); A2, A2a = f(a2x, a2y, 3); B2, B2a = f(bx, by, 1); A3, A3a = f(a3x, a3y, 4)
    return dict(C1=C1, C3=C3, A1=A1, A1a=A1a, A2=A2, A2a=A2a, B2=B2, B2a=B2a, A3=A3, A3a=A3a)


def truth_vec(h):
    """hidden terms (nm / um, knob convention) -> v in Angstrom with cartesian n-fold components"""
    a = lambda m, ang, n: (m * np.cos(n * ang * D), m * np.sin(n * ang * D))
    a1 = a(h['A1'][0] * 10, h['A1'][1], 2); a2 = a(h['A2'][0] * 10, h['A2'][1], 3)
    b = a(h['B2'][0] * 10, h['B2'][1], 1); a3 = a(h['A3'][0] * 1e4, h['A3'][1], 4)
    return np.array([h['df'] * 10, h['C3'] * 1e4, *a1, *a2, *b, *a3])


SCALE = np.array([10, 1e4, 10, 10, 10, 10, 10, 10, 1e4, 1e4], float)  # natural units: nm, um


def fit(obs, stages=(4, 6, 8, 11, 15, 20, 27, 36, 45), v0=None, verbose=True, truth=None):
    v = np.zeros(10) if v0 is None else np.array(v0, float)
    for th in stages:
        m = (RAD < th * 1e-3) & (RAD > 0)
        o = obs[m]

        def res(x):
            return (R.ronchigram(**vec_to_params(x * SCALE))[m] - o)

        t = time.time()
        sol = least_squares(res, v / SCALE, method="lm", x_scale=1.0, diff_step=1e-3, max_nfev=60 * 11)
        v = sol.x * SCALE
        if verbose:
            e = '' if truth is None else ' |err| nm/um: ' + np.array2string(np.abs(v - truth) / SCALE, precision=2, suppress_small=True)
            print(f"stage {th:3d} mrad cost {sol.cost:10.2f} nfev {sol.nfev} {time.time()-t:5.1f}s{e}", flush=True)
    return v


if __name__ == "__main__":
    import temview_kit as tk
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    m = tk.connect(); m.set(kV=200); m.challenge('corrector-ronch', seed=seed)
    h = m.reveal()['hidden']['terms']; tv = truth_vec(h)
    obs = np.asarray(m.acquire().arrays['pattern'])
    print('truth (nm/um):', np.round(tv / SCALE, 2))
    v = fit(obs, truth=tv)
    print('fit   (nm/um):', np.round(v / SCALE, 2))
