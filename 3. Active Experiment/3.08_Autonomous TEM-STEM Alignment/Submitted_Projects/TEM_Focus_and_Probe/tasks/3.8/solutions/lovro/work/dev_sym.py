import sys, numpy as np
from dev_ronch import *
SC = np.array([10]*7 + [1e4]*3)

def eqs(Ia, Ib, Pa, Pb, step=4, rmax=0.044, radius=7):
    v, u = flow(Ia, Ib, "ilk", radius)
    sl = (slice(step // 2, None, step), slice(step // 2, None, step))
    tx, ty, dx, dy = TX[sl], TY[sl], u[sl] * PIX, v[sl] * PIX
    ok = (np.hypot(tx, ty) < rmax) & (np.hypot(tx + dx, ty + dy) < rmax)
    tx, ty, dx, dy = tx[ok], ty[ok], dx[ok], dy[ok]
    G1, G0 = grad_basis(tx + dx, ty + dy), grad_basis(tx, ty)
    return (G1 - G0).reshape(10, -1).T, (-(np.tensordot(Pb, G1, 1) - np.tensordot(Pa, G0, 1))).reshape(-1)

def solve(As, rs):
    A, rhs = np.vstack(As), np.concatenate(rs)
    w = np.ones_like(rhs)
    for _ in range(8):
        sw = np.sqrt(w)
        p, *_ = np.linalg.lstsq(A * sw[:, None], rhs * sw, rcond=None)
        res = A @ p - rhs
        s = 1.4826 * np.median(np.abs(res)) + 1e-12
        w = 1 / np.maximum(1, np.abs(res) / (2 * s))
    return p

def measure(m, knob, Ds, frac=0.04, mind=20, kinds=(0, 0, 1, 2), cache=None):
    As, rs, n = [], [], 0
    for D in Ds:
        base = np.zeros(10); base[0] = D
        Ia = acquire(m, knob + base); n += 1
        d = max(mind, frac * abs(D))
        for j, k in enumerate(kinds):
            P = base.copy(); P[k] += d * (-1 if (j == 1 and k == 0) else 1)
            Ib = acquire(m, knob + P); n += 1
            A, r = eqs(Ia, Ib, base, P); As.append(A); rs.append(r)
    return solve(As, rs), n

if __name__ == "__main__":
    m = tk.connect()
    for seed in (101,):
        m.set(kV=200); m.challenge("corrector-ronch", seed=seed)
        ptrue = mis_to_p(m.reveal()["hidden"]["mis"]); knob = -ptrue.copy()
        for D in (300, 600, 1200, 2400):
            p, _ = measure(m, knob, (D, -D))
            print(f"aligned, D=±{D}", "err", np.round(p / SC, 2), "E", round(max_phase_error(p), 2))
        m.end_challenge()
