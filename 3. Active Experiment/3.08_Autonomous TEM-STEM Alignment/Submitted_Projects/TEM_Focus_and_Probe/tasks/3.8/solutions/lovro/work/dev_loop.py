import sys, numpy as np
from dev_ronch import *

def fit_multi(m, knob, perts, D=0.0, radius=7, step=4, rmax=0.044):
    """knob: current knob p (Å). perts: list of perturbation vectors (Å). Returns estimate of true p at knob."""
    base = np.zeros(10); base[0] = D
    Ia = acquire(m, knob + base)
    As, rs = [], []
    for P in perts:
        Ib = acquire(m, knob + base + P)
        v, u = flow(Ia, Ib, "ilk", radius)
        sl = (slice(step // 2, None, step), slice(step // 2, None, step))
        tx, ty, dx, dy = TX[sl], TY[sl], u[sl] * PIX, v[sl] * PIX
        ok = (np.hypot(tx, ty) < rmax) & (np.hypot(tx + dx, ty + dy) < rmax)
        tx, ty, dx, dy = tx[ok], ty[ok], dx[ok], dy[ok]
        G1, G0 = grad_basis(tx + dx, ty + dy), grad_basis(tx, ty)
        As.append((G1 - G0).reshape(10, -1).T)
        rs.append((-(np.tensordot(base + P, G1, 1) - np.tensordot(base, G0, 1))).reshape(-1))
    A, rhs = np.vstack(As), np.concatenate(rs)
    w = np.ones_like(rhs)
    for _ in range(8):
        sw = np.sqrt(w)
        p, *_ = np.linalg.lstsq(A * sw[:, None], rhs * sw, rcond=None)
        res = A @ p - rhs
        s = 1.4826 * np.median(np.abs(res)) + 1e-12
        w = 1 / np.maximum(1, np.abs(res) / (2 * s))
    return p, 1 + len(perts)

SC = np.array([10]*7 + [1e4]*3)
if __name__ == "__main__":
    cfg = dict(D=float(sys.argv[1]) if len(sys.argv) > 1 else 0.0, delta=float(sys.argv[2]) if len(sys.argv) > 2 else 100)
    m = tk.connect()
    res = []
    for seed in range(101, 109):
        m.set(kV=200); m.challenge("corrector-ronch", seed=seed)
        ptrue = mis_to_p(m.reveal()["hidden"]["mis"])
        knob = np.zeros(10); used = 0; line = []
        for it in range(6):
            d = cfg["delta"]
            perts = [np.eye(10)[0] * d, np.eye(10)[0] * -d, np.eye(10)[1] * d, np.eye(10)[2] * d]
            p, n = fit_multi(m, knob, perts, D=cfg["D"])
            used += n
            knob = knob - p
            line.append(round(max_phase_error(knob + ptrue), 2))
        acquire(m, knob)
        sc = m.score()
        res.append(sc["score"])
        print(seed, "E per iter", line, "score", sc["score"], "resid", {k: sc[k] for k in ["C1_nm","A1_nm","B2_nm","A2_nm","C3_um","A3_um"]}, flush=True)
        m.end_challenge()
    print("mean", np.mean(res))
