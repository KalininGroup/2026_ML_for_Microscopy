# calibrated stopping, step one: is the per-segment Lupini fit's own error bar honest?
# exp21 loop (per-segment fit, 5 counts/px, 2048 grid, random films) on 100 draws. after each fine round the
# residual left in the column is the fit's estimation error, so its posterior is N(0, cov) with cov from the
# robust least squares. we save cov and the true E per round; exp22_coverage.py turns cov into P(E <= 2.6)
# and checks it against the truth. overlapping segments (96 px windows on a 16 px step) are not independent,
# so the raw cov is expected to be too small; the analysis fits one inflation factor on half the draws.
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M, lupini as L
from sawada import hess
from concurrent.futures import ProcessPoolExecutor

R.N = 2048
ap, dx = R.geometry(45)
D, DNM, N = 60, 5, 5


def fit_cov(images, **kw):
    # L.fit, plus the covariance of the coefficients from the final reweighted least squares
    A, b = [], []
    for d, im in images.items():
        th, H, q = L.local_H(im, d, **kw)
        Hk = hess(th[:, 0], th[:, 1])
        A.append(np.concatenate([Hk[0], Hk[1], Hk[2]]))
        b.append(np.concatenate([H[:, 0] - d, H[:, 1], H[:, 2] - d]))
    A, b = np.concatenate(A), np.concatenate(b)
    u = np.ones(len(b))
    for _ in range(6):
        p, *_ = np.linalg.lstsq(A * u[:, None], b * u, rcond=None)
        r = np.abs(A @ p - b)
        sc = 1.4826 * np.median(r) + 1e-12
        u = np.sqrt(np.minimum(1, 2 * sc / (r + 1e-12)))
    Aw, rw = A * u[:, None], (b - A @ p) * u
    s2 = rw @ rw / (len(b) - A.shape[1])
    return p, s2 * np.linalg.pinv(Aw.T @ Aw)


def episode(k):
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = R.film(dx, rng=rng)
    nrng = np.random.default_rng(7000 + k)
    def img(kn, dc=0):
        a = R.ronch(dict(M.to_ab(hid + kn), C1=M.to_ab(hid + kn)["C1"] + dc), phase=ph)
        return (nrng.poisson(N * a) / N).astype(np.float32)
    knob = np.zeros(10)
    for rnd in range(4):
        t1, t2, w = M.match(img(knob, D), img(knob, D + DNM), half=24, up=50)
        c, u = M.fit_robust(t1, t2, DNM * 10, w); c[0] -= D * 10
        knob = knob - c
    Es, covs = [], []
    for r in range(6):
        d = (300, 350, 400)[r % 3]
        c, cov = fit_cov({d * 10: img(knob, d), -d * 10: img(knob, -d)}, half=48, step=16)
        knob = knob - c
        Es.append(R.phase_error(M.to_ab(hid + knob))); covs.append(cov)
    return k, np.array(Es), np.array(covs)


if __name__ == "__main__":
    K = 100
    E, C = np.zeros((K, 6)), np.zeros((K, 6, 10, 10))
    with ProcessPoolExecutor(5) as ex:
        for k, Es, covs in ex.map(episode, range(K)):
            E[k], C[k] = Es, covs
            print(f"draw {k}  E: " + " ".join(f"{e:4.1f}" for e in Es), flush=True)
    np.savez("align/results/exp22.npz", E=E, C=C)
