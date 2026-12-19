# exp22 with every fine round at 400 nm instead of the 300/350/400 cycle. same draws, films and noise seeds,
# so draw k pairs with exp22 draw k. 400 nm is the largest clean defocus on the 2048 grid: the probe spans
# 2 D alpha = 360 A of the 395 A box, and 450 nm (405 A) already wraps.
import sys; sys.path.insert(0, "align")
import numpy as np, exp22_stop as X
from concurrent.futures import ProcessPoolExecutor

R, M, L = X.R, X.M, X.L


def episode(k):
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(X.draws.draw(rng)); ph = R.film(X.dx, rng=rng)
    nrng = np.random.default_rng(7000 + k)
    def img(kn, dc=0):
        a = R.ronch(dict(M.to_ab(hid + kn), C1=M.to_ab(hid + kn)["C1"] + dc), phase=ph)
        return (nrng.poisson(X.N * a) / X.N).astype(np.float32)
    knob = np.zeros(10)
    for rnd in range(4):
        t1, t2, w = M.match(img(knob, X.D), img(knob, X.D + X.DNM), half=24, up=50)
        c, u = M.fit_robust(t1, t2, X.DNM * 10, w); c[0] -= X.D * 10
        knob = knob - c
    Es, covs = [], []
    for r in range(6):
        c, cov = X.fit_cov({4000: img(knob, 400), -4000: img(knob, -400)}, half=48, step=16)
        knob = knob - c
        Es.append(R.phase_error(M.to_ab(hid + knob))); covs.append(cov)
    return k, np.array(Es), np.array(covs)


if __name__ == "__main__":
    K = 50
    E, C = np.zeros((K, 6)), np.zeros((K, 6, 10, 10))
    with ProcessPoolExecutor(5) as ex:
        for k, Es, covs in ex.map(episode, range(K)):
            E[k], C[k] = Es, covs
            print(f"draw {k}  E: " + " ".join(f"{e:4.1f}" for e in Es), flush=True)
    np.savez("align/results/exp23.npz", E=E, C=C)
    E0 = np.load("align/results/exp22.npz")["E"][:K]
    for name, e in (("cycle 300/350/400 (exp22)", E0), ("all 400 nm", E)):
        print(f"{name}: aligned by round " + " ".join(f"{x:.2f}" for x in (e <= 2.6).mean(0)) + f"; mean final score {np.mean([R.score(x) for x in e[:, -1]]):.1f}")
