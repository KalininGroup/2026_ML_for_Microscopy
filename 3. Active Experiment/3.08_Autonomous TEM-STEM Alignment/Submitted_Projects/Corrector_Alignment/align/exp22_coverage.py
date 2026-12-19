# exp22 analysis: P(E <= 2.6) from the fit covariance, inflated by k, against the true E. k is chosen on draws
# 0-49 and judged on 50-99. stop rule: first fine round with P >= 0.95; images = 8 coarse + 2 per fine round.
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, measure as M

f = np.load("align/results/exp22.npz")
E, C = f["E"], f["C"]
K, NR = E.shape
z = np.random.default_rng(0).standard_normal((300, 10))


def prob(cov, k):
    # fraction of posterior draws of the residual that would count as aligned
    L = np.linalg.cholesky(cov + 1e-9 * np.eye(10))
    return np.mean([R.phase_error(M.to_ab(k * L @ x)) <= 2.6 for x in z])


def run(k, rows):
    P = np.array([[prob(C[i, r], k) for r in range(NR)] for i in rows])
    hit, imgs, ok = [], [], []
    for j, i in enumerate(rows):
        s = next((r for r in range(NR) if P[j, r] >= 0.95), NR - 1)
        imgs.append(8 + 2 * (s + 1)); ok.append(E[i, s] <= 2.6)
    conf = P >= 0.95
    cov_ = (E[rows] <= 2.6)[conf].mean() if conf.any() else np.nan
    return P, cov_, conf.mean(), np.mean(imgs), np.mean(ok)


train, test = range(50), range(50, 100)
print(f"fixed 6 rounds: 20 images, aligned {np.mean(E[:, -1] <= 2.6):.2f}; any-round aligned rate {np.mean(E <= 2.6):.2f}")
for k in (1, 2, 3, 4, 6, 8):
    _, c, fr, im, ok = run(k, train)
    print(f"train k={k}: confident rounds {fr:.2f}, aligned when confident {c:.3f}, stop at {im:.1f} images, aligned at stop {ok:.2f}")
ks = [k for k in (1, 2, 3, 4, 6, 8) if run(k, train)[1] >= 0.95]
k = ks[0] if ks else 8
P, c, fr, im, ok = run(k, test)
print(f"\ntest k={k}: confident rounds {fr:.2f}, aligned when confident {c:.3f}, stop at {im:.1f} images, aligned at stop {ok:.2f}")
Pa = np.array([[prob(C[i, r], k) for r in range(NR)] for i in range(K)]).ravel(); Ea = E.ravel() <= 2.6
for lo, hi in ((0, .5), (.5, .8), (.8, .95), (.95, 1.01)):
    m = (Pa >= lo) & (Pa < hi)
    print(f"P in [{lo}, {hi}): {m.sum():3d} rounds, observed aligned {Ea[m].mean() if m.any() else float('nan'):.2f}")
