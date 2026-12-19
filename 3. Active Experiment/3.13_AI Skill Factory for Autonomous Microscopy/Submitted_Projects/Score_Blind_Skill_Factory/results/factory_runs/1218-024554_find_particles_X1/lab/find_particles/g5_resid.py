"""g5: rebuild the pair equations of try0 from the g4 logs and look at the LSQ residuals (px)."""
import pickle
import numpy as np

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
grid = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
idx = {g: k for k, g in enumerate(grid)}
pairs = []
for k, (i, j) in enumerate(grid):
    for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
        if nb in idx:
            pairs.append((k, idx[nb]))
print("n pairs", len(pairs))


def solve(eqs, drop=()):
    N = 9
    rows = [e for q, e in enumerate(eqs) if q not in drop]
    A = np.zeros((len(rows) * 2 + 2, N * 2)); b = np.zeros(len(rows) * 2 + 2)
    for e, (k, l, s, wt) in enumerate(rows):
        for c in range(2):
            A[2 * e + c, 2 * l + c] = 1; A[2 * e + c, 2 * k + c] = -1; b[2 * e + c] = s[c]
    A[-2, 0] = 1; A[-1, 1] = 1
    off, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = (A @ off - b)[:-2].reshape(-1, 2)
    return off.reshape(N, 2), res


for seed in (277, 141, 172):
    D = pickle.load(open(LAB + "g4_%d.pkl" % seed, "rb"))
    L = D["log"]
    # the pairs in the log are in call order = pair order only if all pairs were called in this order
    eqs = []
    for (k, l), (s, pk, ncc) in zip(pairs, L):
        eqs.append((k, l, -np.array(s), ncc))
    off, res = solve(eqs)
    print("seed", seed, "check", D["check"]["f1"])
    for q, ((k, l, s, wt), r) in enumerate(zip(eqs, res)):
        print("  pair %2d %s->%s  shift %7.1f %7.1f  ncc %.2f  resid %6.1f %6.1f" % (q, grid[k], grid[l], -s[0], -s[1], wt, r[0], r[1]))
    # iterative outlier removal
    drop = set()
    for it in range(6):
        off, res = solve(eqs, drop)
        keep = [q for q in range(len(eqs)) if q not in drop]
        mags = np.hypot(res[:, 0], res[:, 1])
        w = int(np.argmax(mags))
        print("   iter", it, "max resid px %.1f (pair %d)" % (mags[w], keep[w]), "rms %.1f" % np.sqrt((mags ** 2).mean()))
        if mags[w] < 4:
            break
        drop.add(keep[w])
    print("   dropped", sorted(drop))
    print("   offsets px (row, col):", np.round(off, 1).tolist())
