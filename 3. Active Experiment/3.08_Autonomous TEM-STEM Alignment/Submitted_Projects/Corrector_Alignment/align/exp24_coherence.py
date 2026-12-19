# does partial coherence wash out the Thon rings Lupini needs? one +-400 nm pair at 5 counts/px, per-segment
# fit, on 4 random-film draws scaled to a post-coarse-stage residual (E about 8). source sd 0-10 A and
# defocus-spread sd 0-50 A bracket a Themis X-FEG: 0.8 eV FWHM with Cc 1.4 mm gives about 24 A.
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M, lupini as L
from concurrent.futures import ProcessPoolExecutor

R.N = 2048
ap, dx = R.geometry(45)
N = 5


def one(args):
    k, src, dC1 = args
    rng = np.random.default_rng(3000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = R.film(dx, rng=rng)
    hid = hid * 8 / R.phase_error(M.to_ab(hid))
    nrng = np.random.default_rng(8000 + k)
    ims = {}
    for d in (4000, -4000):
        a = R.ronch_pc(dict(M.to_ab(hid), C1=M.to_ab(hid)["C1"] + d / 10), src, dC1, phase=ph, rng=nrng)
        ims[d] = (nrng.poisson(N * a) / N).astype(np.float32)
    q = np.mean([L.local_H(im, d, half=48, step=16)[2].mean() for d, im in ims.items()])
    c = L.fit(ims, half=48, step=16)
    return k, src, dC1, R.phase_error(M.to_ab(hid - c)), q


if __name__ == "__main__":
    jobs = [(k, s, e) for s in (0, 2, 5, 10) for e in (0, 25, 50) for k in range(4)]
    res = {}
    with ProcessPoolExecutor(5) as ex:
        for k, s, e, E, q in ex.map(one, jobs):
            res.setdefault((s, e), []).append((E, q))
            print(f"src {s:2d} A  dC1 {e:2d} A  draw {k}: E 8.0 -> {E:4.1f}, ring match {q:.3f}", flush=True)
    print()
    for (s, e), v in res.items():
        E = [x[0] for x in v]
        print(f"src {s:2d} A  dC1 {e:2d} A: E after one pair {np.mean(E):4.1f} (max {max(E):4.1f}), aligned {sum(x <= 2.6 for x in E)} of 4, ring match {np.mean([x[1] for x in v]):.3f}")
