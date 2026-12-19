# exp20 Lupini loop with the fine stage swapped between per-segment ring fits + robust least squares (L.fit,
# Lupini 2010 as published) and our joint fit of all segments (L.fit_global). same draws, films, noise seeds,
# coarse stage and image budget as exp20, so the only difference is how the Thon rings become coefficients.
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M, lupini as L
from concurrent.futures import ProcessPoolExecutor

R.N = 2048
ap, dx = R.geometry(45)
D, DNM = 60, 5
NPIX = 44136

def episode(args):
    k, how, n = args
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = R.film(dx, rng=rng)
    nrng = np.random.default_rng(7000 + k)
    count = [0]
    def img(kn, dc=0):
        count[0] += 1
        a = R.ronch(dict(M.to_ab(hid + kn), C1=M.to_ab(hid + kn)["C1"] + dc), phase=ph)
        return (nrng.poisson(n * a) / n).astype(np.float32)
    knob = np.zeros(10)
    for rnd in range(4):
        t1, t2, w = M.match(img(knob, D), img(knob, D + DNM), half=24, up=50)
        c, u = M.fit_robust(t1, t2, DNM * 10, w); c[0] -= D * 10
        knob = knob - c
    Es = [R.phase_error(M.to_ab(hid + knob))]
    for r in range(6):
        d = (300, 350, 400)[r % 3]
        ims = {d * 10: img(knob, d), -d * 10: img(knob, -d)}
        c = L.fit_global(ims, half=48, step=16)[0] if how == "global" else L.fit(ims, half=48, step=16)
        knob = knob - c
        Es.append(R.phase_error(M.to_ab(hid + knob)))
    return k, how, n, Es, R.by_term(M.to_ab(hid + knob)), count[0]

if __name__ == "__main__":
    jobs = [(k, h, n) for n in (100, 20, 5) for h in ("segment", "global") for k in range(10)]
    res = {}
    with ProcessPoolExecutor(11) as ex:
        for k, how, n, Es, bt, ni in ex.map(episode, jobs):
            res.setdefault((how, n), []).append((Es[-1], ni))
            print(f"{how:7s} n={n} draw {k}  E: " + " ".join(f"{e:5.1f}" for e in Es) + f"  {bt}", flush=True)
    print()
    for (how, n), v in res.items():
        e = [x[0] for x in v]; ni = v[0][1]
        sc = [R.score(x) for x in e]
        print(f"{how:7s} n={n}  images {ni}  total {ni * n * NPIX:.1e} e  scores {sc}  mean {np.mean(sc):.1f}  aligned {sum(x <= 2.6 for x in e)}")
