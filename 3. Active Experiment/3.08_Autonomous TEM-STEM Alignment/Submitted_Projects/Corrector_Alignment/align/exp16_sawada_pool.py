# Sawada with a new defocus for every pair (70 pairs over 40-130 nm, interleaved) and the offset
# estimate h = c - knob pooled over all pairs after round 1, instead of the last round's median
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M, sawada as S
from concurrent.futures import ProcessPoolExecutor

ap, dx = R.geometry(45)
D, DNM = 60, 5
ALL = np.linspace(40, 130, 70)
ORDER = np.concatenate([ALL[i::7] for i in range(7)])   # each round of 10 spans the whole range

def episode(k):
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = R.film(dx, rng=rng)
    img = lambda kn, dc=0: R.ronch(dict(M.to_ab(hid + kn), C1=M.to_ab(hid + kn)["C1"] + dc), phase=ph)
    knob = np.zeros(10)
    for rnd in range(4):
        t1, t2, w = M.match(img(knob, D), img(knob, D + DNM), half=24, up=50)
        c, u = M.fit_robust(t1, t2, DNM * 10, w); c[0] -= D * 10
        knob = knob - c
    hs = []
    E_last = []
    for r in range(7):
        Ds = ORDER[r * 10:(r + 1) * 10]
        cs = np.array([S.fit_pair(img(knob, d), img(knob, -d), d * 10)[0] for d in Ds])
        hs.append(cs - knob)
        knob = knob - np.median(cs, 0)
        E_last.append(R.phase_error(M.to_ab(hid + knob)))
    pooled = np.median(np.concatenate(hs[1:]), 0)
    E_pool = R.phase_error(M.to_ab(hid - pooled))
    return k, E_last, E_pool

if __name__ == "__main__":
    with ProcessPoolExecutor(10) as ex:
        res = list(ex.map(episode, range(10)))
    for k, El, Ep in res:
        print(f"draw {k}  E by round " + " ".join(f"{e:4.1f}" for e in El) + f"   pooled {Ep:4.1f}")
    a = [R.score(r[1][-1]) for r in res]; b = [R.score(r[2]) for r in res]
    print("last round:", a, f"mean {np.mean(a):.1f} aligned {sum(r[1][-1] <= 2.6 for r in res)}")
    print("pooled:    ", b, f"mean {np.mean(b):.1f} aligned {sum(r[2] <= 2.6 for r in res)}")
