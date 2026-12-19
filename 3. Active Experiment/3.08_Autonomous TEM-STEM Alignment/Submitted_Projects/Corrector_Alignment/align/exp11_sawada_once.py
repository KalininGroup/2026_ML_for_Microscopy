# one Sawada measurement after the 4-round loop: how much of the residual does a +-D pair remove?
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M, sawada as S
from concurrent.futures import ProcessPoolExecutor

ap, dx = R.geometry(45)
D, DNM = 60, 5

def episode(k):
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = R.film(dx, rng=rng)
    img = lambda kn, dc=0: R.ronch(dict(M.to_ab(hid + kn), C1=M.to_ab(hid + kn)["C1"] + dc), phase=ph)
    knob = np.zeros(10)
    for rnd in range(4):
        t1, t2, w = M.match(img(knob, D), img(knob, D + DNM), half=24, up=50)
        c, u = M.fit_robust(t1, t2, DNM * 10, w); c[0] -= D * 10
        knob = knob - c
    E0 = R.phase_error(M.to_ab(hid + knob))
    out = [k, E0, R.by_term(M.to_ab(hid + knob))]
    for Dn in (30, 60, 100):
        c, s = S.fit_pair(img(knob, Dn), img(knob, -Dn), Dn * 10)
        ab = M.to_ab(hid + knob - c)
        out.append((Dn, R.phase_error(ab), R.by_term(ab), s))
    return out

if __name__ == "__main__":
    with ProcessPoolExecutor(10) as ex:
        for o in ex.map(episode, range(10)):
            print(f"draw {o[0]}  after loop E {o[1]:5.1f} {o[2]}")
            for Dn, E, bt, s in o[3:]:
                print(f"   D {Dn:3d} nm  E {E:6.1f}  s {s:.3f} A  {bt}")
