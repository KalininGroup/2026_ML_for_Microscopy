# 4 rounds of the two-image fit (8 images), then the staged polish: C1+A1 on 15 mrad, C1+C3 on 30, all four on 30
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M, polish as P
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
    E1 = R.phase_error(M.to_ab(hid + knob))
    knob, used = P.staged(img, knob, 100)
    ab = M.to_ab(hid + knob)
    E2 = R.phase_error(ab)
    return k, E1, E2, used + 8, R.by_term(ab)

if __name__ == "__main__":
    with ProcessPoolExecutor(10) as ex:
        for k, E1, E2, used, bt in ex.map(episode, range(10)):
            print(f"draw {k}  after loop E {E1:5.1f} score {R.score(E1):3d}  after polish E {E2:5.1f} score {R.score(E2):3d}  images {used}  {bt}")
