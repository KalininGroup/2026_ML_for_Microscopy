# closed loop on simulated episodes: measure with the robust two-image fit, correct, repeat.
# tracks the scorer's phase error E from the true optics (only possible offline)
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M
from concurrent.futures import ProcessPoolExecutor

ap, dx = R.geometry(45)
D, DNM = 60, 5

def episode(k):
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = R.film(dx, rng=rng)
    knob = np.zeros(10)
    rows = []
    for rnd in range(6):
        ab = M.to_ab(hid + knob)
        E = R.phase_error(ab)
        rows.append(E)
        im1 = R.ronch(dict(ab, C1=ab["C1"] + D), phase=ph)
        im2 = R.ronch(dict(ab, C1=ab["C1"] + D + DNM), phase=ph)
        t1, t2, w = M.match(im1, im2, half=24, up=50)
        c, u = M.fit_robust(t1, t2, DNM * 10, w); c[0] -= D * 10
        knob = knob - c
    return k, rows, R.by_term(M.to_ab(hid + knob))

if __name__ == "__main__":
    with ProcessPoolExecutor(10) as ex:
        for k, rows, bt in ex.map(episode, range(10)):
            print(f"draw {k}  E by round: " + "  ".join(f"{e:8.1f}" for e in rows) + f"   best score {R.score(min(rows))}   final by term {bt}")
