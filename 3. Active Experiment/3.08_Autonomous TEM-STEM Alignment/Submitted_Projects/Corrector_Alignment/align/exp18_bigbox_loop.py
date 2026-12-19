# closed loop in ronchsim on a 2048 grid (no probe wrap up to ~440 nm): 4 rounds of the two-image fit, then
# either Lupini rounds (one +-D pair each, D cycling 300/350/400 nm, 6 rounds = 12 images)
# or Sawada rounds (10 pairs over 40-130 nm, 7 rounds = 140 images, like the submission). E after each round
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M, lupini as L, sawada as S
from concurrent.futures import ProcessPoolExecutor

R.N = 2048
ap, dx = R.geometry(45)
D, DNM = 60, 5

def episode(args):
    k, how = args
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = R.film(dx, rng=rng)
    img = lambda kn, dc=0: R.ronch(dict(M.to_ab(hid + kn), C1=M.to_ab(hid + kn)["C1"] + dc), phase=ph)
    knob = np.zeros(10)
    for rnd in range(4):
        t1, t2, w = M.match(img(knob, D), img(knob, D + DNM), half=24, up=50)
        c, u = M.fit_robust(t1, t2, DNM * 10, w); c[0] -= D * 10
        knob = knob - c
    Es = [R.phase_error(M.to_ab(hid + knob))]
    if how == "lupini":
        for r in range(6):
            d = (300, 350, 400)[r % 3]
            c, q = L.fit_global({d * 10: img(knob, d), -d * 10: img(knob, -d)}, half=48, step=16)
            knob = knob - c
            Es.append(R.phase_error(M.to_ab(hid + knob)))
    else:
        for r in range(7):
            cs = [S.fit_pair(img(knob, d), img(knob, -d), d * 10)[0] for d in range(40, 131, 10)]
            knob = knob - np.median(cs, 0)
            Es.append(R.phase_error(M.to_ab(hid + knob)))
    return k, how, Es, R.by_term(M.to_ab(hid + knob))

if __name__ == "__main__":
    jobs = [(k, h) for h in ("lupini", "sawada") for k in range(10)]
    res = {}
    with ProcessPoolExecutor(10) as ex:
        for k, how, Es, bt in ex.map(episode, jobs):
            res.setdefault(how, []).append(Es[-1])
            print(f"{how:6s} draw {k}  E: " + " ".join(f"{e:5.1f}" for e in Es) + f"  {bt}", flush=True)
    for how, e in res.items():
        sc = [R.score(x) for x in e]
        print(f"{how:6s} scores {sc}  mean {np.mean(sc):.1f}  aligned {sum(x <= 2.6 for x in e)}")
