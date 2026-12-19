# Sawada rounds after the 4-round loop, with the rest of the twin budget (141 images). E after each round
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M, sawada as S
from concurrent.futures import ProcessPoolExecutor

ap, dx = R.geometry(45)
D, DNM = 60, 5
CONFIGS = {"D60 gain1": ([60], 1.0), "D100 gain1": ([100], 1.0), "60/100 gain0.6": ([60, 100], 0.6),
           "40/60/80/100 gain0.5": ([40, 60, 80, 100], 0.5)}
ROUNDS = 20

def episode(args):
    k, name = args
    Ds, g = CONFIGS[name]
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = R.film(dx, rng=rng)
    img = lambda kn, dc=0: R.ronch(dict(M.to_ab(hid + kn), C1=M.to_ab(hid + kn)["C1"] + dc), phase=ph)
    knob = np.zeros(10)
    for rnd in range(4):
        t1, t2, w = M.match(img(knob, D), img(knob, D + DNM), half=24, up=50)
        c, u = M.fit_robust(t1, t2, DNM * 10, w); c[0] -= D * 10
        knob = knob - c
    Es = [R.phase_error(M.to_ab(hid + knob))]
    for r in range(ROUNDS):
        Dn = Ds[r % len(Ds)]
        c, s = S.fit_pair(img(knob, Dn), img(knob, -Dn), Dn * 10)
        knob = knob - g * c
        Es.append(R.phase_error(M.to_ab(hid + knob)))
    return k, name, Es

if __name__ == "__main__":
    jobs = [(k, n) for n in CONFIGS for k in range(10)]
    res = {}
    with ProcessPoolExecutor(10) as ex:
        for k, name, Es in ex.map(episode, jobs):
            res.setdefault(name, []).append(Es)
            print(f"{name:22s} draw {k}  E: " + " ".join(f"{e:4.1f}" for e in Es), flush=True)
    for name, rows in res.items():
        a = np.array(rows)
        sc = [R.score(e) for e in a[:, -1]]
        print(f"{name:22s} median E by round: " + " ".join(f"{e:4.1f}" for e in np.median(a, 0)))
        print(f"{name:22s} final scores {sc}  mean {np.mean(sc):.1f}  aligned {sum(e <= 2.6 for e in a[:, -1])}")
