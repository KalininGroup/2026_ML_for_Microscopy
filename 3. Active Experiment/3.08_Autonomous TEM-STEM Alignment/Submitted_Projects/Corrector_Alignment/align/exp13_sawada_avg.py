# Sawada rounds where each round averages K pairs at different defoci, so the specimen texture
# under each segment (different region at each D) averages out. 141 images after the loop
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M, sawada as S
from concurrent.futures import ProcessPoolExecutor

ap, dx = R.geometry(45)
D, DNM = 60, 5
CONFIGS = {"K5 D50-90": np.arange(50, 91, 10), "K10 D50-95": np.arange(50, 96, 5),
           "K10 D40-130": np.arange(40, 131, 10), "K23 D50-116": np.arange(50, 117, 3)}

def episode(args):
    k, name = args
    Ds = CONFIGS[name]
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = R.film(dx, rng=rng)
    img = lambda kn, dc=0: R.ronch(dict(M.to_ab(hid + kn), C1=M.to_ab(hid + kn)["C1"] + dc), phase=ph)
    knob = np.zeros(10)
    for rnd in range(4):
        t1, t2, w = M.match(img(knob, D), img(knob, D + DNM), half=24, up=50)
        c, u = M.fit_robust(t1, t2, DNM * 10, w); c[0] -= D * 10
        knob = knob - c
    Es = [R.phase_error(M.to_ab(hid + knob))]
    used = 0
    while used + 2 * len(Ds) <= 141:
        cs = [S.fit_pair(img(knob, Dn), img(knob, -Dn), Dn * 10)[0] for Dn in Ds]
        used += 2 * len(Ds)
        knob = knob - np.median(cs, 0)
        Es.append(R.phase_error(M.to_ab(hid + knob)))
    return k, name, Es, R.by_term(M.to_ab(hid + knob))

if __name__ == "__main__":
    jobs = [(k, n) for n in CONFIGS for k in range(10)]
    res = {}
    with ProcessPoolExecutor(10) as ex:
        for k, name, Es, bt in ex.map(episode, jobs):
            res.setdefault(name, []).append(Es[-1])
            print(f"{name:12s} draw {k}  E: " + " ".join(f"{e:4.1f}" for e in Es) + f"  {bt}", flush=True)
    for name, e in res.items():
        sc = [R.score(x) for x in e]
        print(f"{name:12s} final scores {sc}  mean {np.mean(sc):.1f}  aligned {sum(x <= 2.6 for x in e)}")
