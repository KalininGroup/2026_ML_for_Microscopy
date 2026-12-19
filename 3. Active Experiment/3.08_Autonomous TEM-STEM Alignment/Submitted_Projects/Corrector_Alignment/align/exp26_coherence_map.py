# coherence map: full exp21 loop (coarse stage + 6 per-segment Lupini rounds at 300/350/400 nm, 20 images),
# every image partially coherent (RT.ronch_pc, 8 samples), random films, draws 0-11. one noise realization
# per draw, so treat a single cell's mean as +-4 (exp20 torch rerun) and read the aligned count first.
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M, lupini as L
from concurrent.futures import ProcessPoolExecutor

R.N = 2048
ap, dx = R.geometry(45)
D, DNM = 60, 5
CELLS = [(s, e, 5) for s in (0, 0.5, 1, 2, 5) for e in (0, 25)] + [(s, 0, 100) for s in (1, 2, 5)]
# CELLS="src,dC1,n;..." reruns chosen cells (Dec 17: the ring side at 50 A spread, to pair with exp38); OUT names
# the saved array so the original exp26.npy is kept
import os
if os.environ.get("CELLS"):
    CELLS = [tuple(float(x) if "." in x else int(x) for x in c.split(",")) for c in os.environ["CELLS"].split(";")]
OUT = os.environ.get("OUT", "exp26")


def episode(args):
    import ronchsim_torch as RT
    RT.N = 2048
    k, src, dC1, n = args
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = R.film(dx, rng=rng)
    nrng = np.random.default_rng(7000 + k)
    def img(kn, dc=0):
        a = RT.ronch_pc(dict(M.to_ab(hid + kn), C1=M.to_ab(hid + kn)["C1"] + dc), src, dC1, phase=ph, rng=nrng)
        return (nrng.poisson(n * a) / n).astype(np.float32)
    knob = np.zeros(10)
    for rnd in range(4):
        t1, t2, w = M.match(img(knob, D), img(knob, D + DNM), half=24, up=50)
        c, u = M.fit_robust(t1, t2, DNM * 10, w); c[0] -= D * 10
        knob = knob - c
    Es = [R.phase_error(M.to_ab(hid + knob))]
    for r in range(6):
        d = (300, 350, 400)[r % 3]
        knob = knob - L.fit({d * 10: img(knob, d), -d * 10: img(knob, -d)}, half=48, step=16)
        Es.append(R.phase_error(M.to_ab(hid + knob)))
    return k, src, dC1, n, Es


if __name__ == "__main__":
    jobs = [(k, s, e, n) for (s, e, n) in CELLS for k in range(12)]
    res = {}
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 6))) as ex:
        for k, s, e, n, Es in ex.map(episode, jobs):
            res.setdefault((s, e, n), []).append(Es)
            print(f"src {s:3} A dC1 {e:2} A n={n:3} draw {k:2}  E: " + " ".join(f"{x:5.1f}" for x in Es), flush=True)
    np.save(f"align/results/{OUT}.npy", {str(key): np.array(v) for key, v in res.items()}, allow_pickle=True)
    print()
    for (s, e, n), v in res.items():
        E = np.array(v)[:, -1]
        print(f"src {s:3} A  dC1 {e:2} A  n={n:3}: mean score {np.mean([R.score(x) for x in E]):5.1f}  aligned {sum(E <= 2.6):2d} of {len(E)}  median final E {np.median(E):4.1f}")

