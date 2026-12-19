# guarded loop through SafeScope on the exp26 grid. same draws, films and noise seeds as exp26, which is the
# unguarded arm (SimScope consumes the rng in the same order as exp26's img()).
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R
from concurrent.futures import ProcessPoolExecutor

CELLS = [(s, 0) for s in (0, 0.5, 1, 2, 5)] + [(s, 25) for s in (0, 0.5, 1)]


def episode(args):
    from scope import SimScope, SafeScope
    from align_loop import align
    k, src, dC1 = args
    sim = SimScope(k, src, dC1)
    E_start = sim.truth_E()
    out = align(SafeScope(sim))
    return k, src, dC1, E_start, sim.truth_E(), out["stop"], sim.images


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(episode((0, float(sys.argv[1]), 0)))
        sys.exit()
    jobs = [(k, s, e) for (s, e) in CELLS for k in range(12)]
    ref = np.load("align/results/exp26.npy", allow_pickle=True).item()
    res = {}
    with ProcessPoolExecutor(6) as ex:
        for k, s, e, E0, E, why, n in ex.map(episode, jobs):
            res.setdefault((s, e), []).append((E0, E, n))
            print(f"src {s:3} dC1 {e:2} draw {k:2}: start {E0:5.1f} -> {E:6.1f} in {n:2d} images  {why}", flush=True)
    print()
    for (s, e), v in res.items():
        E0 = np.array([x[0] for x in v]); E = np.array([x[1] for x in v])
        Eu = ref[str((s, e, 5))][:, -1]
        print(f"src {s:3} A dC1 {e:2} A | guarded: aligned {sum(E <= 2.6):2d}/12, worse than start {sum(E > E0):2d}, median E {np.median(E):6.1f}, "
              f"images {np.mean([x[2] for x in v]):4.1f} | unguarded (exp26): aligned {sum(Eu <= 2.6):2d}/12, median E {np.median(Eu):6.1f}")
