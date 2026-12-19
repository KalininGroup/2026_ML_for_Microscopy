# exp36: coherence map with the probe-shift coarse stage. Same loop as exp26 (6 per-segment Lupini rounds at
# 300/350/400 nm after a coarse stage), every image with the smooth source exp32 showed a real gun gives
# (64 source samples, frozen per draw), 5 counts/px, draws 0-11. Arms:
#   step  : exp26 coarse stage (two-image defocus-step fit at 60 nm, 4 rounds, 8 images)
#   shift : probe-shift coarse stage (exp33: 1.5 A shifts in x and y at 60 nm, 3 rounds, then 150 nm, 2
#           rounds; 15 images) - the defocus schedule from exp35, cut to where it had converged
# Decided before running: the result is a win if shift aligns clearly more than step at 1 and 2 A.
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M, lupini as L
from concurrent.futures import ProcessPoolExecutor

R.N = 2048
ap, dx = R.geometry(45)
D, DNM = 60, 5


def episode(args):
    import ronchsim_torch as RT
    from exp33_probe_shift import fit_shift
    RT.N = 2048
    k, src, arm = args
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = R.film(dx, rng=rng)
    nrng = np.random.default_rng(7000 + k)
    def img(kn, dc=0, roll=(0, 0)):
        ab = dict(M.to_ab(hid + kn)); ab["C1"] += dc
        f = np.roll(ph, roll, axis=(0, 1)) if roll != (0, 0) else ph
        a = RT.ronch_pc(ab, src, 0, n=64, phase=f, rng=np.random.default_rng(9000 + k))
        return (nrng.poisson(5 * a) / 5).astype(np.float32)
    knob = np.zeros(10)
    if arm == "step":
        for _ in range(4):
            t1, t2, w = M.match(img(knob, D), img(knob, D + DNM), half=24, up=50)
            c, u = M.fit_robust(t1, t2, DNM * 10, w); c[0] -= D * 10
            knob = knob - c
    else:
        for Dc in (60, 60, 60, 150, 150):
            m = max(2, int(round(1.5 * Dc / 60 / dx)))
            a0 = img(knob, Dc); pairs = []
            for roll, s in (((0, m), (-m * dx, 0.0)), ((m, 0), (0.0, -m * dx))):
                t1, t2, w = M.match(a0, img(knob, Dc, roll), half=24, up=50)
                pairs.append((t1, t2, w, s))
            c = fit_shift(pairs); c[0] -= Dc * 10
            knob = knob - c
    Es = [R.phase_error(M.to_ab(hid + knob))]
    for r in range(6):
        d = (300, 350, 400)[r % 3]
        knob = knob - L.fit({d * 10: img(knob, d), -d * 10: img(knob, -d)}, half=48, step=16)
        Es.append(R.phase_error(M.to_ab(hid + knob)))
    return k, src, arm, Es


if __name__ == "__main__":
    srcs = [float(s) for s in sys.argv[1].split(",")]
    arms = sys.argv[2].split(",")
    nd = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    jobs = [(k, s, a) for s in srcs for a in arms for k in range(nd)]
    res = {}
    with ProcessPoolExecutor(6) as ex:
        for k, s, a, Es in ex.map(episode, jobs):
            res.setdefault((s, a), []).append(Es)
            print(f"src {s} {a:5s} draw {k:2d}  E: " + " ".join(f"{x:6.1f}" for x in Es), flush=True)
    np.save("align/results/exp36.npy", {str(key): np.array(v) for key, v in res.items()}, allow_pickle=True)
    print()
    for (s, a), v in sorted(res.items()):
        E = np.array(v)
        print(f"src {s} {a:5s}: aligned {int((E[:, -1] <= 2.6).sum()):2d} of {len(E)}  median E after coarse {np.median(E[:, 0]):6.1f}  "
              f"median final {np.median(E[:, -1]):6.1f}  mean score {np.mean([R.score(x) for x in E[:, -1]]):5.1f}")
