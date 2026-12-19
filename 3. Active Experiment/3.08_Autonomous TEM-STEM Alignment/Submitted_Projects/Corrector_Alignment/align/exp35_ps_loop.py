# exp35: probe-shift-only alignment loop under a smooth finite source (frozen 64 samples, exp32).
# Rounds of one probe-shift measurement (shift along x and y, exp33 fit). Nearer focus the residual
# aberrations are a bigger share of the local magnification, so the same shift reads them more sharply;
# the defocus schedule walks in once the coarse rounds have converged.
# Arms: d60 (8 rounds at 60 nm), walk (60, 60, 40, 40, 25, 25, 15, 15 nm), walk4 (walk, shifts in 4 directions).
# Aligned means E <= 2.6 (score threshold used throughout). usage: python align/exp35_ps_loop.py SRCS ARMS N
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M
import ronchsim_torch as RT
from exp33_probe_shift import fit_shift

R.N = RT.N = 2048
ap, dx = R.geometry(45)
SCHED = {"d60": [60] * 8, "out": [60, 60, 60, 150, 150, 250, 250, 250], "multi": [60, 60, 60, 150, 150, 250, 250, 250], "walk": [60, 60, 40, 40, 25, 25, 15, 15], "walk4": [60, 60, 40, 40, 25, 25, 15, 15],
         "walk12": [60, 60, 40, 40, 25, 25, 15, 15, 15, 15, 15, 15]}


def episode(k, src, arm, n=5, s_A=1.5):
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = R.film(dx, rng=rng)
    nrng = np.random.default_rng(7000 + k)
    def img(kn, dc, roll=(0, 0)):
        ab = dict(M.to_ab(hid + kn)); ab["C1"] += dc
        f = np.roll(ph, roll, axis=(0, 1)) if tuple(roll) != (0, 0) else ph
        a = RT.ronch_pc(ab, src, 0, n=64, phase=f, rng=np.random.default_rng(9000 + k))
        return (nrng.poisson(n * a) / n).astype(np.float32)
    knob = np.zeros(10); Es = []; used = 0
    for D in SCHED[arm]:
        # keep the shadow shift near 7 px: it scales as 1/D
        m = max(2, int(round(s_A * D / 60 / dx)))
        rolls = [((0, m), (-m * dx, 0.0)), ((m, 0), (0.0, -m * dx))]
        if arm == "walk4":
            rolls += [((0, -m), (m * dx, 0.0)), ((-m, 0), (0.0, m * dx))]
        pairs = []
        # multi: four specimen areas 100 A apart, each its own speckle; same shifts on each
        bases = [(0, 0), (520, 0), (0, 520), (520, 520)] if arm == "multi" else [(0, 0)]
        for b0 in bases:
            a0 = img(knob, D, b0); used += 1
            for roll, s in rolls:
                t1, t2, w = M.match(a0, img(knob, D, (b0[0] + roll[0], b0[1] + roll[1])), half=24, up=50); used += 1
                pairs.append((t1, t2, w, s))
        c = fit_shift(pairs); c[0] -= D * 10
        knob = knob - c
        Es.append(R.phase_error(M.to_ab(hid + knob)))
    res = hid + knob; noc1 = res.copy(); noc1[0] = 0
    return Es, used, R.phase_error(M.to_ab(noc1)), res[0]


if __name__ == "__main__":
    srcs = [float(s) for s in sys.argv[1].split(",")]
    arms = sys.argv[2].split(",")
    nd = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    for src in srcs:
        for arm in arms:
            out = [episode(k, src, arm) for k in range(nd)]
            fin = np.array([o[0][-1] for o in out]); nc = np.array([o[2] for o in out]); c1 = np.array([o[3] for o in out])
            print(f"src {src} {arm:6s} aligned {int((fin <= 2.6).sum())} of {nd}  median final E {np.median(fin):5.1f}  "
                  f"images {out[0][1]}  E without C1: aligned {int((nc <= 2.6).sum())}, median {np.median(nc):4.1f}  C1 left (A) {np.round(c1, 0).tolist()}  E {np.round(fin, 1).tolist()}", flush=True)
