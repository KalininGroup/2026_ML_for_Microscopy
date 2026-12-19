# exp32: is the coarse-stage coherence cliff (exp26, exp30) physics or Monte Carlo noise in ronch_pc?
# ronch_pc averages n random source positions and redraws them for every image. The mean of 8 draws is a
# rigid shift of sd src/sqrt(8), as large as the 5 nm defocus-step signal (d * theta ~ 1.5 A at 30 mrad).
# A real gun blurs every frame the same way. Coarse stage only (4 rounds, as exp26), 8 draws, 5 counts/px.
# Arms: redraw (as exp26), frozen (same 8 samples every image), n64 (64 samples redrawn).
# Decided before running: if frozen or n64 keeps median E after the coarse stage near the point-source value
# (14.5) at 1-2 A, the cliff in exp26 was mostly the simulation; if they track redraw, the cliff is physics.
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M
import ronchsim_torch as RT

R.N = RT.N = 2048
ap, dx = R.geometry(45)
D, DNM = 60, 5


def coarse(k, src, arm, n=5):
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = R.film(dx, rng=rng)
    nrng = np.random.default_rng(7000 + k)
    srng = np.random.default_rng(9000 + k)
    def img(kn, dc):
        ab = dict(M.to_ab(hid + kn)); ab["C1"] += dc
        if arm == "frozen":
            a = RT.ronch_pc(ab, src, 0, n=8, phase=ph, rng=np.random.default_rng(9000 + k))
        elif arm == "frozen64":
            a = RT.ronch_pc(ab, src, 0, n=64, phase=ph, rng=np.random.default_rng(9000 + k))
        elif arm == "n64":
            a = RT.ronch_pc(ab, src, 0, n=64, phase=ph, rng=srng)
        else:
            a = RT.ronch_pc(ab, src, 0, n=8, phase=ph, rng=srng)
        return (nrng.poisson(n * a) / n).astype(np.float32)
    knob = np.zeros(10)
    for _ in range(4):
        t1, t2, w = M.match(img(knob, D), img(knob, D + DNM), half=24, up=50)
        c, u = M.fit_robust(t1, t2, DNM * 10, w); c[0] -= D * 10
        knob = knob - c
    return R.phase_error(M.to_ab(hid + knob))


if __name__ == "__main__":
    srcs = [float(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0, 1, 2, 5]
    for src in srcs:
        for arm in (sys.argv[2].split(",") if len(sys.argv) > 2 else ("redraw", "frozen", "n64", "frozen64")):
            if src == 0 and arm != "redraw":
                continue
            E = [coarse(k, src, arm) for k in range(8)]
            print(f"src {src} {arm:7s} median E after coarse {np.median(E):7.1f}   {np.round(E, 1).tolist()}", flush=True)
