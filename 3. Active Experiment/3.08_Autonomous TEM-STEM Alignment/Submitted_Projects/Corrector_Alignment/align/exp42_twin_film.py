# exp42: the parallax fine stage on the twin's own film statistics (R.film: 0.75 A features, random seed per
# draw, not the fixed seed-99 film). exp38 used 3 A features because 0.75 A aliases at a 0.97 A step; here
# the step is 2 grid px = 0.39 A (64x64 scan, 25 A field) and the deliberate defocus 10 nm so the shifts
# (up to ~12 px) stay inside the +-16 px search. Otherwise exp41's setup: a tenth of each draw, 320 counts
# per bin, 3 rounds, defocus-ruler calibration on the last round (-5 nm step).
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M
import exp38_parallax_sim as P
from scipy.ndimage import gaussian_filter

P.ST, P.D = 2, 10
P.STEP = P.ST * P.dx
DC = -5


def episode(k, src, cal, rounds=3):
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = R.film(P.dx, rng=rng)
    nrng = np.random.default_rng(7000 + k)
    knob = -0.9 * hid; Es = [R.phase_error(M.to_ab(hid + knob))]
    def acquire(ab):
        d4 = P.scan4d(ab, ph)
        if src:
            d4 = gaussian_filter(d4, (src / P.STEP, src / P.STEP, 0, 0), mode="nearest")
        return nrng.poisson(d4 / d4.mean() * 320).astype(np.float32)
    for r in range(rounds):
        ab = dict(M.to_ab(hid + knob)); ab["C1"] += P.D
        s, th, q = P.raw(acquire(ab), 1)
        if cal and r == rounds - 1:
            s2, _, q2 = P.raw(acquire(dict(ab, C1=ab["C1"] + DC)), 1)
            T = np.linalg.inv((P.fit_c(s2, th, q2, True) - P.fit_c(s, th, q, True)) / (DC * 10))
            s = s @ T.T
        c = P.fit_c(s, th, q); c[0] -= P.D * 10
        knob = knob - c
        Es.append(R.phase_error(M.to_ab(hid + knob)))
    return Es


if __name__ == "__main__":
    nd = int(sys.argv[2])
    for cal in [c == "cal" for c in (sys.argv[3] if len(sys.argv) > 3 else "nocal").split(",")]:
      for src in [float(s) for s in sys.argv[1].split(",")]:
        E = np.array([episode(k, src, cal) for k in range(nd)])
        print(f"twin film cal {cal} src {src}: median E per round {np.round(np.median(E, 0), 2).tolist()}  final {np.round(E[:, -1], 2).tolist()}  "
              f"aligned {int((E[:, -1] <= 2.6).sum())}/{nd}", flush=True)
