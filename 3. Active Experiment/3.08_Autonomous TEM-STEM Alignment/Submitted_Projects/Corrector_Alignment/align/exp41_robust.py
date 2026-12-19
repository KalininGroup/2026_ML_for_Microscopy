# exp41: the parallax fine stage (exp38 setup: a tenth of each draw, 2 A source, 320 counts per bin, 2 rounds)
# under what a real scan adds and the simulation left out:
#   blur   : detector point spread, Gaussian sd 2 px (0.25 bin) on the binned data
#   drift  : specimen drift 5 A over each 4096-frame scan along a random direction (frames in row order)
#   distort: scan y step 3% long and 2 deg shear, not known to the fit
#   all    : the three together
# arm suffix "+cal": a second scan at a known extra DC nm of defocus (the corrector is the ruler). With a
# scan map T (true = T measured), the linear part of the measured shifts is T^-1 C1 I, so the difference of
# the two linear maps is T^-1 DC: T follows, the shifts are mapped back, and the normal fit runs on them.
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M
import exp38_parallax_sim as P
from scipy.ndimage import gaussian_filter


DC = -10


def episode(k, arm, src=2.0, rounds=3):
    cal = arm.endswith('+cal'); arm = arm.replace('+cal', '')
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = P.film(rng)
    nrng = np.random.default_rng(7000 + k); arng = np.random.default_rng(500 + k)
    knob = -0.9 * hid; Es = [R.phase_error(M.to_ab(hid + knob))]
    def acquire(ab, pos):
        d4 = P.scan4d(ab, ph, pos)
        d4 = gaussian_filter(d4, (src / P.STEP, src / P.STEP, 0, 0), mode="nearest")
        if arm in ("blur", "all"):
            d4 = gaussian_filter(d4, (0, 0, 0.25, 0.25))
        return nrng.poisson(d4 / d4.mean() * 320).astype(np.float32)
    for r in range(rounds):
        ab = dict(M.to_ab(hid + knob)); ab["C1"] += P.D
        pos = None
        dr = arng.normal(size=2); dr = dr / np.linalg.norm(dr) * 5.0 / P.dx / P.NS**2   # grid px per frame
        if arm in ("drift", "distort", "all"):
            def pos(i, j, dr=dr):
                y, x = i * P.ST, j * P.ST
                if arm in ("distort", "all"):
                    y, x = y * 1.03, x + y * np.tan(np.radians(2))
                if arm in ("drift", "all"):
                    t = i * P.NS + j; y, x = y + dr[0] * t, x + dr[1] * t
                return y, x
        s, th, q = P.raw(acquire(ab, pos), 1)
        # calibrate on the last round only: from E ~ 20 the general fit gave T up to 1.8 (higher-order terms
        # still large leak into the free linear map); from E ~ 2-4 it read the identity to 1%
        if cal and r == rounds - 1:
            s2, _, q2 = P.raw(acquire(dict(ab, C1=ab["C1"] + DC), pos), 1)
            dL = P.fit_c(s2, th, q2, True) - P.fit_c(s, th, q, True)
            T = np.linalg.inv(dL / (DC * 10))
            s = s @ T.T
        c = P.fit_c(s, th, q); c[0] -= P.D * 10
        knob = knob - c
        Es.append(R.phase_error(M.to_ab(hid + knob)))
    return Es


if __name__ == "__main__":
    nd = int(sys.argv[2])
    for arm in sys.argv[1].split(","):
        E = np.array([episode(k, arm) for k in range(nd)])
        print(f"{arm:8s}: median E per round {np.round(np.median(E, 0), 2).tolist()}  final {np.round(E[:, -1], 2).tolist()}  "
              f"aligned {int((E[:, -1] <= 2.6).sum())}/{nd}", flush=True)
