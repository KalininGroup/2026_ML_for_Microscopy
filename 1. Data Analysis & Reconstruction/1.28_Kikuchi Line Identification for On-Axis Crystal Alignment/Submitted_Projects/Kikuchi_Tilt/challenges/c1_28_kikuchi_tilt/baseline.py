"""Two simple rules for the pole, on the same patterns, next to bands.py. python baseline.py (after simulate.py, check.py ... sim 1 and check.py ... real)
symmetry: the [110] pattern looks the same after half a turn around the pole, so the pole is where the pattern best matches itself turned by 180 degrees.
light: the diffuse light leans towards the zone axis, so the pole is taken in proportion to the centre of the light around the beam disc.
Two versions of the symmetry rule are shown: the plain sum, and the sum divided by the number of pixels that overlap after the turn (a pole far from the
middle of the camera has less overlap, so the plain sum pulls towards the middle). "May refuse" = the rule answers only the 48 patterns where its best
point beats every other point, more than 15 pixels away, by most. The light rule was also chosen on the simulated patterns of this table, which favours it."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from bands import prepare, SCALE
from check import noisy
from data import frames
REACH = 126                                        # pixels searched around the beam, as in bands.py


def symmetry(d, m, beam, divide=False):
    """Product of the band contrast with itself turned by 180 degrees, summed, for every centre at once (Fourier transform). Returns centre, lead over the rest."""
    z = 1024; turn = lambda a: np.fft.irfft2(np.fft.rfft2(a, (z, z)) ** 2, (z, z)); c = turn(d * m); y, x = np.indices((z, z)) / 2.; ok = np.hypot(x - beam[0], y - beam[1]) < REACH
    if divide: n = turn(m.astype(float)); ok &= n > .05 * n.max(); c = c / np.maximum(n, .1 * n.max())
    c = np.where(ok, c, -np.inf); j, i = np.unravel_index(c.argmax(), c.shape); p = np.array([i, j]) / 2.; return p, c.max() / np.where(np.hypot(x - p[0], y - p[1]) > 15, c, -np.inf).max()


def light(img, beam):
    y, x = np.indices(img.shape); r = np.hypot(x - beam[0], y - beam[1]); w = gaussian_filter(img, 1.2) * ((r > 44) & (r < 150)); return np.array([(w * x).sum(), (w * y).sum()]) / w.sum()


def rules(img):
    """Pole by the plain symmetry rule, by the divided one, by the light rule; then the lead of the two symmetry rules."""
    d, m, beam = prepare(img); (p, a), (q, b) = symmetry(d, m, beam), symmetry(d, m, beam, True); return [(v - beam) / SCALE for v in (p, q, light(img, beam))] + [np.array([a, b])]


def show(t, e): print("%-72s error median %.2f, 90 %% %.2f, worst %.2f | within 0.5 deg %d of %d" % (t, np.median(e), np.quantile(e, .9), e.max(), (e < .5).sum(), len(e)))


if __name__ == "__main__":
    S = np.load("../../outputs/1.28/sim_1.npz"); T = S["tilt"]; R = json.load(open("results/simulated.json")); ok = np.array([r["accepted"] for r in R]); P = np.array([rules(noisy(g, 100 + k)) for k, g in enumerate(S["img"])])
    L = P[:, 2]; L = L * (L * T).sum() / (L * L).sum()                         # one factor, fitted on these same patterns: again in its favour
    for n, p in (("symmetry, plain sum", P[:, 0]), ("symmetry, divided by overlap", P[:, 1]), ("light", L), ("bands", np.array([r["pole"] for r in R]))):
        e = np.hypot(*(p - T).T); show("simulated, %s, the patterns that bands.py accepts" % n, e[ok]); show("simulated, %s, all patterns" % n, e)
        if n[:3] == "sym": k = np.argsort(-P[:, 3, int("div" in n)])[:ok.sum()]; show("simulated, %s, may refuse" % n, e[k])
    import tilt
    Q = np.array([rules(f["img"]) for f in frames("../../data/1.28")]); A, t = tilt.A, tilt.tilt[:, 0]
    for n, p in (("symmetry, plain sum", Q[:, 0]), ("symmetry, divided by overlap", Q[:, 1]), ("light", Q[:, 2]), ("bands", tilt.pole)):
        tilt.pole = p; e, f = [], []
        for i in A:
            m = A[A != i]; u, _ = tilt.direction(m); e.append(t[i] + tilt.correction(i, u)[0] - np.mean([t[j] + tilt.correction(j, u)[0] for j in m])); f.append(np.polyfit(p[m] @ u, t[m], 1) @ [p[i] @ u, 1] - t[i])
        show("recorded alpha series, %s, crystal scale" % n, np.abs(e)); show("recorded alpha series, %s, calibrated on the others" % n, np.abs(f))
    tilt.pole = P0 = np.array([r["pole"] for r in tilt.R0]); k = tilt.ok
    for n, v in (("plain sum", 0), ("divided by overlap", 1)): show("recorded, distance symmetry (%s) to bands, all accepted" % n, np.hypot(*(Q[:, v] - P0).T)[k])
