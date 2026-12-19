"""Camera scale without the tilt labels: a band of planes (hkl) is 2 theta_Bragg wide, so GaAs at 300 kV is the ruler.

The reference star (mean of the registered frames) is compared with the [110] star of GaAs for every scale (px/deg) and rotation.
python crystal.py: recorded frames. python crystal.py sim: the 24 least tilted patterns of simulated set 1, made at 21.5 px/deg, to test this ruler."""
import itertools, sys
import numpy as np
from scipy.ndimage import gaussian_filter
from data import frames
from register import prepare, locate, reference, N
from pole import find

A0, KV = 5.653, 300e3
LAM = 12.2643 / np.sqrt(KV * (1 + .978476e-6 * KV))                                          # electron wavelength, angstrom
ZONE, UP = np.array([1, 1, 0]) / 2 ** .5, np.array([0, 0, 1.])


def bands(dmin=.75):
    """(angle of the plane normal in the pattern, half width in degrees, structure factor weight) of the zone's reflections."""
    out, side = [], np.cross(ZONE, UP)
    for h in itertools.product(range(-8, 9), repeat=3):
        h = np.array(h)
        if h @ np.array([1, 1, 0]) or not h.any() or len({v % 2 for v in h}) > 1 or tuple(h) < tuple(-h): continue
        g = np.linalg.norm(h) / A0
        if 1 / g < dmin: continue
        s = h.sum() % 4; f = {0: 64 + 1., 2: .05, 1: 32.5, 3: 32.5}[s] ** .5 * np.exp(-1.5 * g * g) / (1 + 4 * g * g)      # Ga, As nearly equal
        out.append((np.arctan2(h @ UP, h @ side), np.degrees(LAM * g / 2), f))
    return np.array(out)


def star(scale, rot, blur=.12):
    y, x = np.indices((N, N)) - N / 2.; I = np.zeros((N, N))
    for a, hw, f in bands():
        u = np.abs(x * np.cos(a + rot) + y * np.sin(a + rot)) / scale
        I += f * hw ** -.0 * (1 / (1 + np.exp((u - hw) / (blur / 2))))
    return I


def compare(S, T, M):
    S = S - gaussian_filter(S, 18); w = M / M.sum(); S = S - (S * w).sum(); T = T - (T * w).sum()
    return (S * T * w).sum() / np.sqrt((S * S * w).sum() * (T * T * w).sum())


if __name__ == "__main__":
    sim = sys.argv[1:] == ["sim"]
    if sim:
        from check import noisy
        S = np.load("../../outputs/1.28/sim_1.npz"); k = np.argsort(np.hypot(*S["tilt"].T))[:24]; g = S["img"]; P = [prepare(noisy(g[i], 100 + i)) for i in k]; R = [(S["beam"] + 21.5 * S["tilt"][i],) for i in k]; use = range(24)      # true poles: only the widths are tested
    else:
        F = frames("../../data/1.28"); k0 = [f["name"].startswith("21.08.52") for f in F].index(True); P = [prepare(f["img"]) for f in F]; at = find(F[k0]["img"], 60)[0]
        R = [locate(*p[:2], *P[k0][:2], at) for p in P]; use = [k for k in range(len(F)) if not P[k][3] and R[k][2] > 2.5]
    T, M = reference(P, [r[0] for r in R], use, np.array([N / 2, N / 2])); y, x = np.indices((N, N)) - N / 2
    r = np.hypot(x, y); M = M * (r > 25) * (r < 125); print("frames in the reference", len(use))
    best = []
    for s in np.arange(14, 64, 2.):
        c = [compare(star(s, np.radians(a)), T, M) for a in range(0, 180, 3)]; best.append((max(c), s, 3 * int(np.argmax(c))))
    print("by scale", [(b[1], round(b[0], 3), b[2]) for b in best])
    c, s, a = max(best)
    q = max((compare(star(s + ds, np.radians(a + da)), T, M), s + ds, a + da) for ds in np.arange(-3, 3.1, .5) for da in np.arange(-3, 3.1, .5)); print("best: corr %.3f scale %.1f px/deg rotation %.1f deg" % q)
    print("near the best", [(float(v), round(max(compare(star(v, np.radians(q[2] + da)), T, M) for da in (-1, 0, 1)), 3)) for v in np.arange(18, 27.1, .5)])
    if sim: sys.exit()
    import cv2
    S = star(q[1], np.radians(q[2])); S = S - gaussian_filter(S, 18); v = lambda z: np.clip(z[96:416, 96:416] / z[96:416, 96:416].std() * 50 + 128, 0, 255).astype(np.uint8)
    cv2.imwrite("../../outputs/1.28/star.png", np.hstack([v(T), v(S)]))
