"""Why is the polymer contrast a quarter of the cosine law? Monte Carlo of electrons in a film on silicon.

Single scattering with the cross sections of Browning et al. 1994 and the energy loss of Joy and Luo 1989. The TOP surface has a slope
(5.7 deg over 0.8 um, so +-40 nm, as on the polymer domains), the silicon under the film stays flat. Electrons that leave are sorted on the four quadrants of the stored detector ring, weighted with their energy.
No number is fitted to the images. Output: montecarlo.json. Needs numba; about 35 minutes on 4 cores.
"""
import json
import sys
from multiprocessing import Pool
import numpy as np
from numba import njit
from fsdata import OUT
from phases import cosine_law

#            mean Z, mean A, density g/cm3 (Z and A averaged over the atoms by weight)
MAT = {"PS": (5.61, 11.16, 1.05), "LDPE": (5.28, 10.43, 0.92), "Si": (14, 28.09, 2.33), "brass": (29.4, 64.4, 8.45)}
RING, Z_POLYMER, Z_BRASS = (3, 9.35), 15.5267 - 2.8, 15.9363 - 2.8
SLOPE, HALF = 0.1, 0.4      # slope of the surface, and half width (um) of the sloped strip; flat outside
CUT = 1.0                  # keV, slower electrons are dropped


@njit(fastmath=True)
def run(n, E0, film, sub, t, slope, half, cut, r0, r1, seed):
    """Depth z grows downwards (um). Film between the sloped surface and z = t, then substrate. Returns left, right (energy), and yields."""
    np.random.seed(seed); L = R = 0.0; back = 0
    for _ in range(n):
        x = z = 0.0; ux, uy, uz = 0.0, 0.0, 1.0; E = E0
        while E > cut:
            Z, A, rho = film if z < t else sub
            s = 3e-18 * Z ** 1.7 / (E + 0.005 * Z ** 1.7 * np.sqrt(E) + 0.0007 * Z * Z / np.sqrt(E))      # cm2
            step = -np.log(np.random.random()) * A / (6.022e23 * rho * s) * 1e4                           # um
            xn, zn = x + step * ux, z + step * uz
            if zn < -slope * min(max(xn, -half), half):                                                                      # out through the top surface
                back += 1
                if uz < 0:
                    tn = np.sqrt(ux * ux + uy * uy) / -uz
                    if r0 < tn < r1:
                        if ux < 0: L += E
                        else: R += E
                break
            x, z = xn, zn; J = (11.5 * Z if Z < 13 else 9.76 * Z + 58.5 * Z ** -0.19) * 1e-3
            E -= 78500 * rho * Z / (A * E) * np.log(1.166 * (E + 0.85 * J) / J) * step * 1e-4
            if E <= cut: break
            q = 300 * E ** (1 - Z / 2000) / Z + Z ** 3 / (3e5 * E); u = np.random.random()
            if np.random.random() < q / (1 + q):
                a = 7e-3 / E; c = 1 - 2 * a * u / (1 + a - u)
            else:
                c = 1 - 2 * u
            sn = np.sqrt(max(0.0, 1 - c * c)); p = 2 * np.pi * np.random.random(); cp, sp = np.cos(p), np.sin(p)
            if abs(uz) > 0.99999:
                ux, uy, uz = sn * cp, sn * sp, c * np.sign(uz)
            else:
                w = np.sqrt(1 - uz * uz)
                ux, uy, uz = ux * c + sn * (ux * uz * cp - uy * sp) / w, uy * c + sn * (uy * uz * cp + ux * sp) / w, uz * c - sn * w * cp
    return L, R, back / n


def job(a):
    name, E0, film, sub, t, D, n, seed = a; M = lambda k: tuple(float(v) for v in MAT[k]); L, R, eta = run(n, E0, M(film), M(sub), t, SLOPE, HALF, CUT, RING[0] / D, RING[1] / D, seed)
    return name, L, R, eta


def brightness(res):
    """Second test of the same idea: do the dark domains stand as high as a thicker film must be to look that dark? (start: 50 nm of PS)"""
    from scipy.ndimage import binary_erosion, gaussian_filter
    from phases import DARK, Field
    reg, maps = json.load(open(f"{OUT}/registration.json")), dict(np.load(f"{OUT}/maps.npz")); t = np.array([.05, .1, .15, .2, .3, .5]); s = np.array([res[f"PS {a} um on silicon"]["signal"] for a in t]); o = {}
    for n in ("polymer_fine", "polymer_broad"):
        F = Field(n, reg, maps); q = F.put(gaussian_filter(F.d["q"].mean(0), 2)); a, b = (binary_erosion(m, iterations=6) for m in (F.mask, ~F.mask)); base = np.array([np.median(r[k]) for r, k in zip(F.h, b)])[:, None]
        o[n] = dict(extra_thickness_from_brightness_nm={str(k): round(1e3 * (np.interp(-(np.median(q[a]) - k) / (np.median(q[b]) - k), -s / s[0], t) - .05)) for k in DARK},
                    afm_height_nm=round(1e3 * float(np.median(F.h[a]) - np.median(F.h[b]))), afm_height_line_levelled_nm=round(1e3 * float(np.median((F.h - base)[a]) - np.median((F.h - base)[b]))))
    return o


def main():
    n = int(float(sys.argv[1])) if len(sys.argv) > 1 else 20_000_000; P = 4; law = {"brass": cosine_law(RING, Z_BRASS), "polymer": cosine_law(RING, Z_POLYMER)}; thick = {"PS": (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0), "LDPE": (0.1, 0.2)}
    J = [("brass", 15.0, "brass", "brass", 0.0, Z_BRASS), ("silicon", 7.5, "Si", "Si", 0.0, Z_POLYMER)] + [("PS bulk", 7.5, "PS", "PS", 0.0, Z_POLYMER)] + [(f"{m} {t} um on silicon", 7.5, m, "Si", t, Z_POLYMER) for m in thick for t in thick[m]]
    with Pool(P) as p:
        out = p.map(job, [(*j, n // P, 10 * i + k) for i, j in enumerate(J) for k in range(P)], chunksize=1)
    res = {"slope": SLOPE, "half_width_um": HALF, "electrons": n, "cosine_law": law}
    for j in J:
        r = np.array([o[1:] for o in out if o[0] == j[0]]); u = (r[:, 0] - r[:, 1]) / (r[:, 0] + r[:, 1]) / SLOPE / law["brass" if j[0] == "brass" else "polymer"]; s = r.sum(0)
        res[j[0]] = dict(contrast_over_cosine_law=round(float((s[0] - s[1]) / (s[0] + s[1]) / SLOPE / law["brass" if j[0] == "brass" else "polymer"]), 3), error=round(float(u.std(ddof=1) / np.sqrt(P)), 3), backscattered=round(float(r[:, 2].mean()), 4), signal=float(s[:2].sum() / n / j[1]))
        print(j[0], res[j[0]], flush=True)
    res["brightness_check"] = brightness(res); print(res["brightness_check"])
    json.dump(res, open(f"{OUT}/montecarlo.json", "w"), indent=1)


if __name__ == "__main__":
    main()
