"""Challenge 3.7 (01 Track A): recover the 11 hidden profile fields of a mystery instrument by simulation.

Each acquisition is rendered on the twin with trial values and compared in a space that ignores what it does
not constrain: the diffraction pattern as log radial profiles in azimuthal sectors (camLCal, ellip, ellipAng),
the HAADF image as its log power spectrum (magCal, scanAspect, scanShear, sourceSize, translation-free), and the
focal series as log radial power spectra (CsUnc, Cc, dE, convTEM, with the pixel set by magCal). Each group is
started from a grid and finished by least squares on the residual vector.

usage: python calib/fit.py val N      self-made mystery instruments, scored with the organizers' scorer
       python calib/fit.py mystery    mystery-A, writes calib/mystery-A.profile.json
"""
import importlib.util, json, sys, time
sys.path.insert(0, "calib")
import twin
import numpy as np, temview_kit as tk
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import least_squares

C = "vendor/TEM-view-hackathon-2026/challenges/01-twin-vs-reality"
spec = importlib.util.spec_from_file_location("sp", f"{C}/score_profile.py")
sp = importlib.util.module_from_spec(spec); spec.loader.exec_module(sp)
RANGE = json.load(open(f"{twin.D}/README.json"))["fit_these"]


def z(v):
    v = v - v.mean()
    return v / (v.std() + 1e-12)


def f_diff(img):
    """Log radial profiles in 36 sectors, r 8-125 px, each standardized."""
    L = np.log1p(np.clip(img, 0, None))
    n = L.shape[0]; c = n / 2
    r = np.arange(8, 125, 0.5); ph = np.linspace(0, np.pi, 37)[:-1]  # Friedel symmetry: half the circle
    out = []
    for p in ph:
        a = np.concatenate([np.linspace(p - 0.04, p + 0.04, 3), np.linspace(p - 0.04, p + 0.04, 3) + np.pi])
        x = c + np.outer(np.cos(a), r); y = c + np.outer(np.sin(a), r)
        out.append(z(gaussian_filter(map_coordinates(L, [y, x], order=1).mean(0), 1.0)))
    return np.concatenate(out)


def _ps(img):
    n = img.shape[0]; w = np.hanning(n)
    return np.abs(np.fft.fftshift(np.fft.fft2((img - img.mean()) * np.outer(w, w)))) ** 2


def f_stem(img):
    """The image itself, low-passed (sigma 1.2 px) and standardized: the twin draws the same SrTiO3 layout every
    time, so real-space matching pins the scan geometry. Tried first and dropped: the log power spectrum (wrong
    magnification basin, 0.937 for 0.971) and indexed Bragg vectors (eight {110} peaks from two mirrored
    orientations made the indexing flip between renders)."""
    return z(gaussian_filter(img, 1.2)).ravel() / 15


def f_tem(stack):
    """The five frames, low-passed (sigma 0.8 px) and standardized. The twin shows the same gold-on-carbon
    area, so once magCal sets the pixel the frames match at correlation 0.99. Radial power spectra (first try)
    got Cs right but left the envelope to a near-flat valley: convTEM at its bound, focal spread off 2x."""
    return np.concatenate([z(gaussian_filter(im, 0.8)).ravel() for im in stack]) / 30


MC2 = 510998.95


def spread(cc, de, kV=200, dvv=1e-6, dii=0.5e-6):
    """Focal spread (A) as js/profile.js computes it: Cc and dE enter the TEM image only through this."""
    E = kV * 1e3; sE = de / 2.355 / E; rel = (1 + E / MC2) / (1 + E / (2 * MC2))
    return cc * 1e7 * rel * np.sqrt(sE * sE + dvv * dvv + 4 * dii * dii)


def split_spread(D, rng=np.random.default_rng(0)):
    """(Cc, dE) for a fitted focal spread D: the pair with the best expected score over every pair in the
    allowed box that gives the same D within 2%, under a uniform prior. The data cannot do better."""
    cc = rng.uniform(*RANGE["Cc"]["allowed"], 400000); de = rng.uniform(*RANGE["dE"]["allowed"], 400000)
    k = np.abs(spread(cc, de) / D - 1) < 0.02
    cc, de = cc[k], de[k]
    if len(cc) < 20:
        return None
    gc, ge = np.linspace(*RANGE["Cc"]["allowed"], 81), np.linspace(*RANGE["dE"]["allowed"], 61)
    best = max(((a, b) for a in gc for b in ge),
               key=lambda ab: np.mean(np.exp(-abs(ab[0] - cc) / 0.15)) + np.mean(np.exp(-abs(ab[1] - de) / 0.08)))
    return float(best[0]), float(best[1]), len(cc)


GROUPS = {
    "diff": (("camLCal", "ellip", "ellipAng"), f_diff),
    "stem": (("magCal", "scanAspect", "scanShear", "sourceSize"), f_stem),
    "tem": (("CsUnc", "Cc", "convTEM"), f_tem),  # dE held at 0.75: only the spread counts
}


def fit_group(m, base, g, data, grid):
    keys, f = GROUPS[g]
    fd = f(data)

    def res(v):
        prof = dict(base, **dict(zip(keys, v)))
        return f(twin.render(m, prof, (g,))[g]) - fd

    best = min(grid, key=lambda v: np.sum(res(v) ** 2))
    lo = [RANGE[k]["allowed"][0] for k in keys]; hi = [RANGE[k]["allowed"][1] for k in keys]
    if "ellipAng" in keys:  # an axis: let it run past the ends, fold afterwards
        i = keys.index("ellipAng"); lo[i], hi[i] = -180, 180
    step = {"camLCal": 1e-3, "ellip": 1e-3, "ellipAng": 1.0, "magCal": 1e-3, "scanAspect": 1e-3, "scanShear": 0.05,
            "sourceSize": 0.02, "CsUnc": 0.01, "Cc": 0.03, "dE": 0.02, "convTEM": 0.003}
    r = least_squares(res, np.clip(best, lo, hi), bounds=(lo, hi), x_scale=[step[k] * 10 for k in keys],
                      diff_step=[step[k] / max(abs(b), 1e-3) for k, b in zip(keys, best)], max_nfev=60)
    out = dict(zip(keys, map(float, r.x)))
    if "ellipAng" in out:
        out["ellipAng"] = (out["ellipAng"] + 90) % 180 - 90
    return out, float(np.mean(r.fun ** 2))


def grids():
    d = [(c, e, a) for c in np.arange(0.90, 1.101, 0.01) for e in (0.0,) for a in (0.0,)]
    return d


def fit(m, base, data):
    t0 = time.time()
    # diffraction: camLCal on a grid at no ellipticity, then ellipticity and axis on a grid at that camLCal
    keys, f = GROUPS["diff"]
    fd = f(data["diff"])
    rr = lambda v: np.sum((f(twin.render(m, dict(base, **dict(zip(keys, v))), ("diff",))["diff"]) - fd) ** 2)
    c0 = min(np.arange(0.90, 1.1001, 0.005), key=lambda c: rr((c, 0, 0)))
    e0, a0 = min(((e, a) for e in (0.005, 0.015, 0.025, 0.035) for a in range(-90, 90, 15)), key=lambda ea: rr((c0, *ea)))
    pd, cd = fit_group(m, base, "diff", data["diff"], [(c0, e0, a0)])
    # STEM: magCal on a grid, then shear, then all four
    keys, f = GROUPS["stem"]
    fs = f(data["stem"])
    rs = lambda v: np.sum((f(twin.render(m, dict(base, **dict(zip(keys, v))), ("stem",))["stem"]) - fs) ** 2)
    m0, a0 = min(((c, a) for c in np.arange(0.92, 1.0801, 0.004) for a in np.arange(0.95, 1.0501, 0.005)),
                 key=lambda q: rs((*q, 0.0, 0.9)))
    h0 = min(np.arange(-3, 3.01, 0.25), key=lambda h: rs((m0, a0, h, 0.9)))
    ps, cs = fit_group(m, base, "stem", data["stem"], [(m0, a0, h0, ss) for ss in (0.5, 0.8, 1.1, 1.4)])
    # TEM: the pixel follows magCal, so fit with the STEM magnification in place
    b2 = dict(base, **ps, dE=0.75)
    gt = [(cs_, cc, cv) for cs_ in np.arange(0.85, 2.8, 0.1) for cc in (1.2, 1.8, 2.4) for cv in (0.05, 0.1)]
    pt, ct = fit_group(m, b2, "tem", data["tem"], gt)
    D = spread(pt["Cc"], 0.75)
    sp_ = split_spread(D)
    pt["focal_spread_A"] = float(D)
    if sp_:
        pt["Cc"], pt["dE"] = sp_[0], sp_[1]
    else:
        pt["dE"] = 0.75
    out = {**pd, **ps, **pt}
    return out, {"diff": cd, "stem": cs, "tem": ct, "s": time.time() - t0}


def main():
    m = tk.connect()
    base = m.profile()
    if sys.argv[1] == "val":
        rng = np.random.default_rng(37)
        tot = []
        for i in range(int(sys.argv[2])):
            truth = {k: float(rng.uniform(*RANGE[k]["allowed"])) for k in twin.FIT}
            data = twin.render(m, dict(base, **truth), rng=rng)
            est, info = fit(m, base, data)
            sc = sp.score(est, truth)
            tot.append(sc["total"])
            print(f"val {i}: total {sc['total']}  ({info['s']:.0f}s)", flush=True)
            for k in twin.FIT:
                print(f"   {k:10s} true {truth[k]:9.4f}  est {est[k]:9.4f}  score {sc['per_parameter'][k]}", flush=True)
        print(f"VAL mean total {np.mean(tot):.1f} over {len(tot)}")
    else:
        s, d, h = twin.load()
        est, info = fit(m, base, {"tem": s, "diff": d, "stem": h})
        print(json.dumps(est, indent=1), info)
        prof = dict(base, **est, name="mystery-A, fitted by simulation (calib/fit.py)")
        json.dump(prof, open("calib/mystery-A.profile.json", "w"), indent=1)
        dflt = sp.score(base, est)
        print("default profile scored against our estimate (sanity):", dflt["total"])


if __name__ == "__main__":
    main()
