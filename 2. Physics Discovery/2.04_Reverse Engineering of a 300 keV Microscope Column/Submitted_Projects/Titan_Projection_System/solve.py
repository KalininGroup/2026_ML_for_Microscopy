"""
Template solution for challenge 2.4, Titan column reverse engineering (ML in Microscopy Hackathon 3).

The organisers run your uploaded solution on 3 secret seeds per level, against the column-oracle server:

    python -m tem_twin3.column_oracle.server --level L2 --seed <secret> --budget 3000 --time-limit 5400 &
    python solve.py --level L2 --seed <secret> --url http://127.0.0.1:8790 --out L2_<secret>.json --team "name"

so keep this command line: --level, --seed, --url, --out, --team. For practice, run the oracle in this process
(no server; truth available for seeds below 1000) and score the result:

    python solve.py --level L1 --seed 3 --local --out L1_3.json
    python -m mlm3.column_oracle.score L1_3.json           # or: python -m tem_twin3.column_oracle.score L1_3.json

Rules: talk to the column only through the calls of `col` below (set_lens, set_deflector, set_specimen,
set_ht_offset, reset, acquire, elements, nominal, hidden_parameters, info, state); truth() is for practice only
and refused on secret seeds. Your own model of the column from the public design (nominal()) is allowed.

Acquisition budget: 3000 full acquisitions per seed. One image costs max(1, floor(exposure_s / 5)) / sqrt(binning):
an unbinned image of up to 9.99 s costs 1, 10-14.99 s cost 2, 15 s cost 3; binning 4 costs 1/2, binning 16 costs
1/4. The server refuses an image that would exceed the budget; `Budget` below keeps count on your side.

Time limit: 1.5 h (5400 s) of wall clock per seed, counted from your first call to the column; after that the
server refuses every call but info(). Write your submission JSON before then: `col.time_left()` tells you how
much is left (this template writes a fallback submission first and overwrites it at the end).

As written, the template takes two example images and submits the public design with the prior uncertainty as
its estimate (score about 0.4): replace `estimate()` with your method.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

# Prior spread of the as-built deviations (1 sigma), as published in the challenge README
PRIOR = {"z_mm": 2.0, "half_width_rel": 0.15, "gain": 0.05, "hysteresis": 0.002,
         "deflector_gain_rel": 0.10, "rotation_deg": 5.0}
GRATING_PERIOD_M = 463e-9                    # calibration specimen: cross grating
BUDGET = 3000.0                              # full acquisitions per seed in the final runs
TIME_LIMIT_S = 5400.0                        # wall clock per seed in the final runs (1.5 h)


def cost(exposure_s: float = 0.01, binning: int = 8) -> float:
    """Budget cost of one image, in full acquisitions."""
    return max(1, int(math.floor(float(exposure_s) / 5.0 + 1e-9))) / math.sqrt(int(binning))


class Budget:
    """Wraps the column: counts the budget and refuses an image that would not fit (the server does the same)."""

    def __init__(self, col, budget: float = BUDGET, time_limit_s: float = TIME_LIMIT_S):
        self.col, self.budget, self.used, self.images = col, float(budget), 0.0, 0
        self.time_limit_s, self.t0 = float(time_limit_s), time.time()

    def left(self) -> float:
        """Budget left, in full acquisitions."""
        return self.budget - self.used

    def time_left(self) -> float:
        """Seconds left of the wall-clock limit (counted from opening the column)."""
        return self.time_limit_s - (time.time() - self.t0)

    def acquire(self, exposure_s: float = 0.01, binning: int = 8) -> dict:
        c = cost(exposure_s, binning)
        if self.used + c > self.budget + 1e-9:
            raise RuntimeError("budget: %.2f of %.0f used, this image costs %.2f" % (self.used, self.budget, c))
        shot = self.col.acquire(exposure_s=exposure_s, binning=binning)
        self.used += c
        self.images += 1
        return shot

    def __getattr__(self, name):                 # every other call goes to the column unchanged
        return getattr(self.col, name)


def _find_packages():
    """Put MLM3_Challenges (mlm3) or EDMORE (tem_twin3) on the path: a folder above this file, or $EDMORE."""
    import os
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "mlm3" / "column_oracle").is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
        if (p / "vendor" / "talos-twin" / "tem_twin3").is_dir():
            sys.path.insert(0, str(p / "vendor" / "talos-twin"))
    if os.environ.get("EDMORE"):
        sys.path.append(str(Path(os.environ["EDMORE"]) / "vendor" / "talos-twin"))


def open_column(a):
    """The column: the organisers' server (--url) or the oracle in this process (--local, practice)."""
    _find_packages()
    if a.local:
        try:
            from mlm3.column_oracle import ColumnOracle               # MLM3_Challenges (uses EDMORE)
        except ImportError:
            from tem_twin3.column_oracle import ColumnOracle          # EDMORE
        return ColumnOracle(a.level, a.seed)
    try:
        from mlm3.column_oracle.client import ColumnClient
    except ImportError:
        from tem_twin3.column_oracle.client import ColumnClient
    u = urlparse(a.url)
    return ColumnClient(u.hostname or "127.0.0.1", u.port or 8790)


def prior_sigma(key: str, nom: dict) -> float:
    return {"z_mm": PRIOR["z_mm"], "half_width_mm": PRIOR["half_width_rel"] * nom.get("half_width_mm", 1.0),
            "gain": PRIOR["gain"], "hysteresis": PRIOR["hysteresis"],
            "gain_mT_per_unit": PRIOR["deflector_gain_rel"] * nom.get("gain_mT_per_unit", 0.1),
            "rotation_deg": PRIOR["rotation_deg"]}[key]


def nominal_value(key: str, nom: dict) -> float:
    return {"hysteresis": 0.0}.get(key, nom.get(key, 0.0))


def grating_period(img, px, pad=8):
    """Period (m on the camera) and direction (deg) of the grating from the power spectrum (example measurement)."""
    im = img.astype(float)
    im = (im - im.mean()) * np.hanning(im.shape[0])[:, None] * np.hanning(im.shape[1])[None, :]
    n = im.shape[0] * pad
    P = np.abs(np.fft.fftshift(np.fft.fft2(im, s=(n, n)))) ** 2
    c, r = n // 2, 3 * pad
    P[c - r:c + r + 1, c - r:c + r + 1] = 0
    j, i = np.unravel_index(np.argmax(P), P.shape)
    ky, kx = (j - c) / (n * px), (i - c) / (n * px)
    return 1 / np.hypot(kx, ky), np.degrees(np.arctan2(-ky, kx))


def estimate(col: Budget, level: str, log=print):
    """Model-based fit of the hidden projection system (L1).

    Measurements (same code for the column and for the model): beam centroid on the camera and spot radius with the
    specimen out, grating orientation (mod 90 deg) with the specimen in, at many lens and image-deflector settings.
    Model: the public design traced with emtwin (identifiability.NominalModel); per setting its paraxial map gives
    the camera position of the axial ray, the magnification and the image rotation. Fit: multi-start trust-region
    least squares in prior-sigma units, staged (lenses from the spot radius, then rotation, then the deflectors,
    then all), followed by one correction pass where simulated images of the fitted model remove image-level
    biases (aberrated spots, finite spots). Uncertainties: Gauss-Newton covariance scaled by the reduced chi-square."""
    import os
    from scipy import ndimage
    from scipy.optimize import least_squares
    from mlm3.column_oracle import identifiability as idf

    # --- settings ---
    LENSES = ["diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2"]
    DEFS = ["image_deflector_upper", "image_deflector_lower"]
    LENS_STEPS = [-0.1, -0.05, -0.02, 0.02, 0.05, 0.1]
    PAIR_STEP = 0.05
    DEF_LENS_STEPS = [-0.05, -0.02, 0.02, 0.05]
    DEF_UNITS = 0.5
    BIN = 4
    EXPO = 0.01
    SIG_LOOSE = np.array([10e-6, 10e-6, 0.02, math.radians(0.7)])
    SIG_TIGHT = np.array([2e-6, 2e-6, 0.004, math.radians(0.25)])
    MIN_COH = 0.3
    STARTS = 16
    SEED_RNG = 2
    MAX_CHI2_DOF = 10.0             # above this the fit is treated as failed

    hidden = col.hidden_parameters()
    nom = col.nominal()
    model = idf.NominalModel(level)
    keys = sorted(model.base)
    if sorted(keys) != sorted((el, k) for el, ks in hidden.items() for k in ks):
        log("warning: the model's parameter list differs from the column's")
    prior = np.array([prior_sigma(k, nom.get(el, {})) for el, k in keys] + [0.2])   # last: radius offset
    base = np.array([model.base[k] for k in keys] + [0.0])
    NP = len(prior)
    lens_idx = [i for i, (el, k) in enumerate(keys) if el.endswith("_lens")] + [NP - 1]
    defl_idx = [i for i, (el, k) in enumerate(keys) if "deflector" in el]

    # --- design ---
    design = [dict(lens={}, defl={}, grating=True)]
    for n in LENSES:
        for s in LENS_STEPS:
            design.append(dict(lens={n: 1 + s}, defl={}, grating=True))
    for i in range(len(LENSES)):
        for j in range(i + 1, len(LENSES)):
            for si in (-PAIR_STEP, PAIR_STEP):
                for sj in (-PAIR_STEP, PAIR_STEP):
                    design.append(dict(lens={LENSES[i]: 1 + si, LENSES[j]: 1 + sj}, defl={}, grating=True))
    for d in DEFS:
        for xy in [(DEF_UNITS, 0.0), (0.0, DEF_UNITS)]:
            design.append(dict(lens={}, defl={d: xy}, grating=False))
            for n in LENSES:
                for s in DEF_LENS_STEPS:
                    design.append(dict(lens={n: 1 + s}, defl={d: xy}, grating=False))
    is_lens = np.array([not st["defl"] for st in design])
    log("design: %d settings (%d lens-only)" % (len(design), is_lens.sum()))

    npx = 4096 // BIN
    px = 14e-6 * BIN
    xs = (np.arange(npx) + 0.5) * px - npx * px / 2
    ys = npx * px / 2 - (np.arange(npx) + 0.5) * px

    # --- measure: the column first; later the model with the same code (image-level corrections) ---
    cache = os.environ.get("SOLVE_CACHE")
    data = {}
    if cache and os.path.exists(cache):
        z = np.load(cache)
        data["col"] = (z["meas"], z["coh"])
    t0 = time.time()
    for dev_name in ["col", "model"]:
        if dev_name in data:
            continue
        if dev_name == "model":
            break                      # the model pass runs after the first fit (below)
        dev = col
        meas, coh = np.zeros((len(design), 4)), np.zeros(len(design))
        for q, st in enumerate(design):
            dev.reset()
            for n, v in st["lens"].items():
                dev.set_lens(n, v)
            for n, v in st["defl"].items():
                dev.set_deflector(n, *v)
            dev.set_specimen(False)
            im = dev.acquire(exposure_s=EXPO, binning=BIN)["image"].astype(float)
            w = im.sum()
            meas[q, 0] = (im.sum(0) * xs).sum() / w
            meas[q, 1] = (im.sum(1) * ys).sum() / w
            meas[q, 2] = math.log(math.sqrt((im > 0.5 * ndimage.gaussian_filter(im, 1).max()).sum() / math.pi) * px)
            if st["grating"]:
                dev.set_specimen(True)
                g = ndimage.gaussian_filter(dev.acquire(exposure_s=EXPO, binning=BIN)["image"].astype(float), 0.7)
                gy = ndimage.sobel(g, 0)
                gx = ndimage.sobel(g, 1)
                wg = gx ** 2 + gy ** 2
                zz = np.sum(wg * np.exp(4j * np.arctan2(-gy, gx)))
                meas[q, 3] = np.angle(zz) / 4
                coh[q] = abs(zz) / wg.sum()
        dev.reset()
        data["col"] = (meas, coh)
        if cache:
            np.savez(cache, meas=meas, coh=coh)
    meas, coh = data["col"]
    log("measured in %.0f s, %.1f acquisitions" % (time.time() - t0, col.used))

    model.reset()
    ln_r_spec = model.observables()[0][6]
    zs, zc = model.scope.sample.z, model.scope.detector("bm_ceta").z
    W = np.zeros_like(meas)
    W[~is_lens, 0] = 1
    W[~is_lens, 1] = 1
    W[is_lens, 2] = 1
    W[is_lens & (coh > MIN_COH), 3] = 1
    state = dict(fixed=np.zeros(NP), free=lens_idx, idx=np.arange(len(design)), w=W, sig=SIG_LOOSE,
                 corr=np.zeros_like(meas))

    def residuals(x):                  # the callable least_squares needs
        full = state["fixed"].copy()
        full[state["free"]] = x
        th = base + prior * full
        model.set_params({k: float(v) for k, v in zip(keys, th[:-1])})
        out = np.zeros((len(state["idx"]), 4))
        for i, q in enumerate(state["idx"]):
            model.reset()
            for n, v in design[q]["lens"].items():
                model.set_lens(n, v)
            for n, v in design[q]["defl"].items():
                model.set_deflector(n, *v)
            model._apply_commands()
            Mk, o0 = model.rs._paraxial_map(zs, zc)
            A = Mk[:2, :2]
            y = meas[q] - state["corr"][q]
            out[i, 0] = y[0] - o0[0]
            out[i, 1] = y[1] - o0[1]
            out[i, 2] = y[2] - 0.5 * math.log(abs(np.linalg.det(A)) + 1e-300) - ln_r_spec - th[-1]
            rot = math.atan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1])
            out[i, 3] = (y[3] - rot + math.pi / 4) % (math.pi / 2) - math.pi / 4
        out = np.nan_to_num(out, nan=1e3, posinf=1e3, neginf=-1e3)
        return np.concatenate([(out * state["w"][state["idx"]] / state["sig"]).ravel(), x])

    # --- staged, multi-start fit ---
    u = np.zeros(NP)
    rng = np.random.default_rng(SEED_RNG)
    single = np.array([len(st["lens"]) <= 1 and not st["defl"] for st in design])
    stages = [("lenses from the spot radius", lens_idx, single, 0.0, STARTS, SIG_LOOSE),
              ("lenses with rotation", lens_idx, is_lens, 1.0, 1, SIG_LOOSE),
              ("deflectors", defl_idx, ~is_lens, 1.0, 1, SIG_LOOSE),
              ("all", list(range(NP)), np.ones(len(design), bool), 1.0, 1, SIG_LOOSE)]
    best = None
    for name, free, sel, wrot, nst, sig in stages:
        state["fixed"] = u.copy()
        state["free"] = free
        state["idx"] = np.nonzero(sel)[0]
        state["sig"] = sig
        ww = W.copy()
        ww[:, 3] *= wrot
        state["w"] = ww
        best = None
        for s in range(nst):
            x0 = u[free].copy() if s == 0 else rng.normal(0, 1, len(free))
            res = least_squares(residuals, x0, method="trf", max_nfev=40 if nst > 1 else 30, diff_step=1e-3, bounds=(-3.0, 3.0))
            if best is None or res.cost < best.cost:
                best = res
            if best.cost < 0.5 * len(state["idx"]):
                break
            if col.time_left() < 1800:
                break
        u[free] = best.x
        log("stage %s: cost %.1f (%.0f s)" % (name, best.cost, time.time() - t0))

    # --- correction pass: simulated images of the fitted model, measured with the same code ---
    if col.time_left() > 1500:
        model.set_params({k: float(v) for k, v in zip(keys, (base + prior * u)[:-1])})
        sim = np.zeros_like(meas)
        for q, st in enumerate(design):
            model.reset()
            for n, v in st["lens"].items():
                model.set_lens(n, v)
            for n, v in st["defl"].items():
                model.set_deflector(n, *v)
            model.set_specimen(False)
            im = model.acquire(exposure_s=EXPO, binning=BIN)["image"].astype(float)
            w = im.sum()
            sim[q, 0] = (im.sum(0) * xs).sum() / w
            sim[q, 1] = (im.sum(1) * ys).sum() / w
            sim[q, 2] = math.log(math.sqrt((im > 0.5 * ndimage.gaussian_filter(im, 1).max()).sum() / math.pi) * px)
            if st["grating"]:
                model.set_specimen(True)
                g = ndimage.gaussian_filter(model.acquire(exposure_s=EXPO, binning=BIN)["image"].astype(float), 0.7)
                gy = ndimage.sobel(g, 0)
                gx = ndimage.sobel(g, 1)
                wg = gx ** 2 + gy ** 2
                sim[q, 3] = np.angle(np.sum(wg * np.exp(4j * np.arctan2(-gy, gx)))) / 4
        # analytic observables at the same estimate; the difference is the image-level bias
        state["fixed"] = u.copy()
        state["free"] = list(range(NP))
        state["idx"] = np.arange(len(design))
        state["w"] = np.ones_like(W)
        state["sig"] = np.ones(4)
        state["corr"] = np.zeros_like(meas)
        meas_saved = meas.copy()
        meas = sim
        ana = sim - residuals(u)[:-NP].reshape(-1, 4)       # sim - (sim - analytic) = analytic
        meas = meas_saved
        corr = sim - ana
        corr[:, 3] = (corr[:, 3] + math.pi / 4) % (math.pi / 2) - math.pi / 4
        corr[:, 2] += u[-1] * prior[-1]                       # the bias excludes the fitted radius offset
        state["corr"] = corr
        state["w"] = W
        state["sig"] = SIG_TIGHT
        best = least_squares(residuals, np.clip(u, -2.99, 2.99), method="trf", max_nfev=30, diff_step=1e-3,
                             bounds=(-3.0, 3.0))
        u = best.x.copy()
        log("corrected fit: cost %.1f (%.0f s)" % (best.cost, time.time() - t0))

    # --- uncertainties ---
    J = best.jac
    n_obs = int(state["w"].sum())
    dof = max(1, n_obs - NP)
    chi2 = float(2 * best.cost - np.sum(best.x ** 2))
    C = np.linalg.pinv(J.T @ J)
    std_u = np.sqrt(np.clip(np.diag(C), 0, None)) * math.sqrt(max(1.0, chi2 / dof))
    std_u = np.minimum(std_u, 1.0)                            # never claim less than the prior knows
    if chi2 / dof > MAX_CHI2_DOF:
        # the fit did not reach the right basin: submit the public design with the prior uncertainty instead
        log("fit failed (chi2/dof %.1f): falling back to the public design" % (chi2 / dof))
        u = np.zeros(NP)
        std_u = np.ones(NP)
    theta = base + prior * u
    estimates, ident = {}, {}
    for (el, k), v, s, p in zip(keys, theta, (std_u * prior)[:-1], prior[:-1]):
        estimates.setdefault(el, {})[k] = [float(v), float(s)]
        ratio = s / p
        ident["%s.%s" % (el, k)] = "well" if ratio < 0.1 else "coarse" if ratio < 0.5 else "not"
    log("fit: chi2/dof %.2f over %d observables" % (chi2 / dof, n_obs))
    return estimates, ident


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", required=True, choices=["L1", "L2", "L3"])
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--url", default="http://127.0.0.1:8790", help="column-oracle server (final runs)")
    ap.add_argument("--local", action="store_true", help="run the oracle in this process (practice)")
    ap.add_argument("--out", default=None, help="submission JSON (default <level>_<seed>.json)")
    ap.add_argument("--team", default="team name")
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT_S, help="wall clock per seed, s")
    a = ap.parse_args(argv)

    t0 = time.time()
    col = Budget(open_column(a), a.budget, a.time_limit)
    out = Path(a.out or "%s_%d.json" % (a.level, a.seed))

    def write(estimates, ident):
        sub = {"team": a.team, "level": a.level, "seed": a.seed, "acquisitions": round(col.used, 3),
               "images": col.images, "seconds": round(time.time() - t0, 1),
               "estimates": estimates, "identifiability": ident}
        out.write_text(json.dumps(sub, indent=1))

    # a fallback first (the public design with the prior uncertainty), in case the method runs out of time
    hidden, nom = col.hidden_parameters(), col.nominal()
    write({el: {k: [nominal_value(k, nom.get(el, {})), prior_sigma(k, nom.get(el, {}))] for k in ps}
           for el, ps in hidden.items()}, {"%s.%s" % (el, k): "not" for el, ps in hidden.items() for k in ps})
    estimates, ident = estimate(col, a.level)
    write(estimates, ident)
    print("%s: %d images, %.2f of %.0f full acquisitions, %.0f of %.0f s" % (out, col.images, col.used, a.budget,
                                                                            time.time() - t0, a.time_limit))


if __name__ == "__main__":
    main()
