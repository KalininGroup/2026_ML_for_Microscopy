"""Challenge 2.4, level L1: fit a ray model of the projection system to beam centroids and beam sizes.

The forward model is the public nominal column (emtwin ray tracing, the organisers NominalModel helper) with the
18 hidden parameters as free values. Observables per acquisition (specimen out): beam centroid (x, y) and rms
beam radius on the camera. The known beam deflectors above the specimen give known probes of the hidden system.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

def _kit():
    """The organisers' kit: $MLM3_KIT, or the first folder above this file that holds mlm3/, or an installed mlm3."""
    here = os.path.dirname(os.path.abspath(__file__))
    for d in [os.environ.get("MLM3_KIT")] + [os.path.join(here, *[".."] * k) for k in range(1, 6)]:
        if d and os.path.isdir(os.path.join(d, "mlm3", "column_oracle")):
            return os.path.abspath(d)


if _kit():
    sys.path.insert(0, _kit())

SIG_C = 1.5e-6        # centroid: error of the model, m (measured on the development columns)
SIG_LOGR = 0.002      # rms radius: relative error of the model, same
SIG_R_ABS = 8e-6      # rms radius: absolute error, m (pixels and aberrations dominate small beams)
CAM_HALF = 4096 * 14e-6 / 2
PIXEL = 4 * 14e-6      # image pixel at binning 4, m


# ----------------------------------------------------------------------------- image features
def features(img, px):
    """Centroid (m), rms radius (m), fraction of counts on the border rows/columns."""
    img = np.asarray(img, float)
    n = img.shape[0]
    c = (np.arange(n) + 0.5 - n / 2) * px
    w = img.sum()
    px_x, px_y = img.sum(0), img.sum(1)
    cx, cy = (px_x * c).sum() / w, -(px_y * c).sum() / w
    sxx = (px_x * (c - cx) ** 2).sum() / w - px ** 2 / 12
    syy = (px_y * (-c - cy) ** 2).sum() / w - px ** 2 / 12
    edge = (img[0].sum() + img[-1].sum() + img[:, 0].sum() + img[:, -1].sum()) / w
    return np.array([cx, cy, np.sqrt(max((sxx + syy) / 2, 1e-30))]), edge, w


def acquire(col, setting, binning=4):
    """Apply one setting through the public API and return (features, ok)."""
    col.reset()
    col.set_specimen(False)
    for n, v in setting["lens"].items():
        col.set_lens(n, v)
    for n, v in setting["deflector"].items():
        col.set_deflector(n, *v)
    s = col.acquire(exposure_s=0.01, binning=binning)
    if s["image"].sum() == 0:                      # the beam missed the camera completely
        return np.full(3, np.nan), False, 1e6
    f, edge, w = features(s["image"], s["pixel_size_m"])
    ok = edge < 1e-5 and w > 0.995 * s["electrons"]
    img = s["image"]
    # the oracle draws 1e6 rays, or 8192 when its transfer map is not accurate enough: then each ray is worth
    # thousands of counts and the smallest non-zero pixel shows it
    nray = 8192.0 if img[img > 0].min() > 0.3 * s["electrons"] / 8192 else 1e6
    return np.array([f[0], f[1], np.log(f[2])]), ok, nray


# ----------------------------------------------------------------------------- forward model
def _disc_quadrature(rings=3, spokes=8):
    """Aperture points and weights: the centre ray (weight 0, the reference of the source rays), then Gauss-Legendre
    rings in r^2 with equal spokes. Exact for the mean square radius of a beam with third-order aberrations."""
    q, w = np.polynomial.legendre.leggauss(rings)
    pts, wts = [(0.0, 0.0)], [0.0]
    for k in range(rings):
        r = np.sqrt((q[k] + 1) / 2)
        t = (np.arange(spokes) + 0.5 * k) * 2 * np.pi / spokes + 0.1
        pts += list(zip(r * np.cos(t), r * np.sin(t)))
        wts += [w[k] / 2 / spokes] * spokes
    return np.array(pts), np.array(wts)


class Forward:
    def __init__(self, level="L1"):
        from mlm3.column_oracle.identifiability import NominalModel
        from mlm3.column_oracle.score import prior_sigma
        from emtwin.RaySim import Rays
        self.Rays = Rays
        self.m = NominalModel(level)
        self.keys = sorted(self.m.base)
        self.x0 = np.array([self.m.base[k] for k in self.keys])
        self.prior = np.array([prior_sigma(k[1], self.m.public_nominal[k[0]]) for k in self.keys])
        self.U, self.W = _disc_quadrature()
        self.z_cam = self.m.scope.detector("bm_ceta").z
        self._src = {}

    def set_params(self, x):
        self.m.set_params({k: float(v) for k, v in zip(self.keys, x)})

    def predict(self, setting):
        """[cx, cy, log r] of the beam on the camera for one command setting (specimen out)."""
        m = self.m
        m.reset()
        for n, v in setting["lens"].items():
            m.set_lens(n, v)
        for n, v in setting["deflector"].items():
            m.set_deflector(n, *v)
        m._apply_commands()
        sc, rs = m.scope, m.rs
        src, ap = sc.source, sc.element("c2_aperture")
        key = (m.lens["c1_lens"], m.lens["c2_lens"], m.deflector["gun_deflector"])
        if key not in self._src:
            self._src[key] = rs._paraxial_map(src.z, ap.z)
        M, ref = self._src[key]
        sig_s = src.virtual_source_size / 2.3548
        nu = len(self.U)
        S = np.zeros((nu + 2, 2))
        S[nu, 0] = S[nu + 1, 1] = sig_s
        U = np.vstack([self.U, np.zeros((2, 2))])
        T = np.linalg.solve(M[:2, 2:], (U * ap.params["diameter"] / 2 + ap.center[:2] - ref[:2] - S @ M[:2, :2].T).T).T
        tr = rs.trace(self.Rays(src.z, np.hstack([S, T]), np.zeros(nu + 2), np.ones(nu + 2), U),
                      planes=[(self.z_cam, "cam")], apertures=False)
        c, _ = tr.at("cam")
        c = c[:, :2]
        if not np.all(np.isfinite(c)):
            return np.full(3, np.nan)
        cen = self.W @ c[:nu]
        r2 = (np.sum(self.W @ (c[:nu] - cen) ** 2) + np.sum((c[nu:] - c[0]) ** 2)) / 2
        return np.array([cen[0], cen[1], 0.5 * np.log(r2)])

    def predict_all(self, x, design):
        self.set_params(x)
        return np.array([self.predict(s) for s in design])


_F = None


def _work(args):
    global _F
    if _F is None:
        _F = Forward()
    x, design = args
    return _F.predict_all(np.asarray(x), design)


class ParallelModel:
    """Forward model evaluated in worker processes (one Forward each)."""

    def __init__(self, procs=4):
        self.pool = Pool(procs)
        self.procs = procs
        f = Forward()
        self.keys, self.x0, self.prior = f.keys, f.x0, f.prior
        self.step = self.prior * 0.005

    def predict(self, x, design):
        chunks = [design[i::self.procs] for i in range(self.procs)]
        out = self.pool.map(_work, [(x, c) for c in chunks if c])
        y = np.empty((len(design), 3))
        for i, o in enumerate(out):
            y[i::self.procs] = o
        return y

    def jacobian(self, x, design, f0=None):
        """d(observables)/d(parameter in prior sigmas), shape (n, 3, p): central differences, or forward
        differences from f0 = predict(x, design) when it is given (half the cost, used inside the fit)."""
        if f0 is not None:
            jobs = []
            for j in range(len(x)):
                xx = np.array(x, float)
                xx[j] += self.step[j]
                jobs.append((xx, design))
            out = self.pool.map(_work, jobs, chunksize=1)
            return np.stack([(o - f0) / (self.step[j] / self.prior[j]) for j, o in enumerate(out)], -1)
        jobs = []
        for j in range(len(x)):
            for s in (1, -1):
                xx = np.array(x, float)
                xx[j] += s * self.step[j]
                jobs.append((xx, design))
        out = self.pool.map(_work, jobs, chunksize=1)
        J = np.stack([(out[2 * j] - out[2 * j + 1]) / (2 * self.step[j] / self.prior[j]) for j in range(len(x))], -1)
        return J

    def close(self):
        self.pool.close()


def sigma(logr, nray=1e6):
    """Noise (1 sigma) of [cx, cy, log r] for beams of rms radius exp(logr) drawn with nray rays; shape (n, 3)."""
    logr = np.asarray(logr, float)
    nray = np.broadcast_to(np.asarray(nray, float), logr.shape)
    s = np.sqrt(SIG_LOGR ** 2 + (SIG_R_ABS / np.exp(logr)) ** 2 + 0.5 / nray)
    c = np.hypot(SIG_C, np.exp(logr) / np.sqrt(nray))
    # a beam much smaller than a pixel lights one pixel: its centre is known only to the pixel size / sqrt(12)
    c = np.where(np.exp(logr) < PIXEL / 2, PIXEL / np.sqrt(12), c)
    return np.stack([c, c, s], 1)


# ----------------------------------------------------------------------------- experiment design
HIDDEN_LENSES = ["diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2"]
KNOWN_LENSES = ["c3_lens", "objective_lens", "mini_condenser"]
PROBES = [("beam_deflector_upper", (2.0, 8.0)), ("beam_deflector_lower", (1.0, 5.0)),
          ("image_deflector_upper", (0.5, 3.0)), ("image_deflector_lower", (0.5, 3.0))]


def candidate_pool():
    """Lens settings x probes. A probe is nothing, or one deflector excited along x or y."""
    H = HIDDEN_LENSES
    lens_sets = [{}]
    for n in H:                                    # one hidden lens from off to twice its excitation
        lens_sets += [{n: v} for v in (0.0, 0.3, 0.6, 0.8, 0.9, 1.1, 1.2, 1.5, 2.0)]
    lens_sets += [{"c3_lens": v} for v in (0.5, 0.8, 1.2)] + [{"objective_lens": v} for v in (0.9, 0.95, 1.05, 1.1)]
    lens_sets += [{"mini_condenser": v} for v in (0.5, 1.5)]
    for i, a in enumerate(H):
        for b in H[i + 1:]:                        # two hidden lenses changed together, or both off
            lens_sets += [{a: 0.85, b: 1.15}, {a: 1.15, b: 0.85}, {a: 0.0, b: 0.0}]
    lens_sets += [{n: 0.0 for n in H if n != keep} for keep in H] + [{n: 0.0 for n in H}]
    pool = []
    for ls in lens_sets:
        pool.append(dict(lens=ls, deflector={}))
        for d, amps in PROBES:
            for amp in amps:
                pool.append(dict(lens=ls, deflector={d: (amp, 0.0)}))
                pool.append(dict(lens=ls, deflector={d: (0.0, amp)}))
    return pool


def greedy_d_optimal(J, sg, n_pick, usable=None):
    """Greedy D-optimal choice (largest gain of log det of the posterior information at each step).
    J: (n, 3, p) per prior sigma, sg: (n, 3). Returns the chosen indices and the predicted posterior
    covariance in prior-sigma units."""
    n, _, p = J.shape
    Jw = J / sg[:, :, None]
    good = np.isfinite(Jw).all((1, 2))
    if usable is not None:
        good &= usable
    A = np.eye(p)
    chosen = []
    for _ in range(n_pick):
        C = np.linalg.inv(A)
        gain = np.full(n, -np.inf)
        for i in np.flatnonzero(good):
            if i not in chosen:
                gain[i] = np.linalg.slogdet(np.eye(3) + Jw[i] @ C @ Jw[i].T)[1]
        i = int(np.argmax(gain))
        chosen.append(i)
        A += Jw[i].T @ Jw[i]
    return chosen, np.linalg.inv(A)


# ----------------------------------------------------------------------------- fit
HUBER = 3.0
BOX = 2.6             # the as-built deviations are drawn inside +/-2.5 prior sigma (public rule of the challenge)


def fit(pm, design, y, ok, nray=1e6, iters=12, verbose=True, x_start=None):
    """Levenberg-Marquardt MAP fit (Gaussian prior, Huber weights). y: (n, 3) = [cx, cy, log r].
    Returns x, covariance (physical units, scaled by chi2/dof when > 1), chi2/dof, weighted residuals."""
    p = len(pm.x0)
    sg = sigma(y[:, 2], nray)
    ok = np.asarray(ok, bool)

    def resid(x):
        f = pm.predict(x, design)
        r = (y - f) / sg
        r[~np.isfinite(r)] = 30.0                  # the model loses the beam where the camera saw it
        r[~ok] = 0.0
        w = np.minimum(1.0, HUBER / np.maximum(np.abs(r), 1e-12))
        t = (x - pm.x0) / pm.prior
        cost = float((w * r ** 2).sum() + (t ** 2).sum())
        return r, w, t, cost, f

    x = pm.x0.copy() if x_start is None else np.array(x_start, float)
    r, w, t, cost, f = resid(x)
    lam = 1e-3
    for it in range(iters):
        if verbose:
            print("  iter %d  cost %.5g  lambda %.1e" % (it, cost, lam), flush=True)
        J = pm.jacobian(x, design, f)
        Jw = (J / sg[:, :, None])
        Jw[~np.isfinite(Jw)] = 0.0
        Jw[~ok] = 0.0
        Jw = (Jw * np.sqrt(w)[:, :, None]).reshape(-1, p)
        A = Jw.T @ Jw + np.eye(p)
        g = Jw.T @ (np.sqrt(w) * r).ravel() - t
        improved = False
        for _ in range(6):
            xn = x + np.linalg.solve(A + lam * np.diag(np.diag(A)), g) * pm.prior
            xn = np.clip(xn, pm.x0 - BOX * pm.prior, pm.x0 + BOX * pm.prior)
            rn, wn, tn, cn, fn = resid(xn)
            if cn < cost:
                rel = (cost - cn) / cost
                x, r, w, t, cost, f, lam, improved = xn, rn, wn, tn, cn, fn, max(lam / 10, 1e-6), True
                break
            lam *= 10
        if not improved or rel < 1e-5:
            break
    J = pm.jacobian(x, design)
    Jw = (J / sg[:, :, None])
    Jw[~np.isfinite(Jw)] = 0.0
    Jw[~ok] = 0.0
    Jw = (Jw * np.sqrt(w)[:, :, None]).reshape(-1, p)
    n_eff = 3 * int(ok.sum())
    chi2 = float((w * r ** 2).sum()) / max(1, n_eff - p)
    C = np.linalg.inv(Jw.T @ Jw + np.eye(p)) * max(1.0, chi2)
    if verbose:
        print("  final cost %.5g  chi2/dof %.3g  used %d of %d acquisitions" % (cost, chi2, ok.sum(), len(design)),
              flush=True)
    return x, C * np.outer(pm.prior, pm.prior), chi2, r, cost


def near_nominal(design, lo=0.8, hi=1.2):
    return np.array([all(lo <= v <= hi for v in s["lens"].values()) for s in design])


CHI2_OK = 3.0        # a fit with chi2/dof above this has not explained the data: keep working on it


def fit_multistart(pm, design, y, ok, nray, n_starts=3, seed=0, verbose=True, max_starts=6, more_iters=40):
    """Staged fit from several starting points (the nominal design and random draws from the prior):
    stage 1 uses only the settings with every lens within 20 % of nominal, stage 2 all settings.
    Returns the lowest-cost solution and a table of the starts."""
    rng = np.random.default_rng(seed)
    near = near_nominal(design)
    d1 = [s for s, n in zip(design, near) if n]
    nr = np.broadcast_to(np.asarray(nray, float), (len(design),))
    starts = [pm.x0] + [pm.x0 + pm.prior * np.clip(rng.normal(size=len(pm.x0)), -2, 2) for _ in range(n_starts - 1)]
    sols = []
    for k, xs in enumerate(starts):
        if verbose:
            print(" start %d: stage 1 (%d settings near nominal)" % (k, len(d1)), flush=True)
        x1 = fit(pm, d1, y[near], ok[near], nr[near], iters=8, verbose=False, x_start=xs)[0]
        if verbose:
            print(" start %d: stage 2 (all %d settings)" % (k, len(design)), flush=True)
        sols.append(fit(pm, design, y, ok, nr, iters=10, verbose=verbose, x_start=x1))
    best = int(np.argmin([s[4] for s in sols]))
    if sols[best][2] > CHI2_OK:                # no start explains the data: first iterate the best one further,
        if verbose:                            # then try new starts (decided from chi2 alone, no truth involved)
            print(" no start reached chi2/dof < %g: %d more iterations on the best one" % (CHI2_OK, more_iters), flush=True)
        sols.append(fit(pm, design, y, ok, nr, iters=more_iters, verbose=verbose, x_start=sols[best][0]))
        while min(s[2] for s in sols) > CHI2_OK and len(sols) < max_starts + 1:
            xs = pm.x0 + pm.prior * np.clip(rng.normal(size=len(pm.x0)), -2, 2)
            x1 = fit(pm, d1, y[near], ok[near], nr[near], iters=8, verbose=False, x_start=xs)[0]
            sols.append(fit(pm, design, y, ok, nr, iters=more_iters, verbose=verbose, x_start=x1))
        best = int(np.argmin([s[4] for s in sols]))
    table = [dict(start=k, cost=float(s[4]), chi2=float(s[2]),
                  max_diff_from_best_in_prior_sigma=float(np.abs((s[0] - sols[best][0]) / pm.prior).max()))
             for k, s in enumerate(sols)]
    return sols[best], table
