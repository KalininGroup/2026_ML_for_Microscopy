"""LithoGuard v2 calibration: proximity-aware fitting with uncertainty quantification.

Simulation only. The estimator receives the known diagnostic dose patterns, the
measured (noisy, simulated) exposure images and a nominal prior. It never receives
the true process parameters or any evaluation layout.

What is new relative to ``calibration.py`` (v1, kept unchanged):

* Gain and backscatter (halo) fraction are solved in closed form. For a fixed
  core width, halo width and integer drift the exposure is linear in
  a = gain*(1-fraction) and b = gain*fraction, so a 2x2 bounded least-squares
  problem replaces the v1 assumption that the fraction equals its prior.
* The halo width can optionally be fitted over a small grid.
* Several diagnostic exposures (possibly of different coupon designs) can be
  fitted jointly.
* ``posterior`` draws a parametric-bootstrap ensemble of process estimates
  (refit after re-simulating noise at the estimated noise level). The spread of
  this ensemble is the calibration uncertainty used by the v2 planner, risk
  maps and the autonomous experiment policy.
* ``design_score`` ranks candidate diagnostic coupons by a D-optimal
  (log-determinant Fisher information) criterion at the current estimate, so a
  second diagnostic can be chosen to be maximally informative.
"""
from dataclasses import replace
import numpy as np
from scipy.optimize import minimize_scalar
from twinlitho import TwinLitho, shift, gaussian
from scipy.ndimage import convolve1d

CORE_BOUNDS = (0.5, 2.2)       # nm
FRACTION_BOUNDS = (0.0, 0.6)
GAIN_BOUNDS = (0.5, 1.6)
HALO_GRID = (9.0, 11.0, 13.0, 16.0, 20.0)  # nm, used only when fit_halo=True


# ----------------------------------------------------------------------------- coupons
def coupon_fiducial(size=80):
    """The v1 asymmetric fiducial coupon (identical to calibration.coupon)."""
    y, x = np.indices((size, size))
    d = np.zeros((size, size))
    d[(x >= 10) & (x < 17) & (y >= 12) & (y < 57)] = 2.7
    d[(x >= 20) & (x < 57) & (y >= 15) & (y < 22)] = 1.8
    d[((x - 56) ** 2 + (y - 51) ** 2) < 8 ** 2] = 3.5
    d[(x >= 40) & (x < 44) & (y >= 36) & (y < 62)] = 3.0
    return d


def coupon_proximity(size=80):
    """Proximity-sensitive coupon: a dense pad next to isolated fine lines.
    The pad's long-range backscatter tail raises exposure near the isolated
    lines, which makes halo fraction distinguishable from gain.  An L-shaped
    marker keeps translation identifiable."""
    y, x = np.indices((size, size))
    d = np.zeros((size, size))
    d[(x >= 8) & (x < 34) & (y >= 8) & (y < 50)] = 2.0          # dense pad
    for k, x0 in enumerate((40, 48, 58, 70)):                    # isolated lines, growing gaps
        d[(x >= x0) & (x < x0 + 2) & (y >= 12) & (y < 46)] = 3.2
    d[(x >= 10) & (x < 40) & (y >= 60) & (y < 64)] = 3.0          # L marker, horizontal
    d[(x >= 10) & (x < 14) & (y >= 60) & (y < 74)] = 3.0          # L marker, vertical
    d[((x - 62) ** 2 + (y - 64) ** 2) < 5 ** 2] = 3.6             # isolated dot
    return d


COUPONS = {"fiducial": coupon_fiducial, "proximity": coupon_proximity}


# ----------------------------------------------------------------------------- model pieces
def _sep(a, k):
    return convolve1d(convolve1d(a, k, axis=0, mode="constant"), k, axis=1, mode="constant")


class _BlurCache:
    """Caches core- and halo-only blurs of each diagnostic dose."""

    def __init__(self, doses, pitch):
        self.doses, self.pitch, self._c, self._h = doses, pitch, {}, {}

    def core(self, i, sigma_nm):
        key = (i, round(float(sigma_nm), 6))
        if key not in self._c:
            self._c[key] = _sep(self.doses[i], gaussian(sigma_nm / self.pitch))
        return self._c[key]

    def halo(self, i, sigma_nm):
        key = (i, round(float(sigma_nm), 6))
        if key not in self._h:
            self._h[key] = _sep(self.doses[i], gaussian(sigma_nm / self.pitch))
        return self._h[key]


def _solve_ab(C, H, Y):
    """Bounded least squares for Y ~ a*C + b*H with gain=a+b, fraction=b/(a+b) in bounds."""
    cc, hh, ch = np.vdot(C, C), np.vdot(H, H), np.vdot(C, H)
    cy, hy = np.vdot(C, Y), np.vdot(H, Y)
    det = cc * hh - ch * ch

    def sse(a, b):
        return float(np.vdot(Y, Y) - 2 * (a * cy + b * hy) + a * a * cc + 2 * a * b * ch + b * b * hh)

    cand = []
    if det > 1e-12 * cc * hh:
        a, b = (hh * cy - ch * hy) / det, (cc * hy - ch * cy) / det
        g = a + b
        if g > 0:
            f = b / g
            if FRACTION_BOUNDS[0] <= f <= FRACTION_BOUNDS[1] and GAIN_BOUNDS[0] <= g <= GAIN_BOUNDS[1]:
                return g, f, sse(a, b)
    # Constrained: scan the boundary in fraction, closed-form gain for each.
    for f in np.linspace(*FRACTION_BOUNDS, 61):
        M = (1 - f) * C + f * H
        mm = np.vdot(M, M)
        g = float(np.clip(np.vdot(M, Y) / max(mm, 1e-12), *GAIN_BOUNDS))
        cand.append((sse(g * (1 - f), g * f), g, f))
    s, g, f = min(cand)
    return g, f, s


def _sse_at(cache, observed, dx, dy, core, halo):
    """Joint fit over all diagnostics with shared (dx, dy, core, halo, gain, fraction)."""
    C = np.concatenate([shift(cache.core(i, core), dx, dy).ravel() for i in range(len(observed))])
    H = np.concatenate([shift(cache.halo(i, halo), dx, dy).ravel() for i in range(len(observed))])
    Y = np.concatenate([o.ravel() for o in observed])
    g, f, s = _solve_ab(C, H, Y)
    return s, g, f


def calibrate_v2(doses, observed, prior, radius=4, fit_halo=False, top=3):
    """Fit drift, gain, core width, halo fraction (and optionally halo width).

    doses, observed: single arrays or lists of arrays (joint fit).
    Returns (Process estimate, info dict). info contains per-pixel RMSE, the
    estimated noise sigma, and the profile SSE of the best competing drifts."""
    if isinstance(doses, np.ndarray):
        doses, observed = [doses], [observed]
    doses = [np.asarray(d, float) for d in doses]
    observed = [np.asarray(o, float) for o in observed]
    cache = _BlurCache(doses, prior.pitch)
    halos = HALO_GRID if fit_halo else (prior.halo,)

    # 1) coarse drift registration at the prior widths, gain/fraction free
    coarse = []
    for dx in range(prior.dx - radius, prior.dx + radius + 1):
        for dy in range(prior.dy - radius, prior.dy + radius + 1):
            coarse.append((_sse_at(cache, observed, dx, dy, prior.core, prior.halo)[0], dx, dy))
    coarse.sort()

    # 2) refine core (bounded scalar) for each halo width and top drift candidates
    best, profile = None, []
    for _, dx, dy in coarse[:top]:
        best_here = None
        for halo in halos:
            res = minimize_scalar(lambda c: _sse_at(cache, observed, dx, dy, c, halo)[0],
                                  bounds=CORE_BOUNDS, method="bounded", options={"xatol": 1e-3})
            s, g, f = _sse_at(cache, observed, dx, dy, float(res.x), halo)
            cand = (s, dx, dy, float(res.x), halo, g, f)
            if best_here is None or cand < best_here:
                best_here = cand
        profile.append(best_here)
        if best is None or best_here < best:
            best = best_here
    s, dx, dy, core, halo, g, f = best
    n = sum(o.size for o in observed)
    n_par = 4 + (1 if fit_halo else 0) + 2
    est = replace(prior, dx=int(dx), dy=int(dy), core=core, halo=halo, gain=float(g), fraction=float(f))
    sigma = float(np.sqrt(s / max(n - n_par, 1)))
    competing = sorted(p[0] for p in profile)
    # Likelihood-ratio gap between best and runner-up drift, in units of sigma^2.
    gap = float((competing[1] - competing[0]) / sigma ** 2) if len(competing) > 1 and sigma > 0 else float("inf")
    info = dict(rmse=float(np.sqrt(s / n)), noise_sigma=sigma, n_pixels=n,
                drift_delta_chi2=gap, fit_halo=bool(fit_halo))
    return est, info


def predicted(doses, est):
    t = TwinLitho(est)
    if isinstance(doses, np.ndarray):
        return t.forward(doses)
    return [t.forward(d) for d in doses]


# ----------------------------------------------------------------------------- uncertainty
PARAMS = ("dx", "dy", "gain", "core", "fraction", "halo")


def posterior(doses, observed, prior, n=16, seed=0, fit_halo=False, estimate=None, info=None):
    """Parametric-bootstrap ensemble of process estimates.

    Each member refits data re-simulated from the point estimate with Gaussian
    noise at the estimated noise level. This approximates the sampling
    distribution of the estimator (a frequentist uncertainty), assuming the
    model family and noise model are correct. Returns (samples, summary)."""
    if isinstance(doses, np.ndarray):
        doses, observed = [doses], [observed]
    if estimate is None:
        estimate, info = calibrate_v2(doses, observed, prior, fit_halo=fit_halo)
    rng = np.random.default_rng(seed)
    base = predicted(doses, estimate)
    samples = []
    for _ in range(n):
        synth = [b + rng.normal(0, info["noise_sigma"], b.shape) for b in base]
        samples.append(calibrate_v2(doses, synth, prior, fit_halo=fit_halo)[0])
    return samples, summarize(samples, estimate)


def summarize(samples, estimate):
    out = {}
    for k in PARAMS:
        v = np.array([getattr(s, k) for s in samples], float)
        out[k] = dict(estimate=float(getattr(estimate, k)), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                      p05=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)))
    drifts = [(s.dx, s.dy) for s in samples]
    mode = (estimate.dx, estimate.dy)
    out["drift_agreement"] = float(np.mean([d == mode for d in drifts]))
    return out


def ensemble_scenarios(estimate, samples, k=6, nominal_weight=0.4):
    """Planner scenario set: point estimate plus up to k distinct bootstrap members,
    remaining weight shared equally. Returns list of (TwinLitho, weight)."""
    uniq, seen = [], set()
    for s in samples:
        key = (s.dx, s.dy, round(s.gain, 3), round(s.core, 3), round(s.fraction, 3), s.halo)
        if key not in seen:
            seen.add(key)
            uniq.append(s)
    # Choose members spread across the ensemble: sort by predicted dose response
    # (gain * core-dominant sharpness) and take evenly spaced ones.
    uniq.sort(key=lambda s: (s.gain * (1 - s.fraction), s.core))
    if len(uniq) > k:
        idx = np.linspace(0, len(uniq) - 1, k).round().astype(int)
        uniq = [uniq[i] for i in idx]
    if not uniq:
        return [(TwinLitho(estimate), 1.0)]
    w = (1 - nominal_weight) / len(uniq)
    return [(TwinLitho(estimate), nominal_weight)] + [(TwinLitho(s), w) for s in uniq]


def risk_map(dose, samples):
    """Posterior predictive probability that each pixel develops (exposure >= 1),
    averaged over the bootstrap ensemble. Pixels with values between 0 and 1 are
    those whose developed state is sensitive to calibration uncertainty."""
    return np.mean([TwinLitho(s).forward(dose) >= 1 for s in samples], axis=0)


def expected_iou(dose, target, samples, pitch=0.5):
    """Expected IoU of a candidate dose under the calibration ensemble.
    Uses only estimated quantities; never the true process."""
    from twinlitho import metrics
    v = [metrics(TwinLitho(s).forward(dose) >= 1, target, pitch)["IoU"] for s in samples]
    return float(np.mean(v)), float(np.min(v))


# ----------------------------------------------------------------------------- design
def _jacobian(dose, est, eps=None):
    """Finite-difference Jacobian of the exposure w.r.t. (gain, core, fraction)."""
    eps = eps or dict(gain=0.01, core=0.02, fraction=0.01)
    base = TwinLitho(est).forward(dose).ravel()
    cols = []
    for k, e in eps.items():
        cols.append((TwinLitho(replace(est, **{k: getattr(est, k) + e})).forward(dose).ravel() - base) / e)
    return np.stack(cols, 1)


def design_score(candidate_dose, est, previous_doses=(), noise_sigma=0.05):
    """D-optimal score: log det of the Fisher information for (gain, core, fraction)
    accumulated over previous diagnostics plus the candidate. Higher is better."""
    F = np.eye(3) * 1e-6
    for d in list(previous_doses) + [candidate_dose]:
        J = _jacobian(d, est)
        F = F + J.T @ J / noise_sigma ** 2
    return float(np.linalg.slogdet(F)[1])


# ----------------------------------------------------------------------------- sub-pixel twin
class SubpixelTwin(TwinLitho):
    """TwinLitho with fractional drift, modelled as bilinear interpolation of the
    four neighbouring integer shifts. Still linear in dose with an exact adjoint,
    so it plugs into the v1 planner unchanged. process.dx/dy hold the integer
    part; fx, fy in [-0.5, 0.5] the fractional part."""

    def __init__(self, process, fx=0.0, fy=0.0):
        super().__init__(process)
        self.fx, self.fy = float(fx), float(fy)
        sx, sy = int(np.sign(self.fx) or 1), int(np.sign(self.fy) or 1)
        ax, ay = abs(self.fx), abs(self.fy)
        self.terms = [(w, ox, oy) for w, ox, oy in
                      [((1 - ax) * (1 - ay), 0, 0), (ax * (1 - ay), sx, 0), ((1 - ax) * ay, 0, sy), (ax * ay, sx, sy)]
                      if w > 0]

    @property
    def drift(self):
        return self.process.dx + self.fx, self.process.dy + self.fy

    def forward(self, dose):
        p = self.process
        b = self.blur(np.asarray(dose, dtype=float))
        return p.gain * sum(w * shift(b, p.dx + ox, p.dy + oy) for w, ox, oy in self.terms)

    def adjoint(self, signal):
        p = self.process
        s = np.asarray(signal, dtype=float)
        return p.gain * self.blur(sum(w * shift(s, -(p.dx + ox), -(p.dy + oy)) for w, ox, oy in self.terms))


def make_twin(est):
    """Accepts a Process or (Process, fx, fy)."""
    if isinstance(est, tuple):
        return SubpixelTwin(*est)
    return TwinLitho(est)


def noise_sigma_modelfree(observed):
    """Model-free noise estimate from the 2-D second difference (robust MAD).
    The exposure is smooth (core blur >= ~1.7 px), so the 4-neighbour Laplacian
    of the image is dominated by white noise, whose variance it scales by 20."""
    o = np.asarray(observed, float)
    lap = 4 * o[1:-1, 1:-1] - o[:-2, 1:-1] - o[2:, 1:-1] - o[1:-1, :-2] - o[1:-1, 2:]
    mad = np.median(np.abs(lap - np.median(lap)))
    return float(1.4826 * mad / np.sqrt(20))


def _sse_subpix(cache, observed, ix, iy, fx, fy, core, halo):
    sx, sy = int(np.sign(fx) or 1), int(np.sign(fy) or 1)
    ax, ay = abs(fx), abs(fy)
    terms = [((1 - ax) * (1 - ay), 0, 0), (ax * (1 - ay), sx, 0), ((1 - ax) * ay, 0, sy), (ax * ay, sx, sy)]
    def sh(a):
        return sum(w * shift(a, ix + ox, iy + oy) for w, ox, oy in terms if w > 0)
    C = np.concatenate([sh(cache.core(i, core)).ravel() for i in range(len(observed))])
    H = np.concatenate([sh(cache.halo(i, halo)).ravel() for i in range(len(observed))])
    Y = np.concatenate([o.ravel() for o in observed])
    return _solve_ab(C, H, Y)


def calibrate_subpixel(doses, observed, prior, radius=4, fit_halo=False):
    """calibrate_v2 followed by joint refinement of fractional drift and core width.
    Returns ((Process, fx, fy), info). info adds the model-free noise estimate and
    the misfit ratio = fitted residual sigma / model-free sigma (>1 suggests the
    model family cannot explain the data, i.e. calibration uncertainty is
    underestimated by the bootstrap)."""
    from scipy.optimize import minimize
    if isinstance(doses, np.ndarray):
        doses, observed = [doses], [observed]
    est, info = calibrate_v2(doses, observed, prior, radius=radius, fit_halo=fit_halo)
    cache = _BlurCache([np.asarray(d, float) for d in doses], prior.pitch)
    obs = [np.asarray(o, float) for o in observed]
    ix, iy, halo = est.dx, est.dy, est.halo

    def f(v):
        return _sse_subpix(cache, obs, ix, iy, v[0], v[1], v[2], halo)[2]
    best = None
    for x0 in ((0., 0.), (.3, .3), (-.3, .3), (.3, -.3), (-.3, -.3)):
        r = minimize(f, [x0[0], x0[1], est.core], method="L-BFGS-B",
                     bounds=[(-.5, .5), (-.5, .5), CORE_BOUNDS], options=dict(maxiter=60))
        if best is None or r.fun < best.fun:
            best = r
    fx, fy, core = map(float, best.x)
    g, frac, s = _sse_subpix(cache, obs, ix, iy, fx, fy, core, halo)
    n = info["n_pixels"]
    sigma_fit = float(np.sqrt(s / max(n - 9, 1)))
    sigma_mf = float(np.sqrt(np.mean([noise_sigma_modelfree(o) ** 2 for o in obs])))
    p = replace(est, core=core, gain=float(g), fraction=float(frac))
    info = dict(info, rmse=float(np.sqrt(s / n)), noise_sigma=sigma_fit, noise_sigma_modelfree=sigma_mf,
                misfit_ratio=sigma_fit / max(sigma_mf, 1e-9), fx=fx, fy=fy)
    return (p, fx, fy), info


def posterior_subpixel(doses, observed, prior, n=8, seed=0, estimate=None, info=None, inflate=True):
    """Parametric bootstrap for the sub-pixel model. If inflate=True and the misfit
    ratio exceeds 1, the re-simulated noise is scaled by the fitted residual sigma
    (which absorbs model discrepancy) - a simple discrepancy-inflated posterior.
    Otherwise the model-free noise sigma is used."""
    if isinstance(doses, np.ndarray):
        doses, observed = [doses], [observed]
    if estimate is None:
        estimate, info = calibrate_subpixel(doses, observed, prior)
    sigma = info["noise_sigma"] if inflate else min(info["noise_sigma"], info["noise_sigma_modelfree"])
    if inflate and info["misfit_ratio"] > 1:
        sigma = sigma * info["misfit_ratio"]  # discrepancy inflation: sigma_fit^2 / sigma_mf
    rng = np.random.default_rng(seed)
    twin = make_twin(estimate)
    base = [twin.forward(d) for d in doses]
    samples = []
    for _ in range(n):
        synth = [b + rng.normal(0, sigma, b.shape) for b in base]
        samples.append(calibrate_subpixel(doses, synth, prior)[0])
    return samples, summarize_subpixel(samples, estimate)


def summarize_subpixel(samples, estimate):
    def val(e, k):
        p, fx, fy = e
        return {"dx": p.dx + fx, "dy": p.dy + fy}.get(k, getattr(p, k, None))
    out = {}
    for k in ("dx", "dy", "gain", "core", "fraction"):
        v = np.array([val(s, k) for s in samples], float)
        out[k] = dict(estimate=float(val(estimate, k)), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                      p05=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)))
    return out


def ensemble_from_samples(estimate, samples, nominal_weight=0.4):
    """(twin, weight) list for lithoguard.optimize(models=...)."""
    if not samples:
        return [(make_twin(estimate), 1.0)]
    w = (1 - nominal_weight) / len(samples)
    return [(make_twin(estimate), nominal_weight)] + [(make_twin(s), w) for s in samples]


def risk_map_twins(dose, twins):
    """Fraction of ensemble members predicting development (exposure >= 1)."""
    return np.mean([t.forward(dose) >= 1 for t in twins], axis=0)


def expected_iou_twins(dose, target, twins, pitch=0.5):
    from twinlitho import metrics
    v = [metrics(t.forward(dose) >= 1, target, pitch)["IoU"] for t in twins]
    return float(np.mean(v)), float(np.min(v))
