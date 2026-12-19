"""A - axis / nuisance fitting.  OWNER: A.  Nobody else edits this file.

Why this module is the whole game: the baseline hardcodes nu = V_g / 9.5 with no CNP offset
(cascade_hunters.baseline.DV), while the generator draws
    V_g = V_cnp + nu*dV_per_nu + c_nl*nu^2 ,   spectrum sampled at V - dE0 - gamma_tip*nu
and the generator's own docstring says random noise barely matters while the axis distortions
are what make the task hard. Recover those five numbers per item and the hard tier opens up.

Target: return an AxisFit whose .nu(gate) matches truth['nu_true'] on dev items of the
'miscalibrated' and 'mixed' profiles at level 'hard'.

Suggested order of attack (cheapest first):
  1. V_cnp alone, from the symmetry of the map about charge neutrality - the cascade is
     particle-hole mirrored by construction, so the CNP is where the map is most symmetric.
  2. dV_per_nu from the nu = +-4 band edges (the gate range is built to span nu = -4..4).
  3. dE0 from the bias symmetry at fixed nu; c_nl and gamma_tip last, they are second order.
Fit on the data alone - the nominal calibration in meta.json is the *reported* one, i.e. wrong.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import minimize

from .interfaces import AxisFit, NOMINAL_DV

NU_MAX = 4.0        # the theory cascades span nu = -4..4; clip_gate drops columns outside


# ----------------------------------------------------------------------------- landmarks
def normalise(didv):
    """Per-column unit mean, as the baseline does: removes col_jitter and the setpoint scale."""
    M = np.clip(np.asarray(didv, float), 0, None)
    return M / (M.mean(0, keepdims=True) + 1e-12)


def edge_scale(gate, v_cnp=0.0, c_nl=0.0):
    """Lever arm from the surviving gate span, which is the window where |nu| <= 4.

    make_pseudo renders with clip_gate=True, so the first and last surviving columns sit just
    inside nu = -4 and +4. The quadratic term nearly cancels between the two edges, so
    span ~ 8*dV. Accurate to about one gate step (~0.11 in nu, i.e. ~3 % of dV) - a seed, not a
    final answer, and `fit_axes` reports it with a correspondingly wide sigma.
    """
    span = float(gate[-1] - gate[0])
    return span / (2 * NU_MAX)


def prepare_map(didv, bias, gate, smooth_meV=1.5):
    """Everything in the symmetry objective that does not depend on the axis parameters.

    Hoisted out because `fit_axes` evaluates the objective ~5000 times per item and was re-smoothing
    the same unchanging array every single call. Both axes are uniform grids (bias is a linspace,
    gate a contiguous slice of one), so sample points map to fractional indices by arithmetic and
    `map_coordinates` replaces a generic interpolator's per-call searchsorted.
    """
    bias = np.asarray(bias, float); gate = np.asarray(gate, float)
    M = normalise(didv)
    if smooth_meV:
        M = gaussian_filter1d(M, smooth_meV / abs(bias[1] - bias[0]), axis=0)
    return dict(M=M, b0=bias[0], db=bias[1] - bias[0], g0=gate[0],
                dg=(gate[-1] - gate[0]) / (len(gate) - 1), bias=bias, gate=gate)


def _sample(prep, w, gate):
    """Bilinear sample of the prepared map at (energy, gate) in physical units; NaN outside."""
    idx = np.stack([(w - prep["b0"]) / prep["db"], (gate - prep["g0"]) / prep["dg"]])
    return map_coordinates(prep["M"], idx, order=1, mode="constant", cval=np.nan, prefilter=False)


def symmetry_residual(prep, axes, nu_lim=3.5, w_lim=55.0, n_nu=81, n_w=101):
    """RMS mismatch between D(w, nu) and D(-w, -nu) under a candidate axis fit.

    The cascades are built by particle-hole mirroring, A(w, -nu) = A(-w, nu), so the measured map
    has an exact symmetry about (nu = 0, w = 0) once the axes are right. This is a *global*
    objective over the whole map rather than a single edge, which is why it localises sharply.

    It is blind to `dv_per_nu`: negating nu commutes with scaling it, so the lever arm cancels out
    of the symmetry entirely and must come from `edge_scale` or from the template match. It does
    constrain `c_nl` (curvature breaks the oddness), `de0` (even in nu) and `gamma_tip` (odd).
    """
    gate = prep["gate"]
    nu = axes.nu(gate)
    lim = min(nu_lim, abs(nu[0]), abs(nu[-1]) ) * 0.98
    g = np.linspace(-lim, lim, n_nu)
    w = np.linspace(-w_lim, w_lim, n_w)
    W, N = np.meshgrid(w, g, indexing="ij")
    gate_of = lambda n: axes.v_cnp + n * axes.dv_per_nu + axes.c_nl * n ** 2
    A = _sample(prep, W + axes.de0 + axes.gamma_tip * N, gate_of(N))
    B = _sample(prep, -W + axes.de0 - axes.gamma_tip * N, gate_of(-N))
    m = np.isfinite(A) & np.isfinite(B)
    if m.sum() < 0.2 * A.size:
        return np.inf
    return float(np.sqrt(np.mean((A[m] - B[m]) ** 2)))


def fit_axes(pe, restarts=5, matcher=None) -> AxisFit:
    """pe: dict(bias, gate, didv, current) -> AxisFit with per-field sigma.

    Two stages, following the structure of the problem rather than a parameter list:
      1. the lever arm from the clipped gate span (`edge_scale`) - the one term the symmetry
         cannot see;
      2. (v_cnp, c_nl, de0, gamma_tip) by minimising `symmetry_residual`, which uses the whole
         map at once.

    `dv_per_nu` carries by far the widest sigma, because stage 1 is only good to a gate step.
    Downstream that is a feature: C scans the lever arm against the 86 templates, which is the
    one axis parameter the template match can resolve better than we can.
    """
    bias, gate, didv = pe["bias"], pe["gate"], pe["didv"]
    prep = prepare_map(didv, bias, gate)          # hoisted: identical for every objective call
    mid = 0.5 * (gate[0] + gate[-1])          # the span is centred on the CNP, so this is a seed
    dv, x = edge_scale(gate), np.array([mid, 0.0, 0.0, 0.0])
    scores, fun = None, np.inf

    for sweep in range(2):                    # symmetry <-> lever arm; c_nl and nu(gate) both need dv
        def obj(z):
            v_cnp, c_nl, de0, gamma = z
            if abs(c_nl) > 0.4 or abs(de0) > 4.0 or abs(gamma) > 3.0:
                return np.inf
            return symmetry_residual(prep, AxisFit(v_cnp, dv, c_nl, de0, gamma))

        best = None
        seeds = [x] + [np.array([mid + d, 0.0, 0.0, 0.0]) for d in (-1.5, 1.5, -0.5, 0.5)]
        for x0 in seeds[:max(1, restarts)]:
            r = minimize(obj, x0, method="Nelder-Mead",
                         options=dict(xatol=5e-4, fatol=1e-8, maxiter=2500, maxfev=2500))
            r = minimize(obj, r.x, method="Nelder-Mead",       # restart the simplex from its own answer
                         options=dict(xatol=2e-4, fatol=1e-9, maxiter=1500))
            if best is None or r.fun < best.fun:
                best = r
        x, fun = best.x, float(best.fun)
        axes = AxisFit(float(x[0]), float(dv), float(x[1]), float(x[2]), float(x[3]))
        if matcher is False:
            break
        axes, scores = refine_scale(pe, axes, matcher=matcher)
        dv = axes.dv_per_nu
        x = np.array([axes.v_cnp, axes.c_nl, axes.de0, axes.gamma_tip])

    return AxisFit(float(x[0]), float(dv), float(x[1]), float(x[2]), float(x[3]),
                   sigma=dict(v_cnp=0.10, dv_per_nu=0.12, c_nl=0.02, de0=0.25, gamma_tip=0.3,
                              residual=fun, posterior=scores))


def refine_scale(pe, axes, matcher=None, nu_margin=0.5):
    """Resolve the lever arm against the templates. Returns (AxisFit, {cascade: correlation}).

    `edge_scale` cannot be fixed in isolation: the cascades do NOT all span nu = +-4. Across the
    86 grid points nu_max is 3.70 (x1), 3.80 (x13), 3.90 (x32), 4.00 (x40), so assuming 4.0
    under-reads dV by up to 7.5 % - which is the whole of the -0.25 V bias measured on the seed.
    There is no way to know a cascade's nu_max without knowing the cascade.

    So let every template imply its own lever arm: dV_c = (span + step) / (2 * nu_max_c), with the
    one-gate-step correction because clip_gate keeps the columns just *inside* the range. Only four
    distinct nu_max values exist, so this costs four renders of the gate axis, not a scan.
    """
    from cascade_hunters.baseline import Baseline, DV as _DV
    B = Baseline() if matcher is None else matcher
    gate = np.asarray(pe["gate"], float)
    step = float(np.median(np.diff(gate)))
    span = float(gate[-1] - gate[0]) + step

    import cascade_hunters as ch
    by_numax = {}
    for r in ch.theory_index():
        by_numax.setdefault(round(float(r["nu_max"]), 2), []).append(r["name"])

    best, scores = None, {}
    for nu_max, names in by_numax.items():
        dv = span / (2 * nu_max)
        trial = AxisFit(axes.v_cnp, dv, axes.c_nl * (dv / axes.dv_per_nu) ** 2,
                        axes.de0, axes.gamma_tip)
        nu = trial.nu(gate)
        sc = B.scores(pe["didv"], _DV * nu)
        for n in names:
            scores[n] = sc[n]
            if best is None or sc[n] > best[0]:
                best = (sc[n], n, trial)
    return best[2], scores


def baseline_axes(pe) -> AxisFit:
    """The null: what the baseline assumes. Use as the control in every A/B comparison."""
    return AxisFit(v_cnp=0.0, dv_per_nu=NOMINAL_DV)


# ----------------------------------------------------------------------------- applying a fit
APPLY_BIAS_AXIS = False     # gated OFF by measurement; see D-025. Do not flip without a paired study.


def apply_axes(pe, axes, bias_axis=None):
    """Apply an AxisFit to a map. Returns (didv, gate_rescaled) ready for the matcher.

    `gate_rescaled = 9.5 * axes.nu(gate)` makes any matcher that assumes nu = V_g/9.5 see the
    corrected filling, so this works with the organisers' baseline unmodified.

    The bias-axis correction (de0, gamma_tip) is OFF by default. It is not that the bias axis does
    not matter - with *true* axes it is worth +0.12 near-hit (oracle_gate 0.87 -> oracle_full 0.99,
    paired n=100). It is that our gamma_tip estimate is too poor to apply: median |error| 1.3 meV
    per unit filling is ~5 meV of spurious shift at the map edges, and applying it costs -0.25
    (fit_gate 0.89 -> fit_full 0.64). A correction only ships when applying the *noisy* estimate
    beats applying nothing.
    """
    from cascade_hunters.baseline import DV as _DV
    use_bias = APPLY_BIAS_AXIS if bias_axis is None else bias_axis
    nu = axes.nu(pe["gate"])
    didv = pe["didv"]
    if use_bias:
        bias = np.asarray(pe["bias"], float)
        didv = np.stack([np.interp(bias + axes.de0 + axes.gamma_tip * n, bias, didv[:, j])
                         for j, n in enumerate(nu)], axis=1)
    return didv, _DV * nu


GAMMA_GRID = np.linspace(-2.5, 2.5, 11)      # meV per unit filling; covers the hard-level prior


def match_profiled(pe, axes, matcher=None, gammas=GAMMA_GRID):
    """Match against the templates while PROFILING over `gamma_tip` instead of estimating it.

    `gamma_tip` is the one axis parameter the symmetry objective barely constrains: its fitted
    residual is heavy-tailed (median 1.38, p90 3.25) and applying it costs -0.25 (D-029). The fix is
    not a better estimator - it is to stop point-estimating a weakly-identified nuisance at all.
    For each candidate value we re-render the bias axis and score every template, then take each
    template's best score over the grid. That is a profile likelihood over the nuisance.

    Measured, paired n=100 hard/miscalibrated: 0.890 (gate only) -> 0.990, which is exactly the
    oracle-with-true-axes ceiling (+0.100 +- 0.065). Averaging over the grid instead of maximising
    gives only 0.920 - the correlation statistic is not a proper likelihood, so averaging dilutes.

    This is the published practice for exactly this situation; see docs/prior_art.md item 3 and the
    RIXS result on conditioning on a nuisance and marginalising rather than fixing it to a point.
    """
    from cascade_hunters.baseline import Baseline
    B = Baseline() if matcher is None else matcher
    best = None
    for gm in gammas:
        trial = AxisFit(axes.v_cnp, axes.dv_per_nu, axes.c_nl, axes.de0, float(gm))
        didv, gate = apply_axes(pe, trial, bias_axis=True)
        sc = B.scores(didv, gate)
        if best is None:
            best = dict(sc)
        else:
            for k, v in sc.items():
                if v > best[k]:
                    best[k] = v
    name = max(best, key=best.get)
    return name, best


SELECT_MARGIN = 0.0225      # D-033: calibrated on seed 7701 by scripts/calibrate_margin.py


def match_best(pe, axes, matcher=None, gammas=GAMMA_GRID, margin=SELECT_MARGIN):
    """Match under BOTH the nominal axes and the fitted axes; take fitted only if it wins by `margin`.

    The fit is not free on items that need no correction: on the `noisy-tip` profile, which carries
    no axis distortion at all, applying the fitted gate map cost 1.00 -> 0.88 (D-032). The fit
    invents a correction where the truth is the nominal calibration.

    So select between them using the statistic the matcher already optimises - the best template
    correlation - rather than trusting the fit unconditionally. Returns (name, scores, used), where
    `used` is "nominal" or "fitted".

    The fitted arm searches more freedom (per-template lever arm, 11-point gamma_tip profile), so
    its best score is biased upward even when nominal is the truth. A bare tie-break let it win
    marginally and wrongly on (easy, noisy-tip), -2 items (D-032). `margin` is the complexity
    penalty: the midpoint of the plateau 0.000..0.045 that cost no cell anything on a self-minted
    300-item bank (lab log entry 15, D-033). margin=0 reproduces the D-032 selector.
    """
    from cascade_hunters.baseline import Baseline
    B = Baseline() if matcher is None else matcher
    didv, gate = apply_axes(pe, AxisFit(), bias_axis=False)       # nominal: nu = V_g / 9.5
    nominal = B.scores(didv, gate)
    name_f, fitted = match_profiled(pe, axes, matcher=B, gammas=gammas)
    name_n = max(nominal, key=nominal.get)
    if fitted[name_f] <= nominal[name_n] + margin:
        return name_n, nominal, "nominal"
    return name_f, fitted, "fitted"


# ----------------------------------------------------------------------------- scoring A
def axis_error(fit: AxisFit, item):
    """Error of a fit against a ch_team.simulate.Labelled item.

    `nu_rms` / `nu_max` are the numbers that matter: the theory grid has steps of 0.1 in nu and
    was rendered with max_nu_gap = 0.151, so an error much past ~0.05 puts a column nearer the
    wrong theory point than the right one and the match is lost regardless of how good the
    matcher is. The per-parameter errors are for diagnosing *which* term is off.
    """
    nu = fit.nu(item.pe["gate"])
    d = nu - item.nu_true
    out = dict(nu_rms=float(np.sqrt(np.mean(d ** 2))), nu_max=float(np.max(np.abs(d))))
    for k in ("v_cnp", "dv_per_nu", "c_nl", "de0", "gamma_tip"):
        out["d_" + k] = float(getattr(fit, k) - getattr(item.axes, k))
    return out


def axis_report(fit_fn, items):
    """Median nu error of a fitting function over labelled items, against the baseline null."""
    rows = {"fit": [axis_error(fit_fn(i.pe), i) for i in items],
            "baseline": [axis_error(baseline_axes(i.pe), i) for i in items]}
    return {k: dict(nu_rms=float(np.median([r["nu_rms"] for r in v])),
                    nu_max=float(np.median([r["nu_max"] for r in v]))) for k, v in rows.items()}
