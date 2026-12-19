"""Shared code of the optics study: landmark positions of the cascade in three modalities, in filling units.

Protocol: results/optics/PREREG_OPTICS.md (stamped before the Hu reflectance matrix was read).

Quantities, never mixed:
  optical proxy   dE(nu)   shift of the sensor exciton resonance from a smooth reference (Hu et al. 2025, Fig. 1c)
  thermodynamic   dmu/dnu  derivative of the measured chemical potential (Zhang et al. 2026, Fig. 2c)
  tunnelling      reset    filling of the largest jump of the strongest low-bias dI/dV peak (Wong 2020, Oh 2021)
  theory          mu_el    LMF chemical potential of the IPT library, same landmark definitions

Landmarks per integer neighbourhood n (window n - 0.5 .. n + 0.5 in |nu|):
  M  position of the maximum of the incompressibility signal (dE or dmu/dnu)
  O  position of its steepest rise on the charge-neutrality side of M (onset)
  departure  delta = landmark - n   (positive = away from charge neutrality)

The Hu processing is an approximate, independent re-implementation of the steps the authors describe; it is not
their code and differs in window conventions and edge handling.
"""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_prominences

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "optics"
GRID_STEP = 0.002                      # evaluation grid of the smoother [filling]
EDGE_TOL = 0.02                        # window-edge censoring [filling]
NEIGHBOURHOODS = (1, 2, 3)
ANCHORS = (0, 4)
H_GRID = (0.06, 0.08, 0.10, 0.125, 0.15)
P_GRID = (2, 3)
HU_DEFAULT = dict(sigma_e=20.0, fine=True, gate_smooth=3, tracker="A", span=300, window=(1.745, 1.795))
HU_GRID = dict(sigma_e=(10.0, 20.0, 40.0), fine=(True, False), gate_smooth=(1, 3, 5), tracker=("A", "B"),
               span=(200, 300, 450), window=((1.745, 1.795), (1.750, 1.790), (1.742, 1.798)))
PRIORS = {"nominal": (0.02, 0.01), "pessimistic": (0.05, 0.03)}   # (offset half-width, scale half-width)


# ----------------------------------------------------------------------------------------------------- loaders
def _data_root():
    from cascade_hunters.io import data_dir
    return data_dir()


def load_hu(path=None):
    """Hu et al. 2025 Fig. 1c: dict(E [eV] ascending, gate [V], nu, R (n_E, n_gate) reflectance contrast)."""
    path = Path(path) if path else _data_root() / "experiment" / "hu2025" / "fig1c.npz"
    with np.load(path, allow_pickle=False) as z:
        out = dict(E=np.asarray(z["photon_energy_eV"], float), gate=np.asarray(z["gate"], float),
                   nu=np.asarray(z["nu"], float), R=np.asarray(z["dR_over_R0"], float))
    assert out["R"].shape == (len(out["E"]), len(out["nu"])) and (np.diff(out["E"]) > 0).all()
    assert (np.diff(out["nu"]) > 0).all() and np.isfinite(out["R"]).all()
    return out


def load_zhang(path=None):
    """Zhang et al. 2026 Fig. 2c: dict(nu, T_K (16), mu (16, n_nu) [meV])."""
    path = Path(path) if path else _data_root() / "experiment" / "zhang2026" / "fig2c_mu.npz"
    with np.load(path, allow_pickle=False) as z:
        out = dict(nu=np.asarray(z["nu"], float), T_K=np.asarray(z["T_K"], float), mu=np.asarray(z["mu_meV"], float))
    assert out["mu"].shape == (len(out["T_K"]), len(out["nu"])) and (np.diff(out["nu"]) > 0).all()
    return out


def load_theory_mu_el():
    """LMF chemical potential of every IPT library member: list of dict(name, nu (0.1 grid), mu_el [meV], T).

    mu_el = mu - W_AV f - V c with f = 8 (n_f - 1/2), c = nu - f (Rai et al., arXiv:2309.08529, Suppl. Eq. 97,
    applied with the averaged W; the convention of the collaboration's chemical-potential holdout by Codex).
    Rows whose converged filling is further than 2e-4 from the 0.1 grid are dropped (gaps are kept as gaps)."""
    from cascade_hunters import load_theory, theory_index
    out = []
    for row in sorted(theory_index(), key=lambda r: r["name"]):
        m = load_theory(row["name"], mirror=False).meta
        nu, mu, n_f = (np.asarray(m[k], float) for k in ("nu_exact", "mu", "n_f"))
        thf = m["params"]["thf"]
        at = np.rint(nu * 10.0) / 10.0
        ok = np.isfinite(nu) & np.isfinite(mu) & np.isfinite(n_f) & (np.abs(nu - at) < 2e-4)
        out.append(dict(name=row["name"], T=float(m["T"]), nu=at[ok], mu=mu[ok],
                        mu_el=mu_el(nu[ok], mu[ok], n_f[ok], thf)))
    return out


def mu_el(nu, mu, n_f, thf):
    f = 8.0 * (np.asarray(n_f, float) - 0.5)
    c = np.asarray(nu, float) - f
    return np.asarray(mu, float) - float(thf["WAV"]) * f - float(thf["V"]) * c


# ---------------------------------------------------------------------------------------------------- smoother
def local_poly(x, y, xe, h, p=3, extra=3):
    """Local polynomial regression with tricube weights of half-width h, evaluated at xe.

    y is one trace (n,) or several (n_traces, n) on the same samples. Returns dict(f, d1, d2, n0, n1, n2, sigma):
    value, first and second derivative; n_k are the norms of the equivalent kernels (standard error of the k-th
    derivative = sigma * n_k for independent noise); sigma is 1.4826 MAD of the residuals at the samples (single
    trace only). A point needs >= p + 1 + extra samples in its window and samples on both sides."""
    x = np.asarray(x, float); y = np.asarray(y, float); xe = np.asarray(xe, float)
    single = y.ndim == 1
    Y = y[None, :] if single else y
    ok = np.isfinite(x) & np.isfinite(Y).all(0)
    xs, Ys = x[ok], Y[:, ok]
    order = np.argsort(xs, kind="stable")
    xs, Ys = xs[order], Ys[:, order]
    lo = np.searchsorted(xs, xe - h, "left"); hi = np.searchsorted(xs, xe + h, "right")
    K = int(max((hi - lo).max(), 1))
    idx = lo[:, None] + np.arange(K)[None, :]
    inside = idx < hi[:, None]
    idx = np.clip(idx, 0, len(xs) - 1)
    u = (xs[idx] - xe[:, None]) / h
    w = np.where(inside, np.clip(1.0 - np.abs(u) ** 3, 0.0, None) ** 3, 0.0)
    X = u[:, :, None] ** np.arange(p + 1)
    WX = w[:, :, None] * X
    A = np.einsum("mkj,mkl->mjl", WX, X)
    pos = w > 0
    good = (pos.sum(1) >= p + 1 + extra) & (pos & (u < 0)).any(1) & (pos & (u > 0)).any(1)
    L = np.zeros((len(xe), p + 1, K))
    if good.any():
        L[good] = np.linalg.solve(A[good], np.swapaxes(WX[good], 1, 2))
    norm = np.sqrt((L ** 2).sum(2))
    coef = np.empty((len(Ys), len(xe), p + 1))
    for s0 in range(0, len(Ys), 64):
        coef[s0:s0 + 64] = np.einsum("mjk,tmk->tmj", L, Ys[s0:s0 + 64][:, idx])
    scale = (1.0, 1.0 / h, 2.0 / h ** 2)
    out = {}
    for k, name in enumerate(("f", "d1", "d2")):
        if k <= p:
            v = coef[:, :, k] * scale[k]; nrm = norm[:, k] * scale[k]
        else:
            v = np.full((len(Ys), len(xe)), np.nan); nrm = np.full(len(xe), np.nan)
        v = v.copy(); nrm = nrm.copy(); v[:, ~good] = np.nan; nrm[~good] = np.nan
        out[name] = v[0] if single else v
        out["n%d" % k] = nrm
    out["sigma"] = np.nan
    if single and good.sum() > 1:
        sel = (xs >= xe[good].min()) & (xs <= xe[good].max())
        res = (Ys[0] - np.interp(xs, xe[good], out["f"][good]))[sel]
        if len(res) > 5:
            out["sigma"] = float(1.4826 * np.median(np.abs(res - np.median(res))))
    return out


# --------------------------------------------------------------------------------------------------- landmarks
def _prominences(f):
    """Interior local maxima of f and their prominences inside the array (window-restricted)."""
    idx = np.where((f[1:-1] > f[:-2]) & (f[1:-1] >= f[2:]))[0] + 1
    prom = np.zeros(len(idx))
    for k, i in enumerate(idx):
        left = f[:i + 1]; right = f[i:]
        hl = np.where(left > f[i])[0]; hr = np.where(right > f[i])[0]
        lmin = left[(hl[-1] if len(hl) else 0):].min()
        rmin = right[:(hr[0] + 1 if len(hr) else len(right))].min()
        prom[k] = f[i] - max(lmin, rmin)
    return idx, prom


def landmark_max(xe, f, se, lo, hi, data_lo=-np.inf, data_hi=np.inf, h=0.0, k_sig=3.0):
    """Global maximum of f on [lo, hi] with the registered status rules.

    status: valid | ambiguous | censored (window edge) | censored (data edge) | missing (not significant) |
            missing (no data)."""
    sel = (xe >= lo - 1e-9) & (xe <= hi + 1e-9)
    x = xe[sel]; y = f[sel]; s = se[sel]
    fin = np.isfinite(y)
    out = dict(pos=None, status="missing (no data)", prominence=None, se=None, alt=None)
    if fin.sum() < 0.5 * max(len(y), 1) or fin.sum() < 5:
        return out
    x, y, s = x[fin], y[fin], s[fin]
    i = int(np.argmax(y))
    out["pos"] = float(x[i]); out["se"] = float(s[i])
    lmin, rmin = y[:i + 1].min(), y[i:].min()
    out["prominence"] = float(y[i] - max(lmin, rmin))
    if x[i] - lo < EDGE_TOL or hi - x[i] < EDGE_TOL or i == 0 or i == len(y) - 1:
        out["status"] = "censored (window edge)" if (x[i] - lo < EDGE_TOL or hi - x[i] < EDGE_TOL) \
            else "censored (data edge)"
        return out
    if x[i] - data_lo < h or data_hi - x[i] < h:
        out["status"] = "censored (data edge)"
        return out
    if not out["prominence"] >= k_sig * out["se"]:
        out["status"] = "missing (not significant)"
        return out
    idx, prom = _prominences(y)
    others = [(float(prom[k]), float(x[j])) for k, j in enumerate(idx) if j != i]
    out["candidates"] = [dict(pos=float(x[j]), prominence=float(prom[k]), height_below_max=float(y[i] - y[j]))
                         for k, j in enumerate(idx)]
    out["status"] = "valid"
    if others:
        best = max(others)
        if best[0] >= 0.5 * out["prominence"]:
            out["status"] = "ambiguous"; out["alt"] = best[1]
    return out


def steepest_fall(xe, g, m_pos, hi):
    """Descriptive, not registered: position and value of the most negative slope on [m_pos, hi]."""
    sel = (xe >= m_pos - 1e-9) & (xe <= hi + 1e-9) & np.isfinite(g)
    if sel.sum() < 5:
        return None, None
    i = int(np.argmin(g[sel]))
    return float(xe[sel][i]), float(g[sel][i])


def landmark_onset(xe, g, se_g, lo, m_pos, k_sig=3.0):
    """Steepest rise: maximum of the derivative curve g on [lo, m_pos]. Needs g significantly positive there."""
    out = dict(pos=None, status="missing (no maximum)", se=None)
    if m_pos is None:
        return out
    sel = (xe >= lo - 1e-9) & (xe <= m_pos + 1e-9) & np.isfinite(g)
    if sel.sum() < 5:
        out["status"] = "missing (no data)"
        return out
    x = xe[sel]; y = g[sel]; s = se_g[sel]
    i = int(np.argmax(y))
    out["pos"] = float(x[i]); out["se"] = float(s[i]); out["slope"] = float(y[i])
    if x[i] - lo < EDGE_TOL:
        out["status"] = "censored (window edge)"
    elif not y[i] >= k_sig * s[i]:
        out["status"] = "missing (not significant)"
    else:
        out["status"] = "valid"
    return out


def usable(lm):
    return lm["status"] in ("valid", "ambiguous")


def _eval_grid(x):
    return np.arange(np.ceil(max(x.min(), -0.5) / GRID_STEP), np.floor(min(x.max(), 4.6) / GRID_STEP) + 1) * GRID_STEP


def pseudo_sigma(x, y):
    """Noise scatter from pseudo-residuals (each sample against the line through its two neighbours).

    Exact for a linear trend on irregular samples and, unlike smoother residuals, unbiased for white noise."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    fin = np.isfinite(x) & np.isfinite(y)
    x, y = x[fin], y[fin]
    a = (x[2:] - x[1:-1]) / (x[2:] - x[:-2])
    b = 1.0 - a
    e = (a * y[:-2] + b * y[2:] - y[1:-1]) / np.sqrt(a * a + b * b + 1.0)
    return float(1.4826 * np.median(np.abs(e - np.median(e))))


_BINOMIAL = {1: np.array([1.0]), 3: np.array([1.0, 2.0, 1.0]) / 4.0, 5: np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0}


def _null_traces(x, sigma_pseudo, corr_width, n_sim, rng):
    """Noise traces whose pseudo-residual scatter matches the data: white noise, passed through the same binomial
    kernel the pipeline applies across gates (corr_width), then rescaled."""
    k = _BINOMIAL[corr_width]
    r = len(k) // 2
    w = rng.standard_normal((n_sim, len(x) + 2 * r))
    z = sum(k[j] * w[:, j:j + len(x)] for j in range(len(k)))
    ref = np.median([pseudo_sigma(x, z[i]) for i in range(min(n_sim, 200))])
    return z * (sigma_pseudo / ref)


def null_prominence(x, sigma_pseudo, kind, h=0.10, p=3, integers=NEIGHBOURHOODS + ANCHORS, n_sim=2000,
                    corr_width=1, seed=20261903):
    """Window prominences of the smoothed signal under pure noise at the samples x (Amendment 1).

    The registered 3 x SE rule compares a maximum over a whole window with a pointwise error and is lenient; this
    null calibrates the prominence of a window maximum directly. Returns dict n -> sorted array of n_sim values."""
    x = np.asarray(x, float)
    xe = _eval_grid(x)
    rng = np.random.default_rng(seed)
    z = _null_traces(x, sigma_pseudo, corr_width, n_sim, rng)
    lp = local_poly(x, z, xe, h, p)
    sig = lp["f"] if kind == "value" else lp["d1"]
    out = {}
    rows = np.arange(n_sim)
    for n in integers:
        sel = (xe >= n - 0.5 - 1e-9) & (xe <= n + 0.5 + 1e-9) & np.isfinite(sig).all(0)
        if sel.sum() < 5:
            out[int(n)] = np.full(n_sim, np.nan)
            continue
        y = sig[:, sel]
        i = np.argmax(y, axis=1)
        lmin = np.minimum.accumulate(y, axis=1)[rows, i]
        rmin = np.minimum.accumulate(y[:, ::-1], axis=1)[:, ::-1][rows, i]
        out[int(n)] = np.sort(y[rows, i] - np.maximum(lmin, rmin))
    return out


def curve_landmarks(x, y, kind, h=0.10, p=3, integers=NEIGHBOURHOODS + ANCHORS, null_sims=0, corr_width=1):
    """Landmarks M and O of one trace sampled at x (x = |nu| increasing away from charge neutrality).

    kind="value": the incompressibility signal is y itself (optical proxy dE).
    kind="derivative": the signal is dy/dx (chemical potential mu).
    null_sims > 0 adds p_null to every M: the fraction of pure-noise traces (same samples, pseudo-residual scatter,
    gate correlation and smoother) whose window prominence reaches the observed one.
    Returns dict n -> dict(M=..., O=...) and the smoothed curves."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    fin = np.isfinite(x) & np.isfinite(y)
    xe = _eval_grid(x[fin])
    lp = local_poly(x, y, xe, h, p)
    if kind == "value":
        sig, se_sig, slope, se_slope = lp["f"], lp["sigma"] * lp["n0"], lp["d1"], lp["sigma"] * lp["n1"]
    else:
        sig, se_sig, slope, se_slope = lp["d1"], lp["sigma"] * lp["n1"], lp["d2"], lp["sigma"] * lp["n2"]
    null = null_prominence(x[fin], pseudo_sigma(x[fin], y[fin]), kind, h, p, integers, null_sims, corr_width) \
        if null_sims else None
    out = {}
    for n in integers:
        m = landmark_max(xe, sig, se_sig, n - 0.5, n + 0.5, x[fin].min(), x[fin].max(), h)
        if null is not None and m["prominence"] is not None:
            exceed = int(np.sum(null[int(n)] >= m["prominence"]))
            m["null_exceedances"] = exceed; m["null_traces"] = int(null_sims)
            m["p_null"] = (exceed + 1.0) / (null_sims + 1.0)          # heuristic screen, never below 1/(sims+1)
        o = landmark_onset(xe, slope, se_slope, n - 0.5, m["pos"] if usable(m) else None)
        fall = steepest_fall(xe, slope, m["pos"], n + 0.5) if usable(m) else (None, None)
        out[int(n)] = dict(M=m, O=o, F=dict(pos=fall[0], slope=fall[1]))
    return out, dict(x=xe, signal=sig, se=se_sig, slope=slope, se_slope=se_slope, sigma=lp["sigma"])


def departures(lms, which, integers=NEIGHBOURHOODS):
    """Array of delta = landmark - n (NaN if not usable)."""
    return np.array([lms[n][which]["pos"] - n if usable(lms[n][which]) else np.nan for n in integers])


# ----------------------------------------------------------------------------------------------- Hu processing
def hu_derivative(E, R, sigma_e=20.0, fine=True):
    """Steps 1-3: fine-structure and column-offset removal, Gaussian smoothing, D = -dR/dE [per eV]."""
    R = np.array(R, float)
    if fine:
        m = R.mean(1)
        R = R - (m - gaussian_filter1d(m, 40.0, mode="nearest"))[:, None]
    R = R - R[E <= 1.750].mean(0)[None, :]
    Rs = gaussian_filter1d(R, sigma_e, axis=0, mode="nearest")
    return -np.gradient(Rs, E, axis=0)


def gate_smooth(D, width=3):
    """Binomial smoothing across gates (width 1 = none, 3 = [1 2 1]/4, 5 = [1 4 6 4 1]/16), edges replicated."""
    if width <= 1:
        return D
    k = {3: np.array([1.0, 2.0, 1.0]) / 4.0, 5: np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0}[width]
    r = len(k) // 2
    P = np.pad(D, ((0, 0), (r, r)), mode="edge")
    return sum(k[j] * P[:, j:j + D.shape[1]] for j in range(len(k)))


def _running_median_outliers(e, half=7, tol=3e-3):
    out = e.copy()
    for g in range(len(e)):
        w = e[max(0, g - half):g + half + 1]
        w = w[np.isfinite(w)]
        if np.isfinite(e[g]) and len(w) >= 3 and abs(e[g] - np.median(w)) > tol:
            out[g] = np.nan
    return out


def track_A(E, D, D_raw, window, k_noise=4.0):
    """Per gate: the positive peak of D with the largest prominence inside the window [eV]; NaN if untracked."""
    i0, i1 = int(np.searchsorted(E, window[0])), int(np.searchsorted(E, window[1]))
    idx = np.arange(len(E), dtype=float)
    dif = np.median(np.abs(np.diff(D_raw[i0:i1], axis=1)), axis=0) * 1.4826 / np.sqrt(2.0)
    noise = np.empty(D.shape[1])
    noise[0], noise[-1] = dif[0], dif[-1]
    noise[1:-1] = 0.5 * (dif[:-1] + dif[1:])
    e = np.full(D.shape[1], np.nan)
    for g in range(D.shape[1]):
        col = D[i0:i1, g]
        pk, _ = find_peaks(col)
        pk = pk[col[pk] > 0]
        if not len(pk):
            continue
        prom = peak_prominences(col, pk)[0]
        j = int(pk[np.argmax(prom)])
        if prom.max() < k_noise * noise[g]:
            continue
        a, b, c = col[j - 1], col[j], col[j + 1]
        den = a - 2 * b + c
        frac = 0.5 * (a - c) / den if den < 0 else 0.0
        e[g] = np.interp(i0 + j + frac, idx, E)
    return _running_median_outliers(e)


def track_B(E, D, window, maxlag_meV=8.0, iters=2, min_corr=0.5, guide_half=15):
    """Per gate: shift of D against the gate-averaged, iteratively aligned template (cross-correlation).

    Deviation D1 (after unblinding, forced by the data): the resonance drifts by more than 20 meV across the gate
    range, so the registered +-8 meV search is taken relative to a coarse guide (running median over 31 gates of
    the per-gate position of the largest D inside the window) instead of relative to one global template."""
    n_e, n_g = D.shape
    idx = np.arange(n_e, dtype=float)
    lag_max = int(round(maxlag_meV * 1e-3 / np.median(np.diff(E))))
    w0, w1 = int(np.searchsorted(E, window[0])), int(np.searchsorted(E, window[1]))
    raw = w0 + np.argmax(D[w0:w1], axis=0).astype(float)
    guide = np.array([np.median(raw[max(0, g - guide_half):g + guide_half + 1]) for g in range(n_g)])
    centre = float(np.median(guide))
    shift = guide - centre                                   # column(i) ~ template(i - shift)
    half = int(min(centre - lag_max - 1, n_e - centre - lag_max - 2, (w1 - w0) // 2))
    i0, i1 = int(centre) - half, int(centre) + half
    lags = np.arange(-lag_max, lag_max + 1)
    cols_g = np.arange(n_g)
    cmax = np.zeros(n_g); last = np.zeros(n_g)
    for _ in range(iters + 1):
        aligned = np.stack([np.interp(idx + shift[g], idx, D[:, g]) for g in range(n_g)], axis=1)
        T = aligned.mean(1)
        cols = aligned[i0:i1] - aligned[i0:i1].mean(0)
        cols = cols / np.maximum(np.linalg.norm(cols, axis=0), 1e-300)
        Tm = np.stack([T[i0 - l:i1 - l] for l in lags])
        Tm = Tm - Tm.mean(1, keepdims=True)
        Tm = Tm / np.maximum(np.linalg.norm(Tm, axis=1, keepdims=True), 1e-300)
        C = Tm @ cols                                        # (n_lag, n_gate)
        k = np.argmax(C, axis=0)
        cmax = C[k, cols_g]
        kk = np.clip(k, 1, len(lags) - 2)
        a, b, c = C[kk - 1, cols_g], C[kk, cols_g], C[kk + 1, cols_g]
        den = a - 2 * b + c
        frac = np.where((den < 0) & (kk == k), 0.5 * (a - c) / np.where(den < 0, den, -1.0), 0.0)
        last = lags[kk] + frac
        shift = shift + last
    seg = T[i0:i1]
    pk, _ = find_peaks(seg)
    pk = pk[seg[pk] > 0]
    ip = i0 + (int(pk[np.argmax(peak_prominences(seg, pk)[0])]) if len(pk) else int(np.argmax(seg)))
    e = np.interp(ip + shift, idx, E)
    e[(cmax < min_corr) | (np.abs(last) >= lag_max - 1)] = np.nan
    return _running_median_outliers(e)


def hu_track(E, R, cfg, stage=None):
    """Resonance energy per gate [eV] for one configuration. stage: optional dict cache of D per (sigma_e, fine)."""
    key = (cfg["sigma_e"], cfg["fine"])
    if stage is not None and key in stage:
        D_raw = stage[key]
    else:
        D_raw = hu_derivative(E, R, cfg["sigma_e"], cfg["fine"])
        if stage is not None:
            stage[key] = D_raw
    D = gate_smooth(D_raw, cfg["gate_smooth"])
    if cfg["tracker"] == "A":
        return track_A(E, D, D_raw, cfg["window"])
    return track_B(E, D, cfg["window"])


def hu_shift(nu, e_res, span=300):
    """dE [meV] = E_res - E_ref, with E_ref a local quadratic (tricube) over `span` gates."""
    h = 0.5 * span * float(np.median(np.diff(nu)))
    ref = local_poly(nu, e_res, nu, h, 2)["f"]
    return 1e3 * (e_res - ref), ref


def hu_landmarks(nu, dE, side, h=0.10, p=3, null_sims=0, corr_width=3):
    """Landmarks of one side (+1 electron, -1 hole) of the dE trace; x = side * nu.

    corr_width: width of the binomial gate kernel of the pipeline (noise correlation of the null traces)."""
    x = side * np.asarray(nu, float)
    order = np.argsort(x)
    x, y = x[order], np.asarray(dE, float)[order]
    keep = (x >= -0.8) & (x <= 4.9)
    return curve_landmarks(x[keep], y[keep], "value", h, p, null_sims=null_sims, corr_width=corr_width)


def untracked_fraction(nu, e_res, side):
    x = side * nu
    sel = (x >= 0.5) & (x <= 3.5)
    return float(np.mean(~np.isfinite(e_res[sel])))


# --------------------------------------------------------------------------------------------------- tunnelling
def tunnelling_resets(features_path=None, scans=(("wong2020/fig1c_low_res", "Wong A (6 K)"),
                                                 ("oh2021/fig1c", "Oh A (0.25 K)"))):
    """Registered ridge-jump resets of the wide scan of each device with the censoring rule of the protocol.

    A reset at integer n is valid only if it was found in >= 7 of the 9 registered extraction variants and neither
    ridge value adjacent to the jump lies within 1 meV of the energy-window bound."""
    path = Path(features_path) if features_path else ROOT / "results" / "real" / "features.json"
    feats = json.loads(path.read_text())["experiment"]
    out = {}
    for key, label in scans:
        e = feats[key]
        grid = np.array(e["ridge"]["nu"], float)
        ridge = np.array([np.nan if v is None else v for v in e["ridge"]["E"]], float)
        rows = {}
        for k, n in enumerate(range(-4, 5)):
            pos = e["default"]["reset"][k]
            found = int(e["robust"]["reset"]["n_found"][k])
            row = dict(pos=pos, jump_meV=e["default"]["reset_jump"][k], n_found=found, status="missing")
            if pos is not None:
                j = int(np.argmin(np.abs(grid - (pos - 0.05))))
                adj = ridge[[j, j + 1]]
                at_bound = bool((np.abs(adj) >= e["emax"] - 1.0).any())
                row["adjacent_ridge_meV"] = [float(v) for v in adj]
                row["status"] = "censored (energy bound)" if at_bound else ("unstable" if found < 7 else "valid")
                cal = e["calibration_pm0p5V_range"]["reset"][k]
                row["calibration_range"] = cal
            rows[n] = row
        out[key] = dict(label=label, emax=e["emax"], T_K=e["T_K"], resets=rows)
    return out


# ------------------------------------------------------------------------------------------------------- theory
def grid_landmarks(nu, y, integers=NEIGHBOURHOODS):
    """M and O of a curve on the 0.1 grid: parabola-refined maxima of the first and second differences."""
    nu = np.asarray(nu, float); y = np.asarray(y, float)
    out = {}
    for n in integers:
        need = np.round(np.arange(n - 0.5, n + 0.5 + 1e-9, 0.1), 1)
        pos = np.searchsorted(np.round(nu, 1), need)
        if (pos >= len(nu)).any() or not np.allclose(np.round(nu[np.clip(pos, 0, len(nu) - 1)], 1), need):
            out[n] = dict(M=None, O=None)
            continue
        v = y[pos]
        d = np.diff(v) / 0.1; mid = need[:-1] + 0.05
        i = int(np.argmax(d))
        if i in (0, len(d) - 1):
            out[n] = dict(M=None, O=None)                    # maximum at the window edge: censored
            continue
        den = d[i - 1] - 2 * d[i] + d[i + 1]
        m = mid[i] + (0.5 * (d[i - 1] - d[i + 1]) / den * 0.1 if den < 0 else 0.0)
        s = np.diff(d) / 0.1; at = need[1:-1]
        ok = at <= m + 1e-9
        j = int(np.argmax(np.where(ok, s, -np.inf)))
        if 0 < j < len(s) - 1 and ok[j + 1]:
            den = s[j - 1] - 2 * s[j] + s[j + 1]
            o = at[j] + (0.5 * (s[j - 1] - s[j + 1]) / den * 0.1 if den < 0 else 0.0)
        else:
            o = at[j]
        out[n] = dict(M=float(m), O=float(o) if j > 0 else None)
    return out


# ------------------------------------------------------------------------------------------- synthetic signals
def teeth(x, jumps, w, decay=0.8):
    """Sum of sawtooth teeth: unit jump at each position in `jumps`, linear decay over `decay`, Gaussian width w."""
    fine = np.arange(-1.5, 6.5, 0.0005)
    y = np.zeros_like(fine)
    for j in jumps:
        u = fine - j
        y += np.where((u >= 0) & (u < decay), 1.0 - u / decay, 0.0)
    if w > 0:
        y = gaussian_filter1d(y, w / 0.0005, mode="nearest")
    return np.interp(x, fine, y)


def teeth_truth(jumps, w, decay=0.8, integers=NEIGHBOURHOODS):
    """True M (maximum) and O (steepest rise) of the noise-free teeth per neighbourhood."""
    fine = np.arange(0.0, 5.0, 0.0005)
    y = teeth(fine, jumps, w, decay)
    g = np.gradient(y, fine)
    out = {}
    for n in integers:
        sel = (fine >= n - 0.5) & (fine <= n + 0.5)
        m = fine[sel][np.argmax(y[sel])]
        selo = sel & (fine <= m)
        out[n] = dict(M=float(m), O=float(fine[selo][np.argmax(g[selo])]))
    return out


def synthetic_map(E, nu, shift_meV, rng, fwhm_meV=4.0, depth=0.02, noise=0.002, phase=0.6):
    """Hu-like reflectance-contrast map with a known resonance track (code validation only).

    Resonance centre = 1.770 eV + slow drift + shift_meV(nu); mixed absorptive / dispersive line; gate-independent
    spectral ripple, column offsets, sloping background and white noise."""
    centre = 1.770 + 1e-3 * (1.5 * (nu / 5.0) ** 2 - 1.0 * nu / 5.0) + 1e-3 * np.asarray(shift_meV, float)
    gam = 0.5e-3 * fwhm_meV
    x = (E[:, None] - centre[None, :]) / gam
    line = -(np.cos(phase) + np.sin(phase) * x) / (1.0 + x ** 2)
    ripple = 0.15 * depth * np.sin(2 * np.pi * (E - E[0]) / 1.1e-3)[:, None]
    slope = 0.3 * depth * ((E - E.mean()) / np.ptp(E))[:, None]
    offs = 0.2 * depth * rng.standard_normal(len(nu))[None, :]
    return depth * line + ripple + slope + offs + noise * rng.standard_normal((len(E), len(nu)))


def shift_columns(E, R, shift_eV):
    """Move the content of every gate column along energy by shift_eV[g] (positive = to higher energy)."""
    out = np.empty_like(R)
    for g in range(R.shape[1]):
        out[:, g] = np.interp(E - shift_eV[g], E, R[:, g])
    return out


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o
