"""E13 noise model: fit short-dwell BSE noise from real fast/slow pairs and simulate any dwell from a slow scan.

Choices fixed before the run: logs/e13_dwell_choices_before_run.md. numpy/scipy only (and ours.fuse for the
registration); no label, model or torch here.

Model (one per outer fold, fitted on its training fields only):
- per pair: integer registration of fast onto slow (NCC), a flat-region mask, a linear intensity map
  fast ~ a + b*slow, residual r = (fast - a)/b - slow in slow grey units;
- per slow-grey bin (width 8): Var(r) = V1(S) * (1/t_fast + 1/10), t in microseconds, so g = Var / (1/t_fast + 1/10);
- pooled: V1(S) = c0 + c1*S (weighted least squares, floored at 10 % of the median g); skewness at dwell t is
  kappa(S)/sqrt(t) with kappa(S) = k0 + k1*S fitted on skew*sqrt(t_fast);
- simulate dwell t < 10 us: uint8 clip(round(S + eta)), eta mean 0, variance V1(S)*(1/t - 1/10), Gaussian ("pg")
  or centred Gamma ("gamma"); optional along-line AR(1) correlation and per-line offsets when the fit says
  they are clear.
"""
from __future__ import annotations

import sys
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage, signal, stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from ours import fuse  # noqa: E402  (imported, not copied; src/ours is not edited)

T_SLOW = 10.0  # us
BIN_WIDTH = 8
MIN_BIN_PX = 2000
GRAD_SIGMA = 2.0
GRAD_PCT = 70.0
BORDER = 4
VAR_FLOOR_FRAC = 0.1
SKEW_MIN, SKEW_MAX = 0.05, 3.0
LINE_RHO_DIFF = 0.1
OFFSET_E, OFFSET_RATIO = 3.0, 2.0
MIN_LINE_PX = 256
RNG_BASE = 20261215
FAMILIES = ("pg", "gamma")


# ---------------------------------------------------------------- one real pair


@dataclass
class PairFit:
    """What one real fast/slow pair gives (slow grid)."""

    dy: int
    dx: int
    peak: float
    registered: bool
    a: float
    b: float
    r2: float
    max_line_dev: float  # largest |binned mean of fast - line| over kept bins, fast grey units
    n_mask: int
    bins: list  # dicts: S, n, var, skew, g, kappa
    line: dict  # rho_x, rho_y, e_row, e_col, offset_var_row, offset_var_col


def register(slow: np.ndarray, fast: np.ndarray):
    """Fast onto the slow grid by the integer NCC shift of ours.fuse (+-32 px, peak >= 0.3).
    Returns (Shift, fast_on_slow float32, covered bool)."""
    s = fuse.estimate_shift(np.asarray(slow, np.float32), np.asarray(fast, np.float32))
    if s.ok:
        moved, covered = fuse.shift_onto(fast, s.dy, s.dx)
    else:
        moved, covered = np.asarray(fast, np.float32), np.ones(np.shape(fast), bool)
    return s, moved, covered


def fit_mask(slow: np.ndarray, fast_reg: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """Overlap minus a 4 px border, without the 30 % steepest pixels of the smoothed slow image and without
    clipped pixels (0 or 255) in either image."""
    cov = ndimage.binary_erosion(covered, iterations=BORDER, border_value=0)
    sm = ndimage.gaussian_filter(np.asarray(slow, np.float32), GRAD_SIGMA)
    gy, gx = np.gradient(sm)
    grad = np.hypot(gx, gy)
    thr = np.percentile(grad[cov], GRAD_PCT)
    s = np.asarray(slow)
    f = np.asarray(fast_reg)
    return cov & (grad <= thr) & (s > 0) & (s < 255) & (f > 0) & (f < 255)


def moments_by_bin(slow_vals: np.ndarray, r_vals: np.ndarray, width: int = BIN_WIDTH, min_px: int = MIN_BIN_PX):
    """Per slow-grey bin: mean slow level, count, variance and skewness of r (population moments)."""
    idx = (np.asarray(slow_vals).astype(np.int64) // width)
    r = np.asarray(r_vals, np.float64)
    n = np.bincount(idx)
    out = []
    for k in np.nonzero(n >= min_px)[0]:
        sel = idx == k
        rv = r[sel]
        m = rv.mean()
        d = rv - m
        var = float(np.mean(d * d))
        skew = float(np.mean(d ** 3) / var ** 1.5) if var > 0 else 0.0
        out.append({"S": float(np.mean(np.asarray(slow_vals)[sel])), "n": int(sel.sum()), "mean": float(m),
                    "var": var, "skew": skew})
    return out


def lag1(r: np.ndarray, mask: np.ndarray, axis: int) -> float:
    """Correlation of r between neighbours one pixel apart along `axis` (1: along a row), both in the mask."""
    if axis == 1:
        a, b, m = r[:, :-1], r[:, 1:], mask[:, :-1] & mask[:, 1:]
    else:
        a, b, m = r[:-1, :], r[1:, :], mask[:-1, :] & mask[1:, :]
    if m.sum() < 3:
        return 0.0
    return float(np.corrcoef(a[m], b[m])[0, 1])


def line_offsets(r: np.ndarray, mask: np.ndarray, axis: int, rho: float) -> tuple[float, float]:
    """(E, excess offset variance) for lines along `axis` (axis 1: each image row is a line).
    E = var(line means) / mean(var(r in line)/n(line)) / ((1 + rho)/(1 - rho)); ~1 without line offsets."""
    rr = r if axis == 1 else r.T
    mm = mask if axis == 1 else mask.T
    means, noise = [], []
    for row, m in zip(rr, mm):
        n = int(m.sum())
        if n >= MIN_LINE_PX:
            v = row[m]
            means.append(v.mean())
            noise.append(v.var() / n)
    if len(means) < 3:
        return 1.0, 0.0
    rho = min(max(rho, -0.95), 0.95)
    infl = (1 + rho) / (1 - rho)
    expected = float(np.mean(noise)) * infl
    observed = float(np.var(means))
    return observed / expected if expected > 0 else 1.0, max(observed - expected, 0.0)


def line_stats(r: np.ndarray, mask: np.ndarray) -> dict:
    rho_x, rho_y = lag1(r, mask, 1), lag1(r, mask, 0)
    e_row, ex_row = line_offsets(r, mask, 1, rho_x)
    e_col, ex_col = line_offsets(r, mask, 0, rho_y)
    return {"rho_x": rho_x, "rho_y": rho_y, "e_row": e_row, "e_col": e_col,
            "offset_var_row": ex_row, "offset_var_col": ex_col}


def residual(slow: np.ndarray, fast: np.ndarray):
    """Register, mask, linear map. Returns (shift, covered, mask, r (NaN outside the mask), a, b, r2, max_line_dev)."""
    shift, fast_reg, covered = register(slow, fast)
    mask = fit_mask(slow, fast_reg, covered)
    s = np.asarray(slow, np.float64)
    f = fast_reg.astype(np.float64)
    b, a = np.polyfit(s[mask], f[mask], 1)
    pred = a + b * s[mask]
    ss_res = float(np.sum((f[mask] - pred) ** 2))
    ss_tot = float(np.sum((f[mask] - f[mask].mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    r = np.full(s.shape, np.nan)
    r[mask] = (f[mask] - a) / b - s[mask]
    # linearity: binned mean of fast against the line
    dev = 0.0
    for bn in moments_by_bin(s[mask], f[mask]):
        dev = max(dev, abs(bn["mean"] - (a + b * bn["S"])))
    return shift, covered, mask, r, float(a), float(b), float(r2), float(dev)


def fit_pair(slow: np.ndarray, fast: np.ndarray, t_fast: float) -> tuple[PairFit, np.ndarray, np.ndarray, tuple]:
    """Fit statistics of one real pair. Returns (PairFit, r, mask, the residual() tuple)."""
    fit = residual(slow, fast)
    shift, covered, mask, r, a, b, r2, dev = fit
    bins = moments_by_bin(np.asarray(slow)[mask], r[mask])
    denom = 1.0 / t_fast + 1.0 / T_SLOW
    for bn in bins:
        bn["g"] = bn["var"] / denom
        bn["kappa"] = bn["skew"] * np.sqrt(t_fast)
    rr = np.where(mask, r, 0.0)
    line = line_stats(rr, mask)
    pf = PairFit(shift.dy, shift.dx, shift.peak, bool(shift.ok), a, b, r2, dev, int(mask.sum()), bins, line)
    return pf, r, mask, fit


# ---------------------------------------------------------------- pooled model


@dataclass
class NoiseModel:
    c0: float
    c1: float
    var_floor: float
    k0: float
    k1: float
    family: str = "pg"
    line_axis: int | None = None  # 1: along image rows, 0: along columns
    tau_us: float | None = None  # AR(1) time constant along the line
    offset_axis: int | None = None
    offset_var1: float = 0.0  # per-line offset variance per (1/us)
    fields_used: list = field(default_factory=list)
    notes: dict = field(default_factory=dict)

    def v1(self, s) -> np.ndarray:
        return np.maximum(self.c0 + self.c1 * np.asarray(s, np.float64), self.var_floor)

    def kappa(self, s) -> np.ndarray:
        return self.k0 + self.k1 * np.asarray(s, np.float64)

    def to_dict(self) -> dict:
        return asdict(self)


def weighted_line(x, y, w) -> tuple[float, float]:
    """Weighted least squares y = p0 + p1 x. Returns (p0, p1)."""
    x, y, w = (np.asarray(v, np.float64) for v in (x, y, w))
    W = w.sum()
    mx, my = (w * x).sum() / W, (w * y).sum() / W
    sxx = (w * (x - mx) ** 2).sum()
    p1 = (w * (x - mx) * (y - my)).sum() / sxx if sxx > 0 else 0.0
    return float(my - p1 * mx), float(p1)


def pooled_fit(pairs: dict, t_fast: dict) -> NoiseModel:
    """pairs: field -> PairFit (registered pairs only); t_fast: field -> dwell (us). Each field weighs equally."""
    xs, gs, ks, ws = [], [], [], []
    for name, pf in pairs.items():
        tot = sum(bn["n"] for bn in pf.bins)
        for bn in pf.bins:
            xs.append(bn["S"])
            gs.append(bn["g"])
            ks.append(bn["kappa"])
            ws.append(bn["n"] / tot)
    if len(xs) < 2:
        raise ValueError("not enough bins to fit the noise model")
    c0, c1 = weighted_line(xs, gs, ws)
    k0, k1 = weighted_line(xs, ks, ws)
    model = NoiseModel(c0, c1, VAR_FLOOR_FRAC * float(np.median(gs)), k0, k1, fields_used=sorted(pairs))

    # line structure: medians over fields
    lines = {n: pf.line for n, pf in pairs.items()}
    rx = np.array([v["rho_x"] for v in lines.values()])
    ry = np.array([v["rho_y"] for v in lines.values()])
    d = float(np.median(rx) - np.median(ry))
    model.notes["median_rho_x"], model.notes["median_rho_y"] = float(np.median(rx)), float(np.median(ry))
    if abs(d) > LINE_RHO_DIFF:
        axis = 1 if d > 0 else 0
        rho = rx if axis == 1 else ry
        taus = [-t_fast[n] / np.log(p) for n, p in zip(lines, rho) if 0 < p < 1]
        if taus:
            model.line_axis, model.tau_us = axis, float(np.median(taus))
    er = float(np.median([v["e_row"] for v in lines.values()]))
    ec = float(np.median([v["e_col"] for v in lines.values()]))
    model.notes["median_e_row"], model.notes["median_e_col"] = er, ec
    for axis, e1, e2, key in ((1, er, ec, "offset_var_row"), (0, ec, er, "offset_var_col")):
        if e1 > OFFSET_E and e1 > OFFSET_RATIO * e2:
            model.offset_axis = axis
            model.offset_var1 = float(np.median([v[key] / (1.0 / t_fast[n] + 1.0 / T_SLOW)
                                                 for n, v in lines.items()]))
            break
    return model


# ---------------------------------------------------------------- simulation


def rng_for(*keys) -> np.random.Generator:
    crc = zlib.crc32("|".join(str(k) for k in keys).encode("utf-8"))
    return np.random.default_rng(np.random.SeedSequence([RNG_BASE, crc]))


def ar1(u: np.ndarray, rho: float, axis: int) -> np.ndarray:
    """Stationary unit-variance AR(1) along `axis`: y0 = u0, y_n = rho y_(n-1) + sqrt(1 - rho^2) u_n."""
    if rho <= 0:
        return u
    c = np.sqrt(1 - rho * rho)
    first = u[:, :1] if axis == 1 else u[:1, :]
    y, _ = signal.lfilter([c], [1.0, -rho], u, axis=axis, zi=(1 - c) * first)
    return y


def unit_noise(shape, skew: np.ndarray | None, rng: np.random.Generator) -> np.ndarray:
    """Mean 0, variance 1; per-pixel Gamma with the given skewness where skew >= SKEW_MIN, else Gaussian."""
    z = rng.standard_normal(shape)
    if skew is None:
        return z
    sk = np.clip(skew, 0.0, SKEW_MAX)
    g = sk >= SKEW_MIN
    if g.any():
        k = 4.0 / sk[g] ** 2
        z[g] = (rng.standard_gamma(k) - k) / np.sqrt(k)
    return z


def added_variance(model: NoiseModel, s: np.ndarray, t: float) -> np.ndarray:
    return model.v1(s) * max(1.0 / t - 1.0 / T_SLOW, 0.0)


def simulate(slow_u8: np.ndarray, t: float, model: NoiseModel, rng: np.random.Generator,
             family: str | None = None) -> np.ndarray:
    """Simulated uint8 image at dwell t (us) from a slow (10 us) image. t >= 10 returns the slow image."""
    slow_u8 = np.asarray(slow_u8)
    if t >= T_SLOW:
        return slow_u8.astype(np.uint8, copy=True)
    family = family or model.family
    if family not in FAMILIES:
        raise ValueError(family)
    s = slow_u8.astype(np.float64)
    skew = model.kappa(s) / np.sqrt(t) if family == "gamma" else None
    u = unit_noise(s.shape, skew, rng)
    if model.line_axis is not None and model.tau_us:
        u = ar1(u, float(np.exp(-t / model.tau_us)), model.line_axis)
    x = s + np.sqrt(added_variance(model, s, t)) * u
    if model.offset_axis is not None and model.offset_var1 > 0:
        sd = np.sqrt(model.offset_var1 * (1.0 / t - 1.0 / T_SLOW))
        if model.offset_axis == 1:
            x = x + sd * rng.standard_normal((s.shape[0], 1))
        else:
            x = x + sd * rng.standard_normal((1, s.shape[1]))
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- comparison of real and simulated


def ks(a: np.ndarray, b: np.ndarray) -> float:
    return float(stats.ks_2samp(np.asarray(a).ravel(), np.asarray(b).ravel()).statistic)


def compare(slow: np.ndarray, fast: np.ndarray, sim: np.ndarray, t_fast: float, fit: tuple | None = None) -> dict:
    """Noise statistics of the real fast image against one simulated image, both against the slow image.
    fit: residual(slow, fast) if already computed."""
    shift, covered, mask, r, a, b, r2, dev = fit if fit is not None else residual(slow, fast)
    rs = np.where(mask, sim.astype(np.float64) - np.asarray(slow, np.float64), np.nan)
    real_line = line_stats(np.where(mask, r, 0.0), mask)
    sim_line = line_stats(np.where(mask, rs, 0.0), mask)
    inner = ndimage.binary_erosion(covered, iterations=BORDER, border_value=0)
    fast_reg = fuse.shift_onto(fast, shift.dy, shift.dx)[0] if shift.ok else np.asarray(fast, np.float32)
    real_grey = (fast_reg[inner].astype(np.float64) - a) / b
    return {
        "var_real": float(np.var(r[mask])), "var_sim": float(np.var(rs[mask])),
        "var_ratio": float(np.var(rs[mask]) / np.var(r[mask])),
        "skew_real": float(stats.skew(r[mask])), "skew_sim": float(stats.skew(rs[mask])),
        "ks_residual": ks(r[mask], rs[mask]), "ks_grey": ks(real_grey, sim[inner]),
        **{f"real_{k}": v for k, v in real_line.items()}, **{f"sim_{k}": v for k, v in sim_line.items()},
        "bins_real": moments_by_bin(np.asarray(slow)[mask], r[mask]),
        "bins_sim": moments_by_bin(np.asarray(slow)[mask], rs[mask]),
    }
