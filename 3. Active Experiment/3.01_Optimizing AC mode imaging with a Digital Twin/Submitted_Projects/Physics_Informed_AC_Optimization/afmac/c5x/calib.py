"""Calibration curves F(R) built from labelled TRAINING conditions, and their inversion.

A curve is per probe and operating point. Inputs are condition records from data.py; the
true radius is read here (training), never at inference.

Variants (Phase 10 comparison):
  agg_sample : how one condition's lines become one value
               'envelope' (A: lines within 20 % of the most attractive), 'median',
               'trim' (trimmed mean of line medians), 'strong' (the more attractive state
               of a two-state split, else the median)
  agg_across : how samples at one radius are combined: 'envelope' (A), 'median', 'mean'
  shape      : 'runmax' (A: running maximum + linear interpolation in log R),
               'iso_pchip' (isotonic regression in log R + shape-preserving PCHIP),
               'iso_lin' (isotonic + linear in log R)
"""
from __future__ import annotations

import numpy as np

AGG_SAMPLE = ("envelope", "median", "trim", "strong")


def cond_value(rec, how="envelope", key="mf_med"):
    a = rec["agg"]
    if key != "mf_med":
        return a.get(key, np.nan)
    if how == "envelope":
        return a.get("envelope", np.nan)
    if how == "p05":                         # median over lines of each line's most attractive 5 % of pixels
        return a.get("mf_p05", np.nan)
    if how == "auto":                        # p05 when pixel forces are bimodal (intermittent meniscus), else median
        bim = a.get("n_states", 1) == 2 or (a.get("mf_iqr", 0) or 0) > 0.3
        return a.get("mf_p05", np.nan) if bim and np.isfinite(a.get("mf_p05", np.nan)) else cond_value(rec, "strong")
    med = np.asarray(a.get("line_meds", []), float)
    if not med.size:
        return np.nan
    if how == "median":
        return float(np.median(med))
    if how == "trim":
        s = np.sort(med)
        k = s.size // 5
        return float(np.mean(s[k: s.size - k])) if s.size - 2 * k > 0 else float(np.median(s))
    if how == "strong":
        return a.get("strong", float(np.median(med)))
    raise ValueError(how)


class Curve:
    """|F| as an increasing function of log R, with sample-to-sample spread."""

    def __init__(self, R_nm, F, spread, shape="iso_pchip", n_samples=None):
        o = np.argsort(R_nm)
        self.R = np.asarray(R_nm, float)[o]
        self.x = np.log(self.R)
        self.y_raw = -np.asarray(F, float)[o]             # attraction magnitude, nN
        self.spread = np.asarray(spread, float)[o]
        self.shape = shape
        self.n_samples = n_samples
        if shape == "runmax":
            self.y = np.maximum.accumulate(self.y_raw)
        else:
            from sklearn.isotonic import IsotonicRegression
            self.y = IsotonicRegression(increasing=True).fit_transform(self.x, self.y_raw)
        # strictly increasing for a unique inverse (ties broken by a tiny slope)
        # strictly increasing for a unique inverse (ties broken by a tiny slope); the A
        # variant keeps tipest's exact running-max values (np.interp tolerates ties)
        eps = 0.0 if shape == "runmax" else 1e-6 * np.arange(self.y.size)
        self.ys = self.y + eps
        if shape == "iso_pchip":
            from scipy.interpolate import PchipInterpolator
            self._f = PchipInterpolator(self.x, self.ys, extrapolate=False)
        else:
            self._f = None

    # forward model
    def forward(self, R_nm):
        x = np.log(np.asarray(R_nm, float))
        if self._f is not None:
            return self._f(np.clip(x, self.x[0], self.x[-1]))
        return np.interp(x, self.x, self.ys)

    def slope(self, R_nm):
        """d|F| / d ln R (nN per e-fold of radius)."""
        x = np.log(R_nm)
        if self._f is not None:
            return float(self._f.derivative()(np.clip(x, self.x[0], self.x[-1])))
        i = int(np.clip(np.searchsorted(self.x, x) - 1, 0, self.x.size - 2))
        return float((self.ys[i + 1] - self.ys[i]) / (self.x[i + 1] - self.x[i]))

    def invert(self, F):
        """Radius (nm) for a measured MinForce F (nN, negative). Clipped to the table range;
        returns (R, flag) where flag is 'below', 'above' or ''."""
        y = -F
        if y <= self.ys[0]:
            return float(self.R[0]), "below"
        if y >= self.ys[-1]:
            return float(self.R[-1]), "above"
        if self._f is None:
            return float(np.exp(np.interp(y, self.ys, self.x))), ""
        from scipy.optimize import brentq
        i = int(np.searchsorted(self.ys, y))
        lo, hi = self.x[max(i - 1, 0)], self.x[min(i, self.x.size - 1)]
        if lo == hi:
            return float(np.exp(lo)), ""
        x = brentq(lambda t: float(self._f(t)) - y, lo, hi)
        return float(np.exp(x)), ""

    def spread_at(self, R_nm):
        return float(np.interp(np.log(R_nm), self.x, self.spread))


def build(recs, agg_sample="median", agg_across="median", shape="iso_pchip", radius_of=None, bin_width=0.0,
          value_of=None):
    """Curve from training condition records of ONE probe/operating point.
    ``radius_of`` maps a record to the radius used as abscissa (default: its label); with
    effective radii the abscissas differ per sample, so they are binned in ln R (``bin_width``)."""
    by_R = {}
    for r in recs:
        v = value_of(r) if value_of else cond_value(r, agg_sample)
        R = radius_of(r) if radius_of else r["label"]["R_nm"]
        if np.isfinite(v) and np.isfinite(R):
            key = round(float(np.exp(np.round(np.log(R) / bin_width) * bin_width)), 6) if bin_width else round(R, 6)
            by_R.setdefault(key, []).append(v)
    R = np.array(sorted(by_R))
    F, sp = [], []
    for R_ in R:
        f = np.array(by_R[R_])
        if agg_across == "envelope":
            F.append(float(np.median(f[f <= 0.8 * f.min()])))
        elif agg_across == "median":
            F.append(float(np.median(f)))
        else:
            F.append(float(np.mean(f)))
        sp.append(float(np.ptp(f)) if f.size > 1 else 0.0)
    return Curve(R, F, sp, shape=shape, n_samples=len({r["sample"] for r in recs}))


def build_A(recs):
    """Algorithm A's in-fold rebuild: envelope per condition, envelope across samples,
    running maximum and linear interpolation in log R (as tipest.invert / audit_saved.py)."""
    return build(recs, "envelope", "envelope", "runmax")


def invert_A(curve: Curve, F):
    """tipest.invert semantics (half the sample spread as the interval)."""
    R, _ = curve.invert(F)
    half = 0.5 * float(np.interp(-F, curve.ys, curve.spread))
    lo, _ = curve.invert(F + half)
    hi, _ = curve.invert(F - half)
    return R, (lo, hi)
