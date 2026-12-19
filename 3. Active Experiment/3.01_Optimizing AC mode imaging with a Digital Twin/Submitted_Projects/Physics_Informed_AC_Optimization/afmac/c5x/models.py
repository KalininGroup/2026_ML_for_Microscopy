"""Tip-radius estimators A-E with one interface:

    m = Estimator(**options).fit(train_records)   # labelled calibration conditions
    out = m.predict(record)                       # record: features only (label never read)

out = dict(R, lo, hi, conf ('high'|'medium'|'low'), flags=[...], parts={...})

A  original tipest inversion (envelope tables, running max, linear in log R), rebuilt in-fold
B  improved deterministic: chosen robust aggregation, isotonic + PCHIP curve in log R,
   two-state (meniscus) analysis with persistence, sensitivity-based uncertainty, range flags
C  B + Gaussian-process residual correction ln(R_true / R_B) on physics features (out-of-fold)
D  B + shallow tree-ensemble residual correction (same targets/features as C)
E  hybrid: B, plus the residual model only where it is in-domain and confident, plus the
   second operating point for the large-tip ambiguity band when that measurement exists
"""
from __future__ import annotations

import numpy as np

from . import calib

RES_FEATS = ("lnF", "rough_d1", "iqr_rel", "phase_std", "mx_med")


def key_of(rec):
    return (rec["probe"], round(rec["A0_nm"], 3), round(rec["r"], 3))


def _feat(rec, key):
    a = rec["agg"]
    F = a.get("_F_used", a.get("mf_med", np.nan))
    if key == "lnF":
        return float(np.log(abs(F))) if np.isfinite(F) and F < 0 else np.nan
    if key == "iqr_rel":
        return float(a.get("mf_iqr", np.nan) / abs(F)) if np.isfinite(F) and F != 0 else np.nan
    return float(a.get(key, np.nan))


class A:
    name = "A"

    def fit(self, train):
        self.curves = {}
        for k in {key_of(r) for r in train}:
            self.curves[k] = calib.build_A([r for r in train if key_of(r) == k])
        return self

    def predict(self, rec):
        c = self.curves.get(key_of(rec))
        if c is None:
            return dict(R=np.nan, lo=np.nan, hi=np.nan, conf="low", flags=["no calibration for this probe/op"])
        F = rec["agg"].get("envelope", np.nan)
        R, (lo, hi) = calib.invert_A(c, F)
        # A's measurement-scatter widening (tipest.estimate_tip): +-2 MAD of line medians
        mad = rec["agg"].get("between_mad", 0.0) or 0.0
        lo2, _ = c.invert(F + 2 * mad)
        hi2, _ = c.invert(F - 2 * mad)
        return dict(R=R, lo=min(lo, lo2), hi=max(hi, hi2), conf="n/a", flags=[], parts={"F": F})


class B:
    """Improved deterministic estimator."""
    name = "B"

    def __init__(self, agg_sample="auto", agg_across="envelope", shape="iso_pchip", k_sigma=2.0,
                 band=(1.95, 2.75), sigma_floor=0.02, extra_sigma=None, rough=False, resid_sigma=True,
                 iqr_bimodal=0.3, rough_clip=True):
        self.agg_sample, self.agg_across, self.shape = agg_sample, agg_across, shape
        self.k_sigma, self.band, self.sigma_floor = k_sigma, band, sigma_floor
        self.extra_sigma = dict(extra_sigma or {})  # key -> additional ln-R sigma (training residuals)
        self.rough, self.resid_sigma, self.iqr_bimodal, self.rough_clip = rough, resid_sigma, iqr_bimodal, rough_clip
        self.rpar = {}                              # key -> (c, p) asperity model, or None

    # ---- roughness: series curvature 1/R_eff = 1/R + 1/r_a, r_a = c * rho^-p (rho: measured
    #      local Height roughness, nm). Adhesion reads R_eff; the inversion returns R.
    @staticmethod
    def _reff(R, rho, cp):
        if cp is None or not np.isfinite(rho) or rho <= 0:
            return R
        r_a = cp[0] * rho ** (-cp[1])
        return 1.0 / (1.0 / R + 1.0 / r_a)

    @staticmethod
    def _r_from_reff(Re, rho, cp, cap=4.0):
        if cp is None or not np.isfinite(rho) or rho <= 0:
            return Re, 1.0, False
        r_a = cp[0] * rho ** (-cp[1])
        q = Re / r_a
        if q >= 1 - 1 / cap:
            return Re * cap, cap, True
        return Re / (1 - q), 1 / (1 - q), False

    def _fit_rough(self, rr, curve_of):
        raw = [r for r in rr if r["raw_available"] and np.isfinite(r["agg"].get("rough_d1", np.nan))]
        if len({r["sample"] for r in raw}) < 3:
            return None
        F = np.array([self.value(r)[0] for r in raw])
        Rt = np.array([r["label"]["R_nm"] for r in raw])
        rho = np.array([r["agg"]["rough_d1"] for r in raw])
        best = (np.inf, None)
        for p in (0.5, 1.0, 1.5, 2.0, 3.0):
            for c in np.exp(np.linspace(np.log(0.3), np.log(3000), 50)):
                cp = (c, p)
                cur = curve_of(cp)
                est = np.array([self._r_from_reff(cur.invert(f)[0], q, cp)[0] for f, q in zip(F, rho)])
                loss = float(np.mean(np.minimum(np.abs(np.log(est / Rt)), 1.0)))
                if loss < best[0]:
                    best = (loss, cp)
        cur0 = curve_of(None)
        est0 = np.array([cur0.invert(f)[0] for f in F])
        loss0 = float(np.mean(np.minimum(np.abs(np.log(est0 / Rt)), 1.0)))
        return best[1] if best[0] < 0.9 * loss0 else None

    # ---- linear roughness model (rough="linear"): at fixed R the force shifts by beta * rho,
    #      F_smooth = F - beta * rho; the curve is built from F_smooth of the training conditions.
    def _fit_beta(self, rr):
        raw = [r for r in rr if r["raw_available"] and np.isfinite(r["agg"].get("rough_d1", np.nan))]
        if len({r["sample"] for r in raw}) < 3:
            return 0.0
        Rt = np.array([r["label"]["R_nm"] for r in raw])
        F = np.array([self.value(r)[0] for r in raw])
        rho = np.array([r["agg"]["rough_d1"] for r in raw])
        best = (np.inf, 0.0)
        for beta in np.arange(0.0, 0.61, 0.02):
            cur = calib.build(rr, self.agg_sample, self.agg_across, self.shape,
                              value_of=lambda r, b=beta: self._fsmooth(r, b))
            est = np.array([cur.invert(f - beta * q)[0] for f, q in zip(F, rho)])
            loss = float(np.mean(np.minimum(np.abs(np.log(est / Rt)), 1.0)))
            if loss < best[0] - 1e-9:
                best = (loss, float(beta))
        return best[1]

    def _fsmooth(self, r, beta):
        F = self.value(r)[0] if r["raw_available"] else calib.cond_value(r, "strong")
        q = r["agg"].get("rough_d1", np.nan)
        return F - beta * q if (beta and np.isfinite(q)) else F

    def fit(self, train):
        self.curves = {}
        for k in {key_of(r) for r in train}:
            rr = [r for r in train if key_of(r) == k]
            if len({r["label"]["R_nm"] for r in rr}) < 4:
                continue
            if self.rough == "linear":
                rmax = max([r["agg"].get("rough_d1", 0) or 0 for r in rr if r["raw_available"]] or [0.0])
                self.rpar[k] = ("linear", self._fit_beta(rr), float(rmax))
                b = self.rpar[k][1]
                self.curves[k] = calib.build(rr, self.agg_sample, self.agg_across, self.shape,
                                             value_of=lambda r, b=b: self._fsmooth(r, b))
                self._resid(k, rr)
                continue

            def curve_of(cp, rr=rr):
                if cp is None:
                    return calib.build(rr, self.agg_sample, self.agg_across, self.shape)
                return calib.build(rr, self.agg_sample, self.agg_across, self.shape, bin_width=0.12,
                                   radius_of=lambda r: self._reff(r["label"]["R_nm"], r["agg"].get("rough_d1", np.nan), cp))
            cp = None
            if self.rough:
                cp = self._fit_rough(rr, curve_of)
                if cp is not None:                       # one refinement with the effective-radius curve
                    cp = self._fit_rough(rr, curve_of) or cp
            self.rpar[k] = cp
            self.curves[k] = curve_of(cp)
            self._resid(k, rr)
        return self

    def _resid(self, k, rr):
        if not self.resid_sigma:
            return
        res = []
        for r in rr:
            if r["raw_available"] or not self.rough:
                p = self.predict(r, _resid=False)
                if np.isfinite(p["R"]):
                    res.append(np.log(p["R"] / r["label"]["R_nm"]))
        if len(res) >= 8:
            self.extra_sigma[k] = float(1.4826 * np.median(np.abs(np.array(res) - np.median(res))))

    def value(self, rec):
        """Measurement value and its state analysis. Two states seen: use the more attractive
        (meniscus) state only if at least two lines support it; otherwise use the median and
        flag the possible branch."""
        a = rec["agg"]
        flags = []
        med = np.asarray(a.get("line_meds", []), float)
        bimodal = a.get("n_states", 1) == 2 or (a.get("mf_iqr", 0) or 0) > self.iqr_bimodal
        has_p05 = np.isfinite(a.get("mf_p05", np.nan))
        if has_p05 and (self.agg_sample == "p05" or (self.agg_sample == "auto" and bimodal)):
            F = a.get("mf_p05", np.nan)
            if bimodal:
                flags.append("intermittent meniscus within lines (bimodal pixel forces): lower-tail statistic used")
            p = np.asarray(a.get("line_p05", []), float)
            return F, max(1.25 * (a.get("p05_mad", 0.0) or 0.0) / np.sqrt(max(p.size, 1)), self.sigma_floor), flags
        if a.get("n_states", 1) == 2:
            if a.get("strong_n", 0) >= 2:
                F = a["strong"]
                flags.append(f"two adhesion states; meniscus state on {a['strong_n']}/{med.size} lines used")
            else:
                F = float(np.median(med))
                flags.append("one line in a more attractive state: possible larger tip (repeat advised)")
        else:
            F = calib.cond_value(rec, "median" if self.agg_sample == "strong" else self.agg_sample)
        sig = a.get("between_mad", 0.0) or 0.0
        n = max(med.size, 1)
        return F, max(1.25 * sig / np.sqrt(n), self.sigma_floor), flags

    def predict(self, rec, _resid=True):
        k = key_of(rec)
        c = self.curves.get(k)
        if c is None:
            return dict(R=np.nan, lo=np.nan, hi=np.nan, conf="low", flags=["no calibration for this probe/op"])
        F, sF, flags = self.value(rec)
        if not np.isfinite(F):
            return dict(R=np.nan, lo=np.nan, hi=np.nan, conf="low", flags=["no MinForce"])
        rp = self.rpar.get(k)
        F_meas = F
        if isinstance(rp, tuple) and rp and rp[0] == "linear":
            q = rec["agg"].get("rough_d1", np.nan)
            if self.rough_clip and np.isfinite(q) and len(rp) > 2 and q > rp[2]:
                flags.append(f"measured roughness {q:.2f} nm above the calibrated range ({rp[2]:.2f} nm): correction capped")
                q = rp[2]
            if rp[1] and np.isfinite(q):
                F = F - rp[1] * q
                sF = float(np.hypot(sF, 0.5 * rp[1] * q))     # half the shift counted as uncertainty
                if rp[1] * q > 0.02:
                    flags.append(f"roughness shift {rp[1] * q:+.2f} nN (measured roughness {q:.2f} nm)")
        Re, rng = c.invert(F)
        if rng:
            flags.append(f"measurement {rng} the calibrated range: estimate clipped (out of range)")
        slope = max(c.slope(Re), 1e-3)                      # nN per e-fold
        s_samp = 0.5 * c.spread_at(Re)
        s_lnR = np.hypot(sF, s_samp) / slope
        rho = rec["agg"].get("rough_d1", np.nan)
        cpar = self.rpar.get(k)
        cpar = None if (isinstance(cpar, tuple) and cpar and cpar[0] == "linear") else cpar
        R, gainf, capped = self._r_from_reff(Re, rho, cpar)
        if gainf > 1.0 + 1e-9:
            s_lnR *= gainf                                   # d lnR / d lnR_eff
            flags.append(f"roughness correction x{gainf:.2f} (measured roughness {rho:.2f} nm)")
        if capped:
            flags.append("roughness-limited: asperities sharper than the tip dominate adhesion")
        if _resid and self.extra_sigma and k in self.extra_sigma:
            s_lnR = np.hypot(s_lnR, self.extra_sigma[k])
        lo, hi = R * np.exp(-self.k_sigma * s_lnR), R * np.exp(self.k_sigma * s_lnR)
        conf = "high" if s_lnR < 0.1 else ("medium" if s_lnR < 0.25 else "low")
        if rng or capped or any("possible larger" in f for f in flags):
            conf = "low"
        if key_of(rec) == ("AC240", 4.0, 0.5) and self.band[0] <= -F_meas <= self.band[1] and "intermittent" not in " ".join(flags):
            flags.append("ambiguity band: a large tip without meniscus reads like a 17-30 nm tip")
            if conf == "high":
                conf = "medium"
        rec["agg"]["_F_used"] = F_meas
        return dict(R=float(R), lo=float(lo), hi=float(hi), conf=conf, flags=flags,
                    parts=dict(F=F, sF=sF, slope=slope, s_lnR=float(s_lnR), R_eff=float(Re), rough=rho,
                               rough_factor=gainf))


class Residual:
    """C / D: B followed by a learned correction of ln(R_true / R_B) (out-of-fold targets)."""

    def __init__(self, kind="gp", feats=RES_FEATS, base=None, inner_groups="sample", sd_max=0.25):
        self.kind, self.feats, self.base_opts = kind, feats, base or {}
        self.inner_groups, self.sd_max = inner_groups, sd_max
        self.name = {"gp": "C", "et": "D", "rf": "D_rf", "gbr": "D_gbr"}[kind]

    def _model(self):
        if self.kind == "gp":
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
            k = ConstantKernel(0.1, (1e-3, 10)) * Matern(length_scale=np.ones(len(self.feats)),
                                                         length_scale_bounds=(0.1, 100), nu=2.5) \
                + WhiteKernel(0.01, (1e-5, 1))
            return GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=2, random_state=0)
        if self.kind == "et":
            from sklearn.ensemble import ExtraTreesRegressor
            return ExtraTreesRegressor(n_estimators=300, max_depth=3, min_samples_leaf=3, random_state=0)
        if self.kind == "rf":
            from sklearn.ensemble import RandomForestRegressor
            return RandomForestRegressor(n_estimators=300, max_depth=3, min_samples_leaf=3, random_state=0)
        from sklearn.ensemble import GradientBoostingRegressor
        return GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.05, subsample=0.8,
                                         random_state=0)

    def X(self, recs):
        return np.array([[_feat(r, k) for k in self.feats] for r in recs], float)

    def fit(self, train):
        self.base = B(**self.base_opts).fit(train)
        # out-of-fold B estimates inside the training set (grouped by sample)
        groups = sorted({r[self.inner_groups] for r in train})
        y, Xr = [], []
        use = [r for r in train if r["raw_available"]]
        for g in groups:
            tr = [r for r in train if r[self.inner_groups] != g]
            te = [r for r in use if r[self.inner_groups] == g]
            if not te:
                continue
            b = B(**self.base_opts).fit(tr)
            for r in te:
                p = b.predict(r)
                if np.isfinite(p["R"]):
                    y.append(np.log(r["label"]["R_nm"] / p["R"]))
                    Xr.append([_feat(r, k) for k in self.feats])
        Xr, y = np.array(Xr, float), np.array(y, float)
        ok = np.all(np.isfinite(Xr), 1) & np.isfinite(y)
        self.Xtr, self.ytr = Xr[ok], y[ok]
        self.mu, self.sd = self.Xtr.mean(0), self.Xtr.std(0) + 1e-9
        self.m = self._model().fit((self.Xtr - self.mu) / self.sd, self.ytr) if ok.sum() >= 8 else None
        return self

    def correction(self, rec):
        x = np.array([[_feat(rec, k) for k in self.feats]], float)
        if self.m is None or not np.all(np.isfinite(x)):
            return 0.0, np.inf, False
        z = (x - self.mu) / self.sd
        in_dom = bool(np.all(np.abs(z) < 3.0))
        if self.kind == "gp":
            m, s = self.m.predict(z, return_std=True)
            return float(m[0]), float(s[0]), in_dom
        if hasattr(self.m, "estimators_") and self.kind in ("et", "rf"):
            preds = np.array([e.predict(z)[0] for e in self.m.estimators_])
            return float(preds.mean()), float(preds.std()), in_dom
        return float(self.m.predict(z)[0]), np.nan, in_dom

    def predict(self, rec):
        p = self.base.predict(rec)
        if not np.isfinite(p["R"]):
            return p
        mu, s, in_dom = self.correction(rec)
        out = dict(p, parts=dict(p.get("parts", {}), corr=mu, corr_sd=s, in_domain=in_dom))
        if not np.isfinite(mu) or mu == 0.0 and not np.isfinite(s):
            out["flags"] = p["flags"] + ["residual model unavailable: B used"]
            return out
        f = np.exp(mu)
        out.update(R=p["R"] * f, lo=p["lo"] * f, hi=p["hi"] * f)
        if np.isfinite(s):
            w = np.exp(2 * s)
            out.update(lo=out["lo"] / w, hi=out["hi"] * w)
        return out


class E:
    """Hybrid: B everywhere; the residual model's correction only where it is in-domain and
    its own uncertainty is small; reports when it was used."""
    name = "E"

    def __init__(self, kind="gp", sd_max=0.15, base=None):
        self.kind, self.sd_max, self.base_opts = kind, sd_max, base or {}

    def fit(self, train):
        self.res = Residual(self.kind, base=self.base_opts).fit(train)
        return self

    def predict(self, rec):
        p = self.res.base.predict(rec)
        if not np.isfinite(p["R"]):
            return p
        mu, s, in_dom = self.res.correction(rec)
        use = in_dom and np.isfinite(s) and s < self.sd_max and abs(mu) > s
        out = dict(p, parts=dict(p.get("parts", {}), corr=mu, corr_sd=s, in_domain=in_dom, corr_used=use))
        if use:
            f = np.exp(mu)
            out.update(R=p["R"] * f, lo=p["lo"] * f / np.exp(2 * s), hi=p["hi"] * f * np.exp(2 * s))
            out["flags"] = p["flags"] + [f"roughness/feature correction x{f:.2f} applied (sd {s:.2f})"]
        elif not in_dom:
            out["flags"] = p["flags"] + ["features outside the calibration domain"]
            out["conf"] = "low" if p["conf"] != "high" else "medium"
        return out
