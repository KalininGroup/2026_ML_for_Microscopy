"""C - inference, uncertainty, submission.  OWNER: C.  Nobody else edits this file.

Physics-informed matcher over the 86 theory cascades with 5-axis search and discrete
warm-broad marginalization:
  1. Precompute 3 template banks directly from the measurement broadening model
     (clean, medium warm-broad, hard warm-broad) on a canonical (E, nu) grid.
  2. Preprocess the observed map (clip >= 0, column-normalize, 1.5 meV Gaussian smooth)
     and evaluate candidate axis distortions alpha = (v_cnp, dv_per_nu, c_nl, de0, gamma_tip)
     via vectorized bilinear resampling onto the canonical (E, nu) grid.
  3. Coarse-to-fine search profiles over (alpha, warm_broad_level, cascade), then computes a
     tempered profile-likelihood posterior smoothed across a local perturbation cloud around
     the top modes and marginalized over the 3 warm-broad template banks.
  4. Tolerance-aware decoding picks (theta, eps, w0w1) maximizing near-hit box probability
     (|dtheta| <= 0.02 deg, |deps| <= 1, exact w0w1) with mode-centering slack, and emits
     calibrated 1-sigma widths.
"""
import csv
from functools import lru_cache
import json
from pathlib import Path
import re
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import qmc

from cascade_hunters.io import TheoryCascade, load_theory, mirrored, theory_index
from cascade_hunters._pseudoexp import Grid, make_pseudo, nuisance_off
from .interfaces import AxisFit, NOMINAL_DV, Prediction


# Chosen as a conservative judgment call on seed=1003 (240 hard items had 0 misses across
# beta=120..400, so NLL decreased monotonically with no interior calibration optimum).
DEFAULT_BETA = 250.0
DEFAULT_PRIOR_WEIGHT = 0.005
MODE_SLACK = 0.01
SIGMA_THETA_FLOOR = 0.005
SIGMA_EPS_FLOOR = 0.15
SIGMA_W0W1_FLOOR = 0.01

class NoFitError(ValueError):
    """No axis setting left enough valid gate columns to score any cascade."""

# Physics-derived warm-broadening levels from _pseudo_set.FAMILIES (0 = clean, 1 = medium, 2 = hard)
WARM_BROAD_SPECS = (
    # (name, prior_weight, params_override)
    ("clean", 0.50, {}),
    ("medium", 0.25, {"T_exp": 2.5, "V_mod": 1.25, "sigma_E": 1.0, "sigma_nu": 0.025, "r_cf": 0.15}),
    ("hard", 0.25, {"T_exp": 5.0, "V_mod": 2.50, "sigma_E": 2.0, "sigma_nu": 0.050, "r_cf": 0.30}),
)

# Parameter box covering level 'hard' (x2 nominal * 1.3 jitter) with margin.
ALPHA_BOUNDS = (
    (-2.0, 2.0),     # v_cnp [V]
    (8.3, 10.7),     # dv_per_nu [V / nu]
    (-0.20, 0.20),   # c_nl [V / nu^2]
    (-2.0, 2.0),     # de0 [meV]
    (-2.0, 2.0),     # gamma_tip [meV / nu]
)
ALPHA_CENTER = np.array([0.0, NOMINAL_DV, 0.0, 0.0, 0.0], dtype=float)
ALPHA_SCALE = np.array([1.0, 0.6, 0.10, 1.0, 1.0], dtype=float)


def _preprocess_didv(didv, bias, emax=None):
    """Clip >= 0, normalize each gate column to unit mean, and smooth by 1.5 meV along bias."""
    bias = np.asarray(bias, dtype=float)
    M = np.asarray(didv, dtype=float)
    if emax is not None:
        sel = np.abs(bias) <= emax
        bias = bias[sel]
        M = M[sel]
    if bias[1] < bias[0]:
        bias = bias[::-1]
        M = M[::-1]
    M = np.clip(M, 0.0, None)
    M = M / (M.mean(axis=0, keepdims=True) + 1e-12)
    db = float(np.median(np.diff(bias)))
    M = gaussian_filter1d(M, max(1.5 / abs(db), 1e-3), axis=0)
    return M.astype(np.float32), bias


def tolerance_point_estimate(posterior_weights, index_rows, mode_slack=MODE_SLACK):
    """Pick (theta, eps, w0w1) maximizing posterior mass inside the near-hit tolerance box.

    Near-hit rule: |dtheta| <= 0.02 deg, |deps| <= 1, same w0w1.
    Evaluates all grid combinations (including missing grid holes) so bimodal posteriors
    can pick the bridging center point, while keeping confident posteriors centered on
    the mode unless another box beats the mode's box by > mode_slack.
    """
    p = np.asarray(posterior_weights, dtype=float)
    thetas = np.array([float(r["theta"]) for r in index_rows])
    epsilons = np.array([float(r["eps"]) for r in index_rows])
    ws = np.array([float(r["w0w1"]) for r in index_rows])

    uniq_t = sorted(set(thetas))
    uniq_e = sorted(set(epsilons))
    uniq_w = sorted(set(ws))

    mean_t = float(p @ thetas)
    mean_e = float(p @ epsilons)

    best_score = (-1.0, -1.0, -1e9)
    best_mass = -1.0
    best_pt = (uniq_t[0], uniq_e[0], uniq_w[0])

    exact_mass = {(float(t), float(e), float(w)): float(pi) for t, e, w, pi in zip(thetas, epsilons, ws, p)}

    for w in uniq_w:
        same_w = np.abs(ws - w) < 1e-6
        for t in uniq_t:
            in_t = same_w & (np.abs(thetas - t) <= 0.021)
            for e in uniq_e:
                box = in_t & (np.abs(epsilons - e) <= 1.0001)
                box_mass = float(p[box].sum())
                ex = exact_mass.get((t, e, w), 0.0)
                dist = ((t - mean_t) / 0.02) ** 2 + (e - mean_e) ** 2
                key = (round(box_mass, 12), round(ex, 12), -dist)
                if key > best_score:
                    best_score = key
                    best_mass = box_mass
                    best_pt = (float(t), float(e), float(w))

    if mode_slack > 0.0:
        mode_idx = int(np.argmax(p))
        mode_pt = (float(thetas[mode_idx]), float(epsilons[mode_idx]), float(ws[mode_idx]))
        mode_box = (
            (np.abs(ws - mode_pt[2]) < 1e-6)
            & (np.abs(thetas - mode_pt[0]) <= 0.021)
            & (np.abs(epsilons - mode_pt[1]) <= 1.0001)
        )
        mode_mass = float(p[mode_box].sum())
        if best_mass - mode_mass <= mode_slack:
            return mode_pt

    return best_pt


def canonical_grid():
    """Return copies of the matcher's canonical (E_grid [meV], nu_grid [fillings])."""
    return np.linspace(-58.0, 58.0, 117), np.linspace(-3.7, 3.7, 75)


_NPZ_NAME_RE = re.compile(r"th(?P<theta>[\d.]+)(?:_w(?P<w0w1>[\d.]+))?.*_eps(?P<eps>[\d.]+)")


def load_extra_npz(path, name=None, theta=None, eps=None, w0w1=None, mirror=True):
    """Load an off-grid tbg-ipt .npz cascade into (meta_row, TheoryCascade)."""
    p = Path(path)
    cas_name = p.stem if name is None else str(name)
    r = np.load(p)
    params = json.loads(str(r["params_json"])) if "params_json" in r.files else {}
    pt = params.get("point", params)
    m = _NPZ_NAME_RE.search(p.stem)

    th_val = theta if theta is not None else pt.get("theta", float(m.group("theta")) if m else None)
    ep_val = eps if eps is not None else pt.get("eps", float(m.group("eps")) if m else None)
    if th_val is None or ep_val is None:
        raise ValueError(f"cannot determine (theta, eps) for extra cascade {p}")
    w_val = w0w1
    if w_val is None:
        w_val = pt.get("w0w1")
    if w_val is None:
        w_val = float(m.group("w0w1")) if (m and m.group("w0w1") is not None) else 0.8

    meta = dict(
        name=cas_name,
        params=params,
        T=float(r["T_K"]) if "T_K" in r.files else 11.6,
        solver=str(r["solver"]) if "solver" in r.files else "ipt",
    )
    for opt_k in ("mu", "n_f", "sigma"):
        if opt_k in r.files:
            meta[opt_k] = r[opt_k]
    meta["nu_exact"] = r["nu"]

    nu = np.round(r["nu"], 2)
    cas = TheoryCascade(r["w"], nu, r["A_f"].astype(float), r["A_c"].astype(float), meta)
    if mirror and float(nu.min()) >= -0.05:
        cas = mirrored(cas)
    meta_row = {"name": cas_name, "theta": float(th_val), "eps": float(ep_val), "w0w1": float(w_val)}
    return meta_row, cas


class CascadeMatcher:
    """Physics-informed matcher with 5-axis search and 3-level warm-broad template bank."""

    def __init__(
        self,
        beta=DEFAULT_BETA,
        prior_weight=DEFAULT_PRIOR_WEIGHT,
        sigma_theta_floor=SIGMA_THETA_FLOOR,
        sigma_eps_floor=SIGMA_EPS_FLOOR,
        mode_slack=MODE_SLACK,
        extra_cascades=None,
        base_library=True,
    ):
        self.beta = float(beta)
        self.prior_weight = float(prior_weight)
        self.sigma_theta_floor = float(sigma_theta_floor)
        self.sigma_eps_floor = float(sigma_eps_floor)
        self.mode_slack = float(mode_slack)

        self.E_grid, self.nu_grid = canonical_grid()
        self.n_E = len(self.E_grid)
        self.n_nu = len(self.nu_grid)
        self.nu_sq = (self.nu_grid ** 2).astype(np.float64)

        entries = [(r, None, 0.151) for r in theory_index()] if base_library else []
        seen_names = {r["name"] for r, _, _ in entries}
        if extra_cascades is not None:
            for item in extra_cascades:
                if isinstance(item, (str, Path)):
                    meta_row, cas = load_extra_npz(item)
                else:
                    raw_meta, cas = item
                    meta_row = {
                        "name": str(raw_meta["name"]),
                        "theta": float(raw_meta["theta"]),
                        "eps": float(raw_meta["eps"]),
                        "w0w1": float(raw_meta["w0w1"]),
                    }
                if meta_row["name"] in seen_names:
                    raise ValueError(f"duplicate cascade name: {meta_row['name']!r}")
                seen_names.add(meta_row["name"])
                entries.append((meta_row, cas, 0.251))
        if not entries:
            raise ValueError("CascadeMatcher requires at least one cascade")

        self.index = [r for r, _, _ in entries]
        self.n_cas = len(self.index)
        self.n_banks = len(WARM_BROAD_SPECS)
        self.bank_log_priors = np.log(np.array([spec[1] for spec in WARM_BROAD_SPECS], dtype=float))
        self.names = [r["name"] for r in self.index]
        self.thetas = np.array([float(r["theta"]) for r in self.index])
        self.epsilons = np.array([float(r["eps"]) for r in self.index])
        self.w0w1s = np.array([float(r["w0w1"]) for r in self.index])

        # Pre-render 3 warm-broadening banks x n_cas cascades on the canonical (E_grid, nu_grid).
        T = np.zeros((self.n_banks, self.n_cas, self.n_E, self.n_nu), dtype=np.float32)
        canon_grid = Grid(self.E_grid, NOMINAL_DV * self.nu_grid)
        for k, (r, cas_obj, nu_gap) in enumerate(entries):
            cas = load_theory(r["name"]) if cas_obj is None else cas_obj
            for b_idx, (_, _, overrides) in enumerate(WARM_BROAD_SPECS):
                p_bank = nuisance_off()
                p_bank.update(overrides)
                pe = make_pseudo(
                    cas,
                    p_bank,
                    canon_grid,
                    max_nu_gap=nu_gap,
                    clip_gate=False,
                    noise=False,
                )
                T[b_idx, k], _ = _preprocess_didv(pe["didv"], self.E_grid)

        self.T_flat = np.ascontiguousarray(T.reshape(self.n_banks * self.n_cas, -1))
        self.T_col_sum = T.sum(axis=2).reshape(self.n_banks * self.n_cas, self.n_nu).astype(np.float64)
        self.T_col_sumsq = (T ** 2).sum(axis=2).reshape(self.n_banks * self.n_cas, self.n_nu).astype(np.float64)

        vc_grid = np.linspace(-1.35, 1.35, 9)
        dv_grid = np.linspace(8.65, 10.35, 9)
        cands = [ALPHA_CENTER.copy()]
        for vc in vc_grid:
            for dv in dv_grid:
                cands.append(np.array([vc, dv, 0.0, 0.0, 0.0]))

        sampler = qmc.Sobol(d=5, scramble=True, seed=2026)
        u = sampler.random_base2(m=6)
        lo = np.array([-1.4, 8.65, -0.14, -1.3, -1.3])
        hi = np.array([1.4, 10.35, 0.14, 1.3, 1.3])
        sobol_pts = lo + u * (hi - lo)
        self.coarse_alphas = np.vstack([np.array(cands), sobol_pts])

        deltas = [np.zeros(5)]
        step = np.array([0.22, 0.14, 0.03, 0.35, 0.25])
        for d in range(5):
            for sgn in (-1.0, 1.0):
                v = np.zeros(5)
                v[d] = sgn * step[d]
                deltas.append(v)
        halton = qmc.Halton(d=5, scramble=True, seed=7)
        h_pts = (halton.random(16) - 0.5) * 2.0 * step[None, :]
        self.marginal_deltas = np.vstack([np.array(deltas), h_pts])

    def _nominal_axis_config(self, pe, gate, dv_rel_tol=None, vcnp_tol=None):
        """Return (center, bounds, scale, coarse_alphas, marginal_deltas, target_overlap, min_cols).

        For Task 2 pseudo-experiments (no panel_meta, no tol overrides), returns the exact
        default Task 2 config. For real experiments or pinned-axis runs, centers on
        panel_meta.gate_to_filling (never twist_angle_deg) and enforces optional tolerances.
        """
        cal = (pe.get("panel_meta") or {}).get("gate_to_filling") or {}
        if not cal and dv_rel_tol is None and vcnp_tol is None:
            return (
                ALPHA_CENTER,
                ALPHA_BOUNDS,
                ALPHA_SCALE,
                self.coarse_alphas,
                self.marginal_deltas,
                0.85,
                max(20, int(0.4 * self.n_nu)),
            )

        dv0 = float(cal.get("V_per_nu", NOMINAL_DV))
        v_cnp0 = float(cal.get("V_g_cnp", cal.get("V_g_cnp_at_Vb0", 0.0)))
        scale_g = abs(dv0) / NOMINAL_DV
        center = np.array([v_cnp0, dv0, 0.0, 0.0, 0.0], dtype=float)

        vc_half = float(vcnp_tol) if vcnp_tol is not None else 2.0 * scale_g
        dv_half = abs(dv0) * float(dv_rel_tol) if dv_rel_tol is not None else abs(dv0) * 0.15
        bounds = (
            (v_cnp0 - vc_half, v_cnp0 + vc_half),
            (dv0 - dv_half, dv0 + dv_half),
            (-0.20 * scale_g, 0.20 * scale_g),
            (-3.0, 3.0),
            (-2.5, 2.5),
        )
        vc_mult = vc_half / 2.0
        dv_mult = dv_half / (0.15 * NOMINAL_DV)
        alpha_scale = np.array([max(vc_mult, 1e-3), max(0.6 * dv_mult, 1e-3), 0.10 * scale_g, 1.0, 1.0], dtype=float)
        mult = np.array([vc_mult, dv_mult, scale_g, 1.0, 1.0], dtype=float)
        coarse = center[None, :] + (self.coarse_alphas - ALPHA_CENTER[None, :]) * mult[None, :]
        deltas = self.marginal_deltas * mult[None, :]

        Vg0 = v_cnp0 + self.nu_grid * dv0
        nom_frac = float(((Vg0 >= gate[0] - 1e-9) & (Vg0 <= gate[-1] + 1e-9)).mean())
        target_overlap = min(0.85, max(0.30, nom_frac - 0.05))
        min_cols = max(15, min(int(0.4 * self.n_nu), int(0.6 * nom_frac * self.n_nu)))
        return center, bounds, alpha_scale, coarse, deltas, target_overlap, min_cols

    @staticmethod
    def _prior_logp(alpha, center, scale):
        z = (alpha - center) / scale
        return -0.5 * float(np.sum(z * z))

    def _normalize_pixel_mask(self, pixel_mask):
        """Validate/broadcast pixel_mask (None, (n_E,), or (n_E, n_nu)) to (n_E, n_nu) bool."""
        if pixel_mask is None:
            return None
        pm = np.asarray(pixel_mask, dtype=bool)
        if pm.shape == (self.n_E,):
            return np.broadcast_to(pm[:, None], (self.n_E, self.n_nu)).copy()
        if pm.shape == (self.n_E, self.n_nu):
            return pm
        raise ValueError(
            f"pixel_mask must have shape ({self.n_E},) or ({self.n_E}, {self.n_nu}), got {pm.shape}"
        )

    def _eval_alpha(self, X, bias, gate, alpha, min_cols=30, bias_weights=None, pixel_mask=None):
        """Return (corrs_(n_banks, n_cas), n_valid_cols, valid_frac) for one axis vector alpha."""
        v_cnp, dv, c_nl, de0, gamma = alpha
        nu = self.nu_grid
        Vg = v_cnp + nu * dv + c_nl * self.nu_sq
        V = self.E_grid[:, None] + de0 + gamma * nu[None, :]

        valid_Vg = (Vg >= gate[0] - 1e-9) & (Vg <= gate[-1] + 1e-9)
        n_valid = int(valid_Vg.sum())
        if n_valid < min_cols:
            return None, n_valid, n_valid / self.n_nu

        n_b, n_g = X.shape
        all_rows_valid = (
            pixel_mask is None
            and float(V[:, valid_Vg].min()) >= bias[0] - 1e-9
            and float(V[:, valid_Vg].max()) <= bias[-1] + 1e-9
        )

        c_idx = np.interp(Vg[valid_Vg], gate, np.arange(n_g, dtype=np.float64))
        c0 = np.clip(np.floor(c_idx).astype(np.intp), 0, n_g - 2)
        dc = (c_idx - c0).astype(np.float32)[None, :]
        c1 = c0 + 1

        r_idx = np.interp(V[:, valid_Vg], bias, np.arange(n_b, dtype=np.float64))
        r0 = np.clip(np.floor(r_idx).astype(np.intp), 0, n_b - 2)
        dr = (r_idx - r0).astype(np.float32)
        r1 = r0 + 1

        c0b = c0[None, :]
        c1b = c1[None, :]
        W_valid = (
            (1.0 - dr) * ((1.0 - dc) * X[r0, c0b] + dc * X[r0, c1b])
            + dr * ((1.0 - dc) * X[r1, c0b] + dc * X[r1, c1b])
        )
        if bias_weights is not None:
            W_valid = W_valid * bias_weights[:, None]

        if all_rows_valid:
            N_pix = float(self.n_E * n_valid)
            w_mean = float(W_valid.mean())
            W_centered = W_valid - w_mean
            w_norm = float(np.linalg.norm(W_centered))
            if w_norm < 1e-12:
                return None, n_valid, n_valid / self.n_nu
            W_centered /= w_norm

            X_buf = np.zeros((self.n_E, self.n_nu), dtype=np.float32)
            X_buf[:, valid_Vg] = W_centered

            num = self.T_flat @ X_buf.ravel()
            t_sum = self.T_col_sum[:, valid_Vg].sum(axis=1)
            t_sumsq = self.T_col_sumsq[:, valid_Vg].sum(axis=1)
            den = np.sqrt(np.maximum(t_sumsq - (t_sum ** 2) / N_pix, 1e-12))
            corrs = (num / den).reshape(self.n_banks, self.n_cas)
            return corrs, n_valid, n_valid / self.n_nu

        # General masked path for narrow-bias real experiments and true-exclusion pixel masks.
        valid_V_cols = (V[:, valid_Vg] >= bias[0] - 1e-9) & (V[:, valid_Vg] <= bias[-1] + 1e-9)
        if pixel_mask is not None:
            valid_V_cols = valid_V_cols & pixel_mask[:, valid_Vg]
        min_pix = 200 if pixel_mask is not None else max(400, 15 * min_cols)
        if int(valid_V_cols.sum()) < min_pix:
            return None, n_valid, n_valid / self.n_nu

        mask_full = np.zeros((self.n_E, self.n_nu), dtype=bool)
        mask_full[:, valid_Vg] = valid_V_cols
        flat_mask = mask_full.ravel()

        w_vec = W_valid[valid_V_cols].astype(np.float64)
        w_vec = w_vec - w_vec.mean()
        w_norm = float(np.linalg.norm(w_vec))
        if w_norm < 1e-12:
            return None, n_valid, n_valid / self.n_nu
        w_vec /= w_norm
        if pixel_mask is None:
            T_sub = self.T_flat[:, flat_mask].astype(np.float64)
            T_sub -= T_sub.mean(axis=1, keepdims=True)
            t_norm = np.linalg.norm(T_sub, axis=1)
            corrs = ((T_sub @ w_vec) / np.maximum(t_norm, 1e-12)).reshape(self.n_banks, self.n_cas)
        else:
            w32 = w_vec.astype(np.float32)
            T_sub = self.T_flat[:, flat_mask]
            num = (T_sub @ w32).astype(np.float64)
            t_sum = T_sub.sum(axis=1, dtype=np.float64)
            t_sumsq = np.einsum("ij,ij->i", T_sub, T_sub, dtype=np.float64)
            t_var = np.maximum(t_sumsq - (t_sum ** 2) / len(w32), 1e-12)
            corrs = (num / np.sqrt(t_var)).reshape(self.n_banks, self.n_cas)
        return corrs, n_valid, n_valid / self.n_nu

    def _objective(self, X, bias, gate, alpha, bounds, center, scale, target_overlap, min_cols,
                   bias_weights=None, pixel_mask=None):
        """Scalar objective to MAXIMIZE for axis search."""
        for val, (lo, hi) in zip(alpha, bounds):
            if val < lo or val > hi:
                return -1e6 - abs(val - np.clip(val, lo, hi))
        corrs, _, valid_frac = self._eval_alpha(
            X, bias, gate, alpha, min_cols=min_cols, bias_weights=bias_weights, pixel_mask=pixel_mask
        )
        if corrs is None:
            return -1e4 + valid_frac
        overlap_pen = 0.0 if valid_frac >= target_overlap else 0.5 * (target_overlap - valid_frac)
        return float(corrs.max()) + self.prior_weight * self._prior_logp(alpha, center, scale) - overlap_pen

    def _compute_marginal_terms(self, pe, axes=None, bias_mask=None, dv_rel_tol=None, vcnp_tol=None,
                                pixel_mask=None, fixed_axes=None):
        """Run Stages 1-3 (or evaluate at fixed_axes) to get (best_alpha, list of (log_prior, overlap_pen, corrs))."""
        if len(pe["gate"]) < 2 or len(pe["bias"]) < 2:
            raise NoFitError("map needs at least 2 gate and 2 bias samples")
        X, bias = _preprocess_didv(pe["didv"], pe["bias"])
        gate = np.asarray(pe["gate"], dtype=float)
        if gate[1] < gate[0]:
            gate = gate[::-1]
            X = X[:, ::-1]

        pm = self._normalize_pixel_mask(pixel_mask)

        bias_weights = None
        if bias_mask is not None:
            bm = np.asarray(bias_mask, dtype=np.float32)
            if bm.shape == (self.n_E,):
                bias_weights = bm

        center, bounds, scale, coarse_list, marginal_deltas, target_overlap, min_cols = (
            self._nominal_axis_config(pe, gate, dv_rel_tol=dv_rel_tol, vcnp_tol=vcnp_tol)
        )

        if fixed_axes is not None:
            a_fix = np.array(
                [fixed_axes.v_cnp, fixed_axes.dv_per_nu, fixed_axes.c_nl, fixed_axes.de0, fixed_axes.gamma_tip],
                dtype=float,
            )
            corrs, _, valid_frac = self._eval_alpha(
                X, bias, gate, a_fix, min_cols=min_cols, bias_weights=bias_weights, pixel_mask=pm
            )
            if corrs is None:
                return a_fix, []
            overlap_pen = 0.0 if valid_frac >= target_overlap else 0.5 * (target_overlap - valid_frac)
            return a_fix, [(self._prior_logp(a_fix, center, scale), overlap_pen, corrs)]

        if axes is not None:
            ax_vec = np.array([axes.v_cnp, axes.dv_per_nu, axes.c_nl, axes.de0, axes.gamma_tip], dtype=float)
            ax_vec = np.array([np.clip(v, lo, hi) for v, (lo, hi) in zip(ax_vec, bounds)], dtype=float)
            coarse_list = np.vstack([ax_vec[None, :], coarse_list])

        scored = []
        for idx, alpha in enumerate(coarse_list):
            obj = self._objective(
                X, bias, gate, alpha, bounds, center, scale, target_overlap, min_cols,
                bias_weights=bias_weights, pixel_mask=pm,
            )
            scored.append((obj, idx))
        scored.sort(reverse=True)

        sep_vc = min(0.30, 0.30 * (scale[0] / ALPHA_SCALE[0]))
        sep_dv = min(0.25, 0.25 * (scale[1] / ALPHA_SCALE[1]))
        starts = []
        for obj, idx in scored:
            a = coarse_list[idx]
            if all(abs(a[0] - s[0]) > sep_vc or abs(a[1] - s[1]) > sep_dv for s in starts):
                starts.append(a)
                if len(starts) == 3:
                    break
        if not starts:
            starts = [center.copy()]

        refined = []
        for s in starts:
            res = minimize(
                lambda a: -self._objective(
                    X, bias, gate, a, bounds, center, scale, target_overlap, min_cols,
                    bias_weights=bias_weights, pixel_mask=pm,
                ),
                x0=s,
                method="Powell",
                options={"xtol": 0.015, "ftol": 1e-4, "maxfev": 160},
            )
            a_opt = np.array([np.clip(v, lo, hi) for v, (lo, hi) in zip(res.x, bounds)], dtype=float)
            refined.append((-float(res.fun), a_opt))
        refined.sort(key=lambda x: x[0], reverse=True)
        best_score, best_alpha = refined[0]

        modes = [best_alpha]
        for sc, a_opt in refined[1:]:
            if best_score - sc < 0.04 and np.linalg.norm((a_opt - best_alpha) / scale) > 0.35:
                modes.append(a_opt)

        terms = []
        for mode in modes:
            for d in marginal_deltas:
                a_m = np.array([np.clip(v, lo, hi) for v, (lo, hi) in zip(mode + d, bounds)], dtype=float)
                corrs, _, valid_frac = self._eval_alpha(
                    X, bias, gate, a_m, min_cols=min_cols, bias_weights=bias_weights, pixel_mask=pm
                )
                if corrs is None:
                    continue
                overlap_pen = 0.0 if valid_frac >= target_overlap else 0.5 * (target_overlap - valid_frac)
                terms.append((self._prior_logp(a_m, center, scale), overlap_pen, corrs))

        return best_alpha, terms

    def _prediction_from_terms(self, best_alpha, terms, beta=None, sigma_theta_floor=None, sigma_eps_floor=None):
        """Decode (Prediction, AxisFit) from precomputed marginal terms at given hyperparameters."""
        beta = self.beta if beta is None else float(beta)
        st_floor = self.sigma_theta_floor if sigma_theta_floor is None else float(sigma_theta_floor)
        se_floor = self.sigma_eps_floor if sigma_eps_floor is None else float(sigma_eps_floor)

        if not terms:
            log_p = np.zeros(self.n_cas, dtype=float)
        else:
            # Flatten across (perturbation_m, warm_broad_bank_b) -> shape (M * n_banks, n_cas)
            log_rows = []
            for lp, pen, corrs in terms:
                # corrs has shape (n_banks, n_cas); bank_log_priors has shape (n_banks,)
                log_rows.append(lp - beta * pen + self.bank_log_priors[:, None] + beta * corrs)
            log_mat = np.vstack(log_rows)
            log_p = logsumexp(log_mat, axis=0)

        log_p -= logsumexp(log_p)
        probs = np.exp(log_p)
        probs /= probs.sum()

        theta_hat, eps_hat, w_hat = tolerance_point_estimate(probs, self.index, mode_slack=self.mode_slack)

        theta_sig = float(np.sqrt(np.sum(probs * (self.thetas - theta_hat) ** 2) + st_floor ** 2))
        eps_sig = float(np.sqrt(np.sum(probs * (self.epsilons - eps_hat) ** 2) + se_floor ** 2))
        w_sig = float(np.sqrt(np.sum(probs * (self.w0w1s - w_hat) ** 2) + SIGMA_W0W1_FLOOR ** 2))

        post_dict = {name: float(p) for name, p in zip(self.names, probs)}
        best_cas = self.names[int(np.argmax(probs))]

        pred = Prediction(
            theta=theta_hat,
            eps=eps_hat,
            w0w1=w_hat,
            theta_sigma=theta_sig,
            eps_sigma=eps_sig,
            w0w1_sigma=w_sig,
            posterior=post_dict,
            cascade=best_cas,
        )
        axis_fit = AxisFit(
            v_cnp=float(best_alpha[0]),
            dv_per_nu=float(best_alpha[1]),
            c_nl=float(best_alpha[2]),
            de0=float(best_alpha[3]),
            gamma_tip=float(best_alpha[4]),
        )
        return pred, axis_fit

    def infer_diagnostics(
        self, pe, axes=None, bias_mask=None, dv_rel_tol=None, vcnp_tol=None,
        pixel_mask=None, fixed_axes=None,
    ):
        """(Prediction, AxisFit, diag).
        diag["r_star"]: best template correlation over all scored axis settings, the fit-quality
            number to report beside every real-data estimate.
        diag["at_bound"]: names stuck at an edge. theta/eps/w0w1 = point estimate on the library grid
            edge (true value may be off-grid); axis names = fitted axis within 1% of its search range
            of the active bound (axis absorbing misfit).
        diag["kept_frac"]: fraction of canonical (E, nu) pixels kept by pixel_mask (1.0 if None).

        Raises NoFitError when no axis setting gives enough valid gate columns (e.g. a gate window
        too narrow for the search).
        """
        pm = self._normalize_pixel_mask(pixel_mask)
        best_alpha, terms = self._compute_marginal_terms(
            pe, axes=axes, bias_mask=bias_mask, dv_rel_tol=dv_rel_tol, vcnp_tol=vcnp_tol,
            pixel_mask=pm, fixed_axes=fixed_axes,
        )
        if not terms:
            raise NoFitError("no axis setting gave enough valid gate columns to score any cascade")
        pred, axis_fit = self._prediction_from_terms(best_alpha, terms)
        bounds = self._nominal_axis_config(pe, np.sort(np.asarray(pe["gate"], dtype=float)),
                                           dv_rel_tol=dv_rel_tol, vcnp_tol=vcnp_tol)[1]
        at_bound = [n for n, v, g in (("theta", pred.theta, self.thetas), ("eps", pred.eps, self.epsilons),
                                      ("w0w1", pred.w0w1, self.w0w1s))
                    if not np.isclose(g.min(), g.max()) and (np.isclose(v, g.min()) or np.isclose(v, g.max()))]
        at_bound += [n for n, v, (lo, hi) in zip(("v_cnp", "dv_per_nu", "c_nl", "de0", "gamma_tip"), best_alpha, bounds)
                     if min(v - lo, hi - v) <= 0.01 * (hi - lo)]
        kept_frac = 1.0 if pm is None else float(pm.mean())
        return pred, axis_fit, dict(
            r_star=max(float(np.max(c)) for _, _, c in terms),
            at_bound=at_bound,
            kept_frac=kept_frac,
        )

    def infer(
        self, pe, axes=None, bias_mask=None, dv_rel_tol=None, vcnp_tol=None,
        pixel_mask=None, fixed_axes=None,
    ):
        """Full inference returning (Prediction, AxisFit). Raises NoFitError (see infer_diagnostics)."""
        return self.infer_diagnostics(
            pe, axes=axes, bias_mask=bias_mask, dv_rel_tol=dv_rel_tol, vcnp_tol=vcnp_tol,
            pixel_mask=pixel_mask, fixed_axes=fixed_axes,
        )[:2]


@lru_cache(maxsize=1)
def _get_matcher():
    return CascadeMatcher()


def infer(
    pe, axes=None, bias_mask=None, dv_rel_tol=None, vcnp_tol=None,
    pixel_mask=None, fixed_axes=None,
):
    """Run inference and return both (Prediction, AxisFit). Raises NoFitError (see CascadeMatcher.infer)."""
    return _get_matcher().infer(
        pe, axes=axes, bias_mask=bias_mask, dv_rel_tol=dv_rel_tol, vcnp_tol=vcnp_tol,
        pixel_mask=pixel_mask, fixed_axes=fixed_axes,
    )


def infer_diagnostics(
    pe, axes=None, bias_mask=None, dv_rel_tol=None, vcnp_tol=None,
    pixel_mask=None, fixed_axes=None,
):
    """(Prediction, AxisFit, dict(r_star=..., at_bound=[...], kept_frac=...)). Raises NoFitError."""
    return _get_matcher().infer_diagnostics(
        pe, axes=axes, bias_mask=bias_mask, dv_rel_tol=dv_rel_tol, vcnp_tol=vcnp_tol,
        pixel_mask=pixel_mask, fixed_axes=fixed_axes,
    )


def predict(pe) -> Prediction:
    """axes -> warped correlation + axis/broadening marginalization -> tolerance-aware Prediction.
    Raises NoFitError instead of returning a fake (uniform) answer."""
    return infer(pe)[0]


def write_submission(rows, path):
    """rows: iterable of dicts from Prediction.row(pid). Column order is fixed by the scorer."""
    rows = list(rows)
    cols = ["id", "theta", "eps", "w0w1"]
    for c in ("theta_sigma", "eps_sigma", "w0w1_sigma"):
        if any(c in r for r in rows):
            cols.append(c)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return path
