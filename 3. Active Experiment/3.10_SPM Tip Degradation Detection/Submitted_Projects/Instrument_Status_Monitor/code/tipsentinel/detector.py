"""Gemini TipSentinel v2: Strictly Causal Multi-Branch AFM Tip Degradation Detector,
Simulator-Augmented 5-Class Classifier, and Physics-Based Tip-Sample Reconstructor
for MIC Hackathon 3 (Challenge 3.10).

Protocol (SPEC_challenge_3_10.md):
    detector = TipSentinelDetector(scan_info)
    p_deg, class_probs = detector.step(y, row_trace, row_retrace)   # y = 0, 1, ...
    outputs = detector.finalize()   # {"tip_radius_per_line", "surface"}

Architecture (100% strictly causal, deterministic, blind-test safe):
  1. Multi-branch causal onset detection:
     - 12-MLP 2-confirmation-line temporal change-point ensemble on [y-11..y] (candidate at y-2),
       trained on real train + 120 simulator scans with hard-negative mining.
     - High-precision 0/1-line hemisphere- & pore-exit-immune persistent step fast-track (drop1_asym, jump0).
     - Vertically stationary-scene (grating) template drift detector (tmpl_pos, 0/40 clean FAR).
     - Curvature-ratio-modulated physical-units sharpness RiseTracker (lr96_mod, lr48_mod, th16_mod).
     - 2-block consistent-offset non-negative 2D twin-peak ghost prominence (cons_pk_nov).
  2. Simulator-augmented 5-class degradation classifier (cls_model_v4.json):
     - 45-dim physics vector combining local [j-64:j] vs [j+1:j+65] jump ratios, abrupt-vs-gradual
       trigger flags, curvature drop, apparent-radius & top-hat shifts, left-right/vertical slope
       asymmetry (debris), and flat-top plateau fraction (chisel fracture).
     - 50/50 LogReg + RBF-KRR ensemble trained on 120 real train + 96 synthetic degraded scans.
  3. Post-scan non-causal tip-sample contact reconstruction (finalize()):
     - Class-aware zero-lag effective tip radius (step for Class 2, centered isotonic ramp for Class 1).
     - Zero-bias clean_line + 2D quadratic IRLS leveling + 2D Villarrubia morphological erosion,
       plus 2-apex ghost erosion (Class 3) and 2D Villarrubia blind-tip outer-bound erosion (Class 4).
"""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import grey_dilation, grey_erosion, maximum_filter

N_CLASSES = 5
RADII_LADDER_NM = tuple(float(round(3.0 * 1.3 ** i, 2)) for i in range(12))
_LOG_RADII_LADDER = np.log(RADII_LADDER_NM)

_HERE = Path(__file__).resolve().parent
_ASSET_CACHE: dict | None = None


def _load_assets() -> dict:
    global _ASSET_CACHE
    if _ASSET_CACHE is None:
        cfg = json.loads((_HERE / "onset_v2_config.json").read_text(encoding="utf-8"))
        cls_raw = json.loads((_HERE / "cls_model_v4.json").read_text(encoding="utf-8"))
        with np.load(_HERE / "onset_v2_mlp.npz") as f:
            mlp = {
                "mu": f["mu"].astype(np.float64),
                "sd": f["sd"].astype(np.float64),
                "W1": f["W1"].astype(np.float64),
                "b1": f["b1"].astype(np.float64),
                "w2": f["w2"].astype(np.float64),
                "b2": f["b2"].astype(np.float64),
            }
        _ASSET_CACHE = {
            "scales": {k: float(v) for k, v in cfg["scales"].items()},
            "tau_raw": float(cfg["tau_raw"]),
            "mlp": mlp,
            "cls": {
                "W": np.asarray(cls_raw["logreg"]["W"], dtype=np.float64),
                "mu": np.asarray(cls_raw["logreg"]["mu"], dtype=np.float64),
                "sd": np.asarray(cls_raw["logreg"]["sd"], dtype=np.float64),
                "alpha": np.asarray(cls_raw["rbf"]["alpha"], dtype=np.float64),
                "X_ref": np.asarray(cls_raw["rbf"]["X_ref"], dtype=np.float64),
                "r_mu": np.asarray(cls_raw["rbf"]["mu"], dtype=np.float64),
                "r_sd": np.asarray(cls_raw["rbf"]["sd"], dtype=np.float64),
                "gamma": float(cls_raw["rbf"]["gamma"]),
                "blend": tuple(float(v) for v in cls_raw["blend"]),
            },
        }
    return _ASSET_CACHE


# ---------------------------------------------------------------------------
# Fast deterministic signal & morphology helpers
# ---------------------------------------------------------------------------

def _fast_median(arr: np.ndarray) -> float:
    n = arr.size
    return float(np.partition(arr, n // 2)[n // 2])


def _fast_q(arr: np.ndarray, q: float) -> float:
    n = arr.size
    k = min(max(int(q * (n - 1)), 0), n - 1)
    return float(np.partition(arr, k)[k])


def _clean_line(row_trace: np.ndarray, row_retrace: np.ndarray):
    tr = np.asarray(row_trace, dtype=np.float64)
    rt = np.asarray(row_retrace, dtype=np.float64)
    diff = tr - rt
    off = _fast_median(diff)
    dev = np.abs(diff - off)
    mad = _fast_median(dev)
    sigma = max(1.4826 * mad / np.sqrt(2.0), 0.01)
    rt_al = rt + off
    z_min = np.minimum(tr, rt_al)
    para = np.abs(tr - rt_al) > 3.5 * sigma
    z_clean = np.where(para, z_min, 0.5 * (tr + rt_al))
    return z_clean, z_min, sigma, float(np.mean(dev))


def _robust_offset(raw: np.ndarray, flat_mask: np.ndarray | None, sigma: float) -> float:
    vals = raw[flat_mask] if (flat_mask is not None and int(flat_mask.sum()) >= 64) else raw
    m0 = _fast_median(vals)
    core = vals[vals <= m0 + 3.0 * max(sigma, 0.02)]
    return _fast_median(core) if core.size >= 32 else m0


def _cap_profile(radius_nm: float, step_nm: float, fraction: float = 0.6) -> np.ndarray:
    half = max(1, int(fraction * radius_nm / step_nm))
    x = np.arange(-half, half + 1, dtype=np.float64) * float(step_nm)
    return -(radius_nm - np.sqrt(np.maximum(radius_nm ** 2 - x ** 2, 0.0)))


def _opening_1d(z: np.ndarray, element: np.ndarray) -> np.ndarray:
    eroded = grey_erosion(z, structure=element, mode="constant", cval=np.inf)
    return grey_dilation(eroded, structure=element, mode="constant", cval=-np.inf)


def _upsample_catmull(z: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return z
    n = z.size
    padded = np.concatenate([[2 * z[0] - z[1]], z, [2 * z[-1] - z[-2]], [3 * z[-1] - 2 * z[-2]]])
    pos = np.arange((n - 1) * factor + 1, dtype=np.float64) / factor
    i = np.minimum(pos.astype(np.intp), n - 2)
    t = pos - i
    p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
    return 0.5 * (
        2 * p1
        + (p2 - p0) * t
        + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
        + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3
    )


def _design_confirm_12(X_win: np.ndarray) -> np.ndarray:
    """Exact 105-dim causal temporal change-point vector from 12 rows [y-11..y]."""
    pos_cols = [2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
    z = np.log(np.maximum(X_win[:, pos_cols], 0.0) + 1e-5)
    a = z[-3]
    ref = z[:-3]
    ref_mean = ref.mean(axis=0)
    ref_max = ref.max(axis=0)
    post_mean = z[-2:].mean(axis=0)

    drop1_c1 = X_win[-2, 18]
    step_c1 = X_win[-2, 19]
    drop1_pre_max = float(np.max(X_win[:-2, 18]))
    step_pre_max = float(np.max(X_win[:-2, 19]))

    return np.concatenate([
        a - ref_mean,
        a - ref_max,
        a - z[-4],
        a - z[-2],
        a - z[-1],
        post_mean - ref_mean,
        a[:4] - a[5:6],
        np.array([
            X_win[-3, 6], X_win[-3, 1],
            drop1_c1, step_c1,
            drop1_c1 - drop1_pre_max, step_c1 - step_pre_max,
            X_win[-3, 20], X_win[-3, 21],
            X_win[-1, 18], X_win[-2, 6], X_win[-1, 6],
        ], dtype=np.float64),
    ])


class _RiseTracker:
    def __init__(self, window: int = 96, quantile: float = 0.25,
                 ref_quantile: float = 0.90, min_hist: int | None = None):
        self.window = int(window)
        self.quantile = float(quantile)
        self.ref_quantile = float(ref_quantile)
        self.min_hist = self.window if min_hist is None else int(min_hist)
        self.recent: deque[float] = deque(maxlen=self.window)
        self.short: list[float] = []
        self.history: list[float] = []

    def update(self, value: float, guard_ok: bool) -> float:
        if np.isfinite(value):
            self.recent.append(float(value))
        sh = float(np.quantile(self.recent, self.quantile)) if len(self.recent) >= self.window // 2 else float("nan")
        self.short.append(sh)
        if len(self.short) > self.window and np.isfinite(self.short[-1 - self.window]):
            self.history.append(self.short[-1 - self.window])
        if not guard_ok or len(self.history) < self.min_hist or not np.isfinite(sh):
            return 0.0
        return max(sh - float(np.quantile(self.history, self.ref_quantile)), 0.0)


def _isotonic_increasing(values: np.ndarray) -> np.ndarray:
    blocks = []
    for val in values:
        blocks.append([float(val), 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m, w = blocks.pop()
            blocks[-1][0] = (blocks[-1][0] * blocks[-1][1] + m * w) / (blocks[-1][1] + w)
            blocks[-1][1] += w
    return np.concatenate([np.full(int(w), m) for m, w in blocks])


def _cone_sphere_kernel(radius_nm: float, pixel_size_nm: float, depth_nm: float,
                        half_angle_deg: float = 15.0) -> np.ndarray:
    angle = np.radians(half_angle_deg)
    tangent = radius_nm * np.cos(angle)
    cap_depth = radius_nm * (1.0 - np.sin(angle))
    reach = (
        np.sqrt(depth_nm * (2.0 * radius_nm - depth_nm))
        if depth_nm <= cap_depth
        else tangent + (depth_nm - cap_depth) * np.tan(angle)
    )
    half = int(np.floor(reach / pixel_size_nm))
    axis = np.arange(-half, half + 1, dtype=np.float64) * float(pixel_size_nm)
    r = np.hypot(axis[None, :], axis[:, None])
    cap = radius_nm - np.sqrt(radius_nm ** 2 - np.minimum(r, tangent) ** 2)
    return -(cap + np.maximum(r - tangent, 0.0) / np.tan(angle))


def _erode_rows(image: np.ndarray, radius_per_line: np.ndarray, pixel_size_nm: float,
                depth_nm: float, half_angle_deg: float = 15.0) -> np.ndarray:
    image = np.asarray(image, dtype=np.float64)
    ny, nx = image.shape
    surface = image.copy()
    radii = np.asarray(radius_per_line, dtype=np.float64)
    start = 0
    while start < ny:
        stop = start + 1
        while stop < ny and radii[stop] == radii[start]:
            stop += 1
        kernel = _cone_sphere_kernel(radii[start], pixel_size_nm, depth_nm, half_angle_deg)
        half = kernel.shape[0] // 2
        for i, j in np.argwhere(kernel >= -depth_nm):
            u, v = j - half, i - half
            if u == 0 and v == 0:
                continue
            y_lo, y_hi = max(start, v), min(stop, ny + v)
            x_lo, x_hi = max(0, u), min(nx, nx + u)
            if y_lo >= y_hi or x_lo >= x_hi:
                continue
            target = surface[y_lo - v:y_hi - v, x_lo - u:x_hi - u]
            np.minimum(target, image[y_lo:y_hi, x_lo:x_hi] - kernel[i, j], out=target)
        start = stop
    return surface


# ---------------------------------------------------------------------------
# Main Streaming Detector Class (TipSentinel v2)
# ---------------------------------------------------------------------------

class TipSentinelDetector:
    """Strictly causal streaming detector & post-scan tip-sample reconstructor (v2)."""

    def __init__(self, scan_info: dict):
        self.pitch = float(scan_info["pixel_size_nm"])
        self.r0 = float(scan_info.get("nominal_R0_nm", 2.0))
        self.alpha = float(scan_info.get("nominal_alpha_deg", 15.0))
        self.n_lines = int(scan_info.get("n_lines", 1024))
        self.nx = int(scan_info.get("n_columns", 1024))
        self.guard = self.n_lines // 10 + 1

        assets = _load_assets()
        self._scales = assets["scales"]
        self._tau_raw = assets["tau_raw"]
        self._mlp = assets["mlp"]
        self._cls = assets["cls"]

        # Quadratic fast-axis detrend & peak baseline kernel
        x = np.linspace(-1.0, 1.0, self.nx, dtype=np.float64)
        self._Xq = np.vstack([np.ones_like(x), x, x ** 2]).T
        self._pinv_q = np.linalg.pinv(self._Xq)
        w_bg = max(7, int(round(35.0 / self.pitch)) | 1)
        self._k_bg = np.ones(w_bg, dtype=np.float64) / w_bg

        # Cap profiles for apparent_log_radius & top-hat 8/16 nm
        self._work_factor = max(1, int(round(self.pitch / 1.0)))
        self._work_step = self.pitch / self._work_factor
        self._app_caps = [_cap_profile(r, self._work_step, 0.6) for r in RADII_LADDER_NM]
        self._th8_cap = _cap_profile(8.0, self._work_step, 0.6)
        self._th16_cap = _cap_profile(16.0, self._work_step, 0.6)

        # Streaming state for fast v2 signals
        self._z_hist: deque[np.ndarray] = deque(maxlen=4)
        self._z_min_prev: np.ndarray | None = None
        self._d1_prev: np.ndarray | None = None
        self._d1_prev2: np.ndarray | None = None
        self._r2_prev: np.ndarray | None = None
        self._flat_prev: np.ndarray | None = None
        self._clean_mad_r2s: list[float] = []
        self._noise_ref = 0.1

        # Stationary-scene (grating) template state
        self._tmpl_rows: list[np.ndarray] = []
        self._clean_reliefs: list[float] = []
        self._tmpl_ref: np.ndarray | None = None
        self._tmpl_noise = 0.1
        self._is_stationary = False

        # Curvature retention ratio state
        self._cbm_clean_ref = 1.0
        self._cbm_hist: list[float] = []

        # Physical sharpness RiseTrackers
        self._rt_lr96 = _RiseTracker(window=96, quantile=0.25, ref_quantile=0.90, min_hist=96)
        self._rt_lr48 = _RiseTracker(window=48, quantile=0.25, ref_quantile=0.90, min_hist=48)
        self._rt_th16 = _RiseTracker(window=64, quantile=0.25, ref_quantile=0.92, min_hist=64)

        # 2-block consistent 2D twin-peak ghost detector
        self._g_decim = 2 if self.pitch < 2.0 else 1
        self._g_step = self.pitch * self._g_decim
        self._g_nx = self.nx // self._g_decim
        self._g_max_dv = int(np.ceil(46.0 / self._g_step))
        self._g_max_du = int(np.ceil(46.0 / self._g_step))
        n_dv = self._g_max_dv + 1
        n_du = 2 * self._g_max_du + 1
        du_grid = np.arange(-self._g_max_du, self._g_max_du + 1) * self._g_step
        dv_grid = np.arange(0, self._g_max_dv + 1) * self._g_step
        rr = np.hypot(du_grid[None, :], dv_grid[:, None])
        min_r = max(5.0, 2.0 * self._g_step)
        self._g_annulus = (rr >= min_r) & (rr <= 45.0)
        self._g_du_idx = np.arange(-self._g_max_du, self._g_max_du + 1) % self._g_nx
        dv_g, du_g = np.meshgrid(np.arange(n_dv), np.arange(n_du), indexing="ij")
        self._g_mids = [
            (np.rint(t * dv_g).astype(np.intp),
             self._g_max_du + np.rint(t * (du_g - self._g_max_du)).astype(np.intp))
            for t in (0.40, 0.50, 0.60)
        ]
        self._g_B = 24
        self._g_lag_ref = 64 // self._g_decim
        sm_w = max(3, int(round(15.0 / self._g_step)) | 1)
        self._g_sm_k = np.ones(sm_w, dtype=np.float64) / sm_w
        self._st_pk = self._init_ghost_state(n_dv, n_du)
        self._last_cons_pk = 0.0

        # Histories (stored strictly causally)
        self._trace_rows: list[np.ndarray] = []
        self._retrace_rows: list[np.ndarray] = []
        self._X_rows: list[np.ndarray] = []
        self._logr_rows: list[float] = []
        self._th8_rows: list[float] = []
        self._th16_rows: list[float] = []
        self._fmlp_rows: list[float] = []
        self._lr96_rows: list[float] = []
        self._lr48_rows: list[float] = []
        self._th16r_rows: list[float] = []
        self._raw_scores: list[float] = []
        self._trigger_line = -1
        self._cached_p4 = np.full(4, 0.25, dtype=np.float64)

    def _init_ghost_state(self, n_dv: int, n_du: int) -> dict:
        return {
            "ffts": deque(maxlen=self._g_max_dv + 2),
            "ens": deque(maxlen=self._g_max_dv + 2),
            "q_b2": deque(), "q_b1": deque(), "q_lag": deque(),
            "s2": np.zeros((n_dv, n_du), dtype=np.float64), "e2": np.zeros(n_dv, dtype=np.float64),
            "s1": np.zeros((n_dv, n_du), dtype=np.float64), "e1": np.zeros(n_dv, dtype=np.float64),
            "sr": np.zeros((n_dv, n_du), dtype=np.float64), "er": np.zeros(n_dv, dtype=np.float64),
            "rc": 0,
        }

    def _push_and_eval_ghost(self, sig_pos: np.ndarray, do_eval: bool) -> float:
        st = self._st_pk
        n_dv = self._g_max_dv + 1
        n_du = 2 * self._g_max_du + 1
        en = float(np.dot(sig_pos, sig_pos))
        sf = np.fft.rfft(sig_pos) if en > 1e-4 else np.zeros(self._g_nx // 2 + 1, dtype=np.complex128)
        en = en if en > 1e-4 else 0.0
        st["ffts"].append(sf)
        st["ens"].append(en)

        cc = np.zeros((n_dv, n_du), dtype=np.float64)
        ee = np.zeros(n_dv, dtype=np.float64)
        if en > 0.0:
            max_dv = min(self._g_max_dv, len(st["ffts"]) - 1)
            pf = np.array([st["ffts"][-1 - dv] for dv in range(max_dv + 1)])
            pe = np.array([st["ens"][-1 - dv] for dv in range(max_dv + 1)])
            val = pe > 0.0
            if np.any(val):
                xc = np.fft.irfft(sf[None, :] * np.conj(pf[val]), n=self._g_nx, axis=1)
                iv = np.flatnonzero(val)
                cc[iv] = np.maximum(xc[:, self._g_du_idx], 0.0)
                ee[iv] = np.sqrt(en * pe[val])

        st["q_b2"].append((cc, ee))
        st["s2"] += cc; st["e2"] += ee
        if len(st["q_b2"]) > self._g_B:
            c2, e2 = st["q_b2"].popleft()
            st["s2"] -= c2; st["e2"] -= e2
            st["q_b1"].append((c2, e2))
            st["s1"] += c2; st["e1"] += e2
            if len(st["q_b1"]) > self._g_B:
                c1, e1 = st["q_b1"].popleft()
                st["s1"] -= c1; st["e1"] -= e1
                st["q_lag"].append((c1, e1))
                if len(st["q_lag"]) > max(1, self._g_lag_ref - 2 * self._g_B):
                    cr, er = st["q_lag"].popleft()
                    st["sr"] += cr; st["er"] += er; st["rc"] += 1

        if not do_eval or len(st["q_b1"]) < self._g_B // 2:
            return self._last_cons_pk

        def _prom(cs, es):
            ok = es >= 15.0
            F = np.zeros_like(cs)
            F[ok] = cs[ok] / (es[ok, None] + 1e-6)
            mid_min = np.minimum.reduce([F[mdv, mdu] for mdv, mdu in self._g_mids])
            return np.maximum(F - mid_min, 0.0), ok

        P2, ok2 = _prom(st["s2"], st["e2"])
        P1, ok1 = _prom(st["s1"], st["e1"])
        mask = self._g_annulus & (ok1 & ok2)[:, None]
        if not np.any(mask):
            return 0.0
        P_cons = np.minimum(P1, P2)
        if st["rc"] >= 10:
            Pr, okr = _prom(st["sr"], st["er"])
            dP = np.maximum(P_cons - np.where(okr[:, None], Pr, 0.0), 0.0)
        else:
            dP = P_cons
        return float(np.max(dP[mask]))

    def _apparent_log_r_and_tophat(self, z_min: np.ndarray, sigma: float) -> tuple[float, float, float]:
        zu = _upsample_catmull(z_min, self._work_factor)
        thr = max(5.0 * sigma, 0.25)
        kth = 3 * self._work_factor
        prev = 0.0
        logr = float("nan")
        for i, cap in enumerate(self._app_caps):
            res = zu - _opening_1d(zu, cap)
            level = float(np.partition(res, -kth)[-kth])
            if level > thr:
                if i == 0:
                    logr = float(_LOG_RADII_LADDER[0])
                else:
                    part = (thr - prev) / max(level - prev, 1e-12)
                    logr = float(_LOG_RADII_LADDER[i - 1] + part * (_LOG_RADII_LADDER[i] - _LOG_RADII_LADDER[i - 1]))
                break
            prev = max(level, 0.0)
        res8 = zu - _opening_1d(zu, self._th8_cap)
        th8 = float(np.log(float(np.mean(np.maximum(res8 - 2.0 * sigma, 0.0))) + 1e-4))
        res16 = zu - _opening_1d(zu, self._th16_cap)
        th16 = float(np.log(float(np.mean(np.maximum(res16 - 2.0 * sigma, 0.0))) + 1e-4))
        return logr, th8, th16

    def _eval_mlp(self, X_win: np.ndarray) -> float:
        vec = _design_confirm_12(X_win)
        m = self._mlp
        xs = np.clip((vec - m["mu"]) / m["sd"], -10.0, 10.0)
        # Vectorized across all 12 networks: W1 (12, d, h), b1 (12, h), w2 (12, h), b2 (12,)
        h = np.maximum(np.einsum("i,kij->kj", xs, m["W1"]) + m["b1"], 0.0)
        logits = np.einsum("kj,kj->k", h, m["w2"]) + m["b2"]
        mean_logit = float(np.mean(logits))
        return float(1.0 / (1.0 + np.exp(-np.clip(mean_logit, -30.0, 30.0))))

    def _predict_damaged_probs_v4(self) -> np.ndarray:
        """Exact causal 45-dim v4 simulator-augmented classifier (LogReg + RBF-KRR blend)."""
        n = len(self._X_rows)
        g = self.guard
        if n <= g + 4:
            return np.full(4, 0.25, dtype=np.float64)

        X = np.asarray(self._X_rows, dtype=np.float64)
        logr = np.asarray(self._logr_rows, dtype=np.float64)
        th8 = np.asarray(self._th8_rows, dtype=np.float64)
        th16 = np.asarray(self._th16_rows, dtype=np.float64)
        f_mlp = np.asarray(self._fmlp_rows, dtype=np.float64)
        lr96 = np.asarray(self._lr96_rows, dtype=np.float64)
        th16_r = np.asarray(self._th16r_rows, dtype=np.float64)
        onset_sc = np.asarray(self._raw_scores, dtype=np.float64)
        trig = self._trigger_line

        abrupt_c = np.maximum.reduce([
            f_mlp / 0.64,
            np.maximum(X[:, 18], 0.0) / 5.8,
            np.maximum(X[:, 20], 0.0) / 8.5,
        ])
        abrupt_c[:g] = 0.0
        mlp_start = min(g + 2, n - 1)
        mlp_max = float(np.max(f_mlp[mlp_start:]))
        mlp_argmax = int(np.argmax(f_mlp[mlp_start:])) + mlp_start
        drop1_max = float(np.max(np.maximum(X[g:, 18], 0.0)))
        step_max = float(np.max(np.maximum(X[g:, 19], 0.0)))
        jump0_max = float(np.max(np.maximum(X[g:, 20], 0.0)))
        madr2_max = float(np.max(np.maximum(X[g:, 21], 0.0)))
        tmpl_max = float(np.max(np.maximum(X[g:, 22], 0.0)))

        if mlp_max >= 0.50:
            j = max(g, mlp_argmax - 2)
        elif trig >= g:
            j = max(g, trig - 1)
        else:
            j = int(np.argmax(onset_sc[g:])) + g
        j = min(max(j, g), n - 4)

        cbm = X[:, 11]
        c_ref = max(float(np.mean(cbm[4:min(100, n)])), 1e-6)
        cs = np.concatenate([[0.0], np.cumsum(cbm)])
        r_curv = np.ones(n, dtype=np.float64)
        for yy in range(g, n):
            r_curv[yy] = (cs[yy + 1] - cs[max(0, yy - 63)]) / (min(64, yy + 1) * c_ref)
        curv_mod = np.clip(1.65 - r_curv, 0.15, 1.15)
        r_curv_min = float(np.min(r_curv[g:]))
        r_curv_end = float(r_curv[-1])

        lr96_m = lr96 * curv_mod
        th16_m = th16_r * curv_mod
        lr96_max = float(np.max(lr96[g:]))
        lr96m_max = float(np.max(lr96_m[g:]))
        th16m_max = float(np.max(th16_m[g:]))

        y_t = trig if trig >= g else j
        wt = slice(max(g, y_t - 2), min(n, y_t + 4))
        abrupt_at_trig = float(np.max(abrupt_c[wt])) if wt.stop > wt.start else 0.0
        mlp_at_trig = float(np.max(f_mlp[wt])) if wt.stop > wt.start else 0.0
        abrupt_flag = 1.0 if abrupt_at_trig >= 0.85 else 0.0
        slow_flag = 1.0 if (max(lr96m_max / 0.42, th16m_max / 1.50) >= 0.85 and mlp_max < 0.55 and drop1_max < 4.5) else 0.0

        pre_loc = X[max(4, j - 64):j]
        post_loc = X[j + 1:min(n, j + 65)]
        if len(post_loc) < 5:
            post_loc = X[j:n]

        loc_cols = [2, 4, 5, 8, 9, 11, 14, 15, 16]
        pre_m = np.mean(np.abs(pre_loc[:, loc_cols]), axis=0) + 1e-5
        post_m = np.mean(np.abs(post_loc[:, loc_cols]), axis=0) + 1e-5
        loc_log_ratio = np.clip(np.log(post_m / pre_m), -4.0, 4.0)

        at_cols = [2, 3, 4, 5]
        at_pre = np.mean(np.abs(pre_loc[:, at_cols]), axis=0) + 1e-5
        at_j = np.abs(X[j, at_cols]) + 1e-5
        spike_at_j = np.clip(np.log(at_j / at_pre), -3.0, 6.0)
        skew_at_j = float(X[j, 6])
        mshift_at_j = float(X[j, 1])

        def _med_diff(arr, sl_pre, sl_post):
            a = arr[sl_pre]; b = arr[sl_post]
            fa = a[np.isfinite(a)]; fb = b[np.isfinite(b)]
            if fa.size >= 4 and fb.size >= 4:
                return float(np.median(fb) - np.median(fa))
            return 0.0

        sl_pre_loc = slice(max(4, j - 64), j)
        sl_post_loc = slice(j + 1, min(n, j + 65))
        sl_pre_g = slice(4, g)
        sl_post_g = slice(min(j + 4, n - 1), n)

        d_logr_loc = _med_diff(logr, sl_pre_loc, sl_post_loc)
        d_logr_glob = _med_diff(logr, sl_pre_g, sl_post_g)
        d_th8_loc = _med_diff(th8, sl_pre_loc, sl_post_loc)
        d_th16_loc = _med_diff(th16, sl_pre_loc, sl_post_loc)
        d_th16_glob = _med_diff(th16, sl_pre_g, sl_post_g)

        d_th16_imm = _med_diff(th16, sl_pre_loc, slice(j + 1, min(n, j + 16)))
        imm_ratio = float(np.clip(-d_th16_imm / max(-d_th16_glob, 0.25), -0.5, 1.5))

        if lr96_max > 0.12:
            t30 = int(np.argmax(lr96[g:] >= 0.30 * lr96_max))
            t85 = int(np.argmax(lr96[g:] >= 0.85 * lr96_max))
            rise_dur = float(max(t85 - t30, 0) / 100.0)
        else:
            rise_dur = 0.0

        d_gx_asym = abs(_med_diff(X[:, 23], sl_pre_loc, sl_post_g))
        d_gx_skew = abs(_med_diff(X[:, 24], sl_pre_loc, sl_post_g))
        d_gy_asym = abs(_med_diff(X[:, 25], sl_pre_loc, sl_post_g))
        d_flat_top = _med_diff(X[:, 26], sl_pre_loc, sl_post_g)
        d_peak_cnt = _med_diff(X[:, 27], sl_pre_loc, sl_post_loc)

        blunt_mag = max(d_logr_glob, 0.0) + max(lr96m_max, 0.0) + 0.35 * max(-d_th16_loc, 0.0) + max(1.0 - r_curv_end, 0.0)
        step_no_blunt = (mlp_max + 0.25 * drop1_max) / (blunt_mag + 0.35)
        abrupt_x_asym = (mlp_max + 0.2 * drop1_max) * (d_gx_asym + d_gy_asym + 0.25 * d_gx_skew)
        abrupt_x_blunt = (mlp_max + 0.2 * drop1_max) * blunt_mag

        fv = np.concatenate([
            np.array([
                abrupt_flag, slow_flag, mlp_max, mlp_at_trig, abrupt_at_trig,
                drop1_max, step_max, jump0_max, madr2_max, tmpl_max,
                lr96_max, lr96m_max, th16m_max, r_curv_min, r_curv_end,
                skew_at_j, mshift_at_j,
                d_logr_loc, d_logr_glob, d_th8_loc, d_th16_loc, d_th16_glob,
                imm_ratio, rise_dur,
                d_gx_asym, d_gx_skew, d_gy_asym, d_flat_top, d_peak_cnt,
                step_no_blunt, abrupt_x_asym, abrupt_x_blunt,
            ], dtype=np.float64),
            loc_log_ratio,
            spike_at_j,
        ])

        c = self._cls
        xs = np.clip((fv - c["mu"]) / c["sd"], -5.0, 5.0)
        lg = c["W"] @ np.append(xs, 1.0)
        lg -= lg.max()
        e1 = np.exp(lg)
        p_lr = e1 / e1.sum()

        xr = np.clip((fv - c["r_mu"]) / c["r_sd"], -5.0, 5.0)
        diff = c["X_ref"] - xr[None, :]
        K = np.exp(-c["gamma"] * np.sum(diff * diff, axis=1))
        sc_r = K @ c["alpha"]
        sc_r -= sc_r.max()
        e2 = np.exp(4.0 * sc_r)
        p_rbf = e2 / e2.sum()

        b0, b1 = c["blend"]
        p4 = np.maximum(b0 * p_lr + b1 * p_rbf, 1e-9)
        return p4 / p4.sum()

    def step(self, y: int, row_trace: np.ndarray, row_retrace: np.ndarray):
        """Process one incoming scan line strictly causally; return (p_deg, class_probs)."""
        if y != len(self._trace_rows):
            raise ValueError("lines must arrive in order, starting at 0")
        self._trace_rows.append(np.array(row_trace, dtype=np.float32))
        self._retrace_rows.append(np.array(row_retrace, dtype=np.float32))

        z, z_min, sigma, tr_rt_mad = _clean_line(row_trace, row_retrace)
        z_det = z - (self._Xq @ (self._pinv_q @ z))

        # --- Fast inter-line diff stats on z_min ---
        d_raw = z_min - (self._z_min_prev if self._z_min_prev is not None else z_min)
        self._z_min_prev = z_min
        d_med = _fast_median(d_raw)
        v = d_raw - d_med
        v_std = float(np.std(v))
        d_mean_shift = float((float(np.mean(d_raw)) - d_med) / (v_std + 1e-4))
        v_max = float(np.max(np.abs(v)))
        v_mad = float(np.mean(np.abs(v)))
        trim16 = (self.nx // 16) * 16
        v_seg_std = float(np.std(v[:trim16].reshape(16, -1).mean(axis=1)))
        v_skew = float(np.clip(np.mean(v ** 3) / (v_std ** 3 + 1e-6), -8.0, 8.0))
        v_pos_q98 = _fast_q(np.maximum(v, 0.0), 0.98) / max(self._noise_ref, 0.04)

        # Within-line slope & convex curvature stats
        dx = np.diff(z_min)
        cur = -np.diff(dx)
        dx_std = float(np.std(dx))
        cur_std = float(np.std(cur))
        cur_max = float(np.max(cur))
        c_trim = (cur.size // 16) * 16
        cur_blk = cur[:c_trim].reshape(16, -1).max(axis=1)
        cur_blk_mean = float(np.mean(cur_blk))
        cur_blk_q75 = float(np.quantile(cur_blk, 0.75))
        z_std = float(np.std(z_det))
        dx_sat = float(np.mean((dx * dx) / (dx * dx + 0.1)))
        dx_max = float(np.max(np.abs(dx)))

        # Gradient & flat mask
        gx = np.empty_like(z_det)
        gx[1:-1] = 0.5 * (z_det[2:] - z_det[:-2])
        gx[0] = z_det[1] - z_det[0]
        gx[-1] = z_det[-1] - z_det[-2]
        flat_cur = np.abs(gx) < 4.0 * sigma

        q98 = _fast_q(z_det, 0.98)
        q02 = _fast_q(z_det, 0.02)
        relief_nm = max(q98 - q02, 1e-4)
        active = relief_nm > max(6.0 * sigma, 0.35)

        # Stationary-scene template check
        tmpl_pos = 0.0
        if 4 <= y < self.guard:
            z_zero = z_det - _fast_median(z_det)
            self._tmpl_rows.append(z_zero)
            self._clean_reliefs.append(relief_nm)
        elif y == self.guard and len(self._tmpl_rows) >= 50:
            T = np.asarray(self._tmpl_rows, dtype=np.float64)
            self._tmpl_ref = np.median(T, axis=0)
            res_t = np.abs(T - self._tmpl_ref[None, :])
            med_rel = float(np.median(self._clean_reliefs))
            if med_rel > 2.0 and float(np.quantile(res_t, 0.95)) < 0.08 * med_rel:
                self._is_stationary = True
                self._tmpl_noise = max(1.4826 * float(np.median(res_t)), 1.5 * sigma, 0.04)
            self._tmpl_rows.clear()
        if self._is_stationary and self._tmpl_ref is not None and y >= self.guard:
            z_zero = z_det - _fast_median(z_det)
            diff_t = z_zero - self._tmpl_ref
            diff_t -= _robust_offset(diff_t, flat_cur, sigma)
            tmpl_pos = max(_fast_q(np.maximum(diff_t, 0.0), 0.95) / self._tmpl_noise, 0.0)

        # Hemisphere + pore-exit immune persistent step & 0-line jump
        drop1_asym = step_ref_asym = jump0_ref_asym = madr2_ratio = gy_asym = 0.0
        if len(self._z_hist) >= 2:
            z1, z2 = self._z_hist[-1], self._z_hist[-2]
            raw_d1 = z - z1
            d1 = raw_d1 - _robust_offset(raw_d1, self._flat_prev, sigma)
            raw_r2 = z - (2.0 * z1 - z2)
            r2 = raw_r2 - _robust_offset(raw_r2, self._flat_prev, sigma)

            mad_r2 = 1.4826 * _fast_median(np.abs(r2))
            if 4 <= y < self.guard:
                self._clean_mad_r2s.append(mad_r2)
                if len(self._clean_mad_r2s) >= 10:
                    self._noise_ref = max(float(np.median(self._clean_mad_r2s)), 1.75 * sigma, 0.04)

            cur_scale = max(min(mad_r2, 1.5 * self._noise_ref), 0.8 * self._noise_ref, 1.75 * sigma, 0.04)
            madr2_ratio = float(np.log(max(mad_r2, 1e-4) / max(self._noise_ref, 1e-4)))

            d1_c = raw_d1 - _fast_median(raw_d1)
            dp = _fast_q(np.maximum(d1_c, 0.0), 0.98)
            dn = _fast_q(np.maximum(-d1_c, 0.0), 0.98)
            gy_asym = float((dp - dn) / (dp + dn + 2.0 * sigma + 1e-4))

            e0p = np.minimum(np.maximum(d1, 0.0), np.maximum(r2, 0.0)) / cur_scale
            e0n = np.minimum(np.maximum(-d1, 0.0), np.maximum(-r2, 0.0)) / cur_scale
            jump0_ref_asym = float(
                np.log1p(np.maximum(e0p - 3.8, 0.0).sum()) - np.log1p(np.maximum(e0n - 3.8, 0.0).sum())
            )

            if self._r2_prev is not None and self._d1_prev is not None:
                prev_rise = np.maximum(self._d1_prev2, 0.0) if self._d1_prev2 is not None else 0.0
                raw_st_p = np.minimum(
                    np.minimum(np.maximum(self._r2_prev, 0.0), np.maximum(-r2, 0.0)),
                    np.maximum(self._d1_prev, 0.0),
                )
                persist_p = d1 >= -0.45 * np.maximum(self._d1_prev, 0.0) - 2.0 * cur_scale
                st_p = np.where(
                    persist_p,
                    np.maximum(raw_st_p - 1.65 * np.maximum(d1, 0.0) - 0.85 * prev_rise, 0.0),
                    0.0,
                ) / cur_scale

                prev_fall = np.maximum(-self._d1_prev2, 0.0) if self._d1_prev2 is not None else 0.0
                raw_st_n = np.minimum(
                    np.minimum(np.maximum(-self._r2_prev, 0.0), np.maximum(r2, 0.0)),
                    np.maximum(-self._d1_prev, 0.0),
                )
                persist_n = -d1 >= -0.45 * np.maximum(-self._d1_prev, 0.0) - 2.0 * cur_scale
                st_n = np.where(
                    persist_n,
                    np.maximum(raw_st_n - 1.65 * np.maximum(-d1, 0.0) - 0.85 * prev_fall, 0.0),
                    0.0,
                ) / cur_scale

                step_ref_asym = float(
                    np.log1p(np.maximum(st_p - 3.2, 0.0).sum()) - np.log1p(np.maximum(st_n - 3.2, 0.0).sum())
                )
                bp = np.sort(np.maximum(st_p[:trim16] - 3.0, 0.0).reshape(16, -1).sum(axis=1))
                bn = np.sort(np.maximum(st_n[:trim16] - 3.0, 0.0).reshape(16, -1).sum(axis=1))
                drop1_asym = float(np.log1p(bp[:-1].sum()) - np.log1p(bn[:-1].sum()))

            self._d1_prev2 = self._d1_prev
            self._d1_prev = d1
            self._r2_prev = r2

        self._z_hist.append(z)
        self._flat_prev = flat_cur

        # Class morphology features
        qp = _fast_q(np.maximum(gx, 0.0), 0.98)
        qn = _fast_q(np.maximum(-gx, 0.0), 0.98)
        gx_asym = float((qp - qn) / (qp + qn + 2.0 * sigma + 1e-4))
        gs = float(np.std(gx)) + sigma + 1e-4
        gx_skew = float(np.clip(np.mean((gx / gs) ** 3), -5.0, 5.0))

        z_med = _fast_median(z_det)
        q95 = _fast_q(z_det, 0.95)
        raised = z_det > z_med + max(0.35 * (q95 - z_med), 4.0 * sigma)
        if int(raised.sum()) >= 12:
            d2x_raw = np.zeros_like(z_det)
            d2x_raw[1:-1] = z_det[2:] - 2.0 * z_det[1:-1] + z_det[:-2]
            flat_top = float(np.sum(raised & (np.abs(gx) < 2.5 * sigma) & (np.abs(d2x_raw) < 3.0 * sigma)) / int(raised.sum()))
        else:
            flat_top = float("nan")

        detail = z_det - np.convolve(z_det, self._k_bg, mode="same")
        inner = detail[1:-1]
        peak_cnt = float(np.log1p(int(np.sum((inner > detail[:-2]) & (inner > detail[2:]) & (inner > 3.0 * sigma)))))

        x_row = np.array([
            d_med, d_mean_shift, v_std, v_max, v_mad, v_seg_std, v_skew, v_pos_q98,
            dx_std, cur_std, cur_max, cur_blk_mean, cur_blk_q75,
            sigma, z_std, tr_rt_mad, dx_sat, dx_max,
            drop1_asym, step_ref_asym, jump0_ref_asym, madr2_ratio, tmpl_pos,
            gx_asym, gx_skew, gy_asym, flat_top, peak_cnt,
        ], dtype=np.float64)
        self._X_rows.append(x_row)

        # --- Curvature retention ratio ---
        self._cbm_hist.append(cur_blk_mean)
        if y == 99:
            self._cbm_clean_ref = max(float(np.mean(self._cbm_hist[4:100])), 1e-6)
        guard_ok = y >= self.guard
        if guard_ok:
            r_curv = float(np.mean(self._cbm_hist[max(0, y - 63):y + 1])) / self._cbm_clean_ref
            curv_mod = float(np.clip(1.65 - r_curv, 0.15, 1.15))
        else:
            curv_mod = 1.0

        # --- 2-confirmation-line 12-MLP temporal change-point ensemble ---
        f_mlp = 0.0
        if y >= self.guard + 2 and len(self._X_rows) >= 12:
            X_win = np.asarray(self._X_rows[-12:], dtype=np.float64)
            f_mlp = self._eval_mlp(X_win)

        # --- 2-block consistent 2D twin-peak ghost ---
        if y % self._g_decim == 0:
            zd = 0.5 * (z_det[0::2] + z_det[1::2]) if self._g_decim == 2 else z_det
            sm = np.convolve(zd, self._g_sm_k, mode="same")
            pk_pos = np.sqrt(np.maximum(zd - sm - 2.5 * sigma, 0.0))
            self._last_cons_pk = self._push_and_eval_ghost(pk_pos, (y // self._g_decim) % 2 == 0)
        cons_pk = self._last_cons_pk

        # --- Physical sharpness RiseTrackers ---
        logr, th8, th16 = self._apparent_log_r_and_tophat(z_min, sigma)
        lr96_v = self._rt_lr96.update(logr, guard_ok)
        lr48_v = self._rt_lr48.update(logr, guard_ok)
        th16r_v = self._rt_th16.update(-th16 if active else float("nan"), guard_ok)

        # --- Multi-branch onset fusion (V2.1) ---
        sc_map = self._scales
        if guard_ok:
            raw_score = max(
                f_mlp / sc_map["mlp"],
                max(drop1_asym, 0.0) / sc_map["drop1"],
                max(jump0_ref_asym, 0.0) / sc_map["jump0"],
                max(tmpl_pos, 0.0) / sc_map["tmpl"],
                (lr96_v * curv_mod) / sc_map["lr96_mod"],
                (lr48_v * curv_mod) / sc_map["lr48_mod"],
                (th16r_v * curv_mod) / sc_map["th16_mod"],
                max(cons_pk, 0.0) / sc_map["ghost"],
            )
        else:
            raw_score = 0.0

        p_deg = float(raw_score / (raw_score + self._tau_raw)) if raw_score > 0.0 else 0.0

        self._logr_rows.append(logr)
        self._th8_rows.append(th8)
        self._th16_rows.append(th16)
        self._fmlp_rows.append(f_mlp)
        self._lr96_rows.append(lr96_v)
        self._lr48_rows.append(lr48_v)
        self._th16r_rows.append(th16r_v)
        self._raw_scores.append(raw_score)

        if self._trigger_line < 0 and p_deg >= 0.5:
            self._trigger_line = y

        if guard_ok and (y == self.n_lines - 1 or (self._trigger_line >= 0 and (y - self._trigger_line) % 16 == 0)):
            self._cached_p4 = self._predict_damaged_probs_v4()

        probs = np.empty(N_CLASSES, dtype=np.float64)
        probs[0] = 1.0 - p_deg
        probs[1:] = p_deg * self._cached_p4
        probs = np.maximum(probs, 0.0)
        probs /= probs.sum()
        return p_deg, probs

    # -----------------------------------------------------------------------
    # Non-causal post-scan tip-sample contact reconstruction (finalize)
    # -----------------------------------------------------------------------

    def _level_image(self) -> np.ndarray:
        ny = len(self._trace_rows)
        z = np.empty((ny, self.nx), dtype=np.float64)
        for y in range(ny):
            z[y], _, _, _ = _clean_line(self._trace_rows[y], self._retrace_rows[y])
        steps = np.median(np.diff(z, axis=0), axis=1)
        z[1:] -= np.cumsum(steps)[:, None]

        sy = max(1, ny // 128)
        sx = max(1, self.nx // 128)
        zg = z[::sy, ::sx]
        yy = np.linspace(-1.0, 1.0, ny)[::sy]
        xx = np.linspace(-1.0, 1.0, self.nx)[::sx]
        XX, YY = np.meshgrid(xx, yy)
        A = np.column_stack([
            np.ones(XX.size), XX.ravel(), XX.ravel() ** 2,
            YY.ravel(), YY.ravel() ** 2, (XX * YY).ravel(),
        ])
        b = zg.ravel()
        keep = np.ones(b.size, dtype=bool)
        coef = np.zeros(6)
        for _ in range(4):
            if int(keep.sum()) < 64:
                keep[:] = True
                break
            coef, *_ = np.linalg.lstsq(A[keep], b[keep], rcond=None)
            err = b - A @ coef
            med = float(np.median(err[keep]))
            mad = 1.4826 * float(np.median(np.abs(err[keep] - med))) + 1e-6
            keep = np.abs(err - med) < 2.5 * mad

        x_full = np.linspace(-1.0, 1.0, self.nx)
        y_full = np.linspace(-1.0, 1.0, ny)
        bg_x = coef[0] + coef[1] * x_full + coef[2] * (x_full ** 2)
        bg_y = coef[3] * y_full + coef[4] * (y_full ** 2)
        z -= bg_x[None, :] + bg_y[:, None] + coef[5] * np.outer(y_full, x_full)
        return z

    def _refined_onset(self) -> int:
        trig = self._trigger_line
        if trig < 0:
            return -1
        f_mlp = np.asarray(self._fmlp_rows, dtype=np.float64)
        g = self.guard
        if len(f_mlp) > g + 2 and float(np.max(f_mlp[g + 2:])) >= 0.55:
            return max(g, int(np.argmax(f_mlp[g + 2:])) + g)
        return max(g, trig - 1)

    def _reconstruct_radius(self, pred_cls: int) -> np.ndarray:
        n = len(self._logr_rows)
        radius = np.full(n, self.r0, dtype=np.float64)
        trig = self._trigger_line
        if trig < 0 or pred_cls in (0, 3):
            return radius

        lr = np.asarray(self._logr_rows, dtype=np.float64)
        pre_end = max(self.guard, min(trig, 220))
        pre = lr[4:pre_end]
        pre_fin = pre[np.isfinite(pre)]
        if pre_fin.size < 8:
            if pred_cls == 2:
                radius[self._refined_onset():] = 16.0
            return radius

        if pred_cls == 2:
            y0 = self._refined_onset()
            ref_r = float(np.exp(np.quantile(pre_fin, 0.25)))
            post = lr[y0:]
            post_fin = post[np.isfinite(post)]
            if post_fin.size >= 5:
                post_r = float(np.exp(np.quantile(post_fin, 0.25)))
                r_hat = float(np.clip(self.r0 + 1.10 * max(post_r - ref_r, 0.0), self.r0, 42.0))
            else:
                r_hat = 18.0
            radius[y0:] = r_hat
            return radius

        half = 32
        est = np.full(n, np.nan, dtype=np.float64)
        for y in range(n):
            blk = lr[max(0, y - half):min(n, y + half + 1)]
            fin = blk[np.isfinite(blk)]
            if fin.size >= 12:
                est[y] = float(np.exp(np.quantile(fin, 0.25)))

        clean_est = est[4:max(self.guard, min(trig - 32, 200))]
        clean_est = clean_est[np.isfinite(clean_est)]
        ref_r = float(np.quantile(clean_est, 0.50)) if clean_est.size >= 8 else float(np.exp(np.quantile(pre_fin, 0.35)))

        y0_est = max(self.guard, trig - 85)
        for y in range(min(trig, n - 1), self.guard - 1, -1):
            if np.isfinite(est[y]) and (est[y] - ref_r) <= 0.4:
                y0_est = y
                break

        post_r = est[y0_est:]
        fin_idx = np.flatnonzero(np.isfinite(post_r))
        if fin_idx.size >= 2:
            interp = np.interp(np.arange(post_r.size), fin_idx, post_r[fin_idx])
        elif fin_idx.size == 1:
            interp = np.full(post_r.size, post_r[fin_idx[0]])
        else:
            interp = np.full(post_r.size, ref_r)

        extra = np.maximum(1.05 * (interp - ref_r), 0.0)
        radius[y0_est:] = np.clip(self.r0 + _isotonic_increasing(extra), self.r0, 36.0)
        return radius

    def _estimate_double_tip_offset(self, z: np.ndarray, y0: int):
        ny, nx = z.shape
        if ny - y0 < 40:
            return None
        post = z[y0:]
        med = float(np.median(post))
        mad = 1.4826 * float(np.median(np.abs(post - med))) + 0.05
        fg = np.maximum(post - med - 2.5 * mad, 0.0)
        if float(np.mean(fg > 0)) < 0.005:
            return None

        h_p, w_p = fg.shape
        nh = 1 << int(np.ceil(np.log2(h_p + 64)))
        nw = 1 << int(np.ceil(np.log2(w_p)))
        F = np.fft.rfft2(fg, s=(nh, nw))
        ac = np.fft.irfft2(F * np.conj(F), s=(nh, nw))
        ac /= (ac[0, 0] + 1e-9)

        max_lag = int(np.ceil(42.0 / self.pitch))
        best_score = 0.0
        best_lag = None
        for dv in range(-max_lag, max_lag + 1):
            for du in range(-max_lag, max_lag + 1):
                r = np.hypot(du * self.pitch, dv * self.pitch)
                if r < 5.0 or r > 42.0:
                    continue
                v = float(ac[dv % nh, du % nw])
                vm = float(ac[int(round(0.5 * dv)) % nh, int(round(0.5 * du)) % nw])
                if v - vm > best_score:
                    best_score = v - vm
                    best_lag = (du, dv)
        if best_lag is None or best_score < 0.12:
            return None
        du, dv = best_lag

        def est_dz(u, v):
            y_lo, y_hi = max(0, -v), min(h_p, h_p - v)
            x_lo, x_hi = max(0, -u), min(w_p, w_p - u)
            if y_lo >= y_hi or x_lo >= x_hi:
                return 99.0, 0.0
            a = post[y_lo:y_hi, x_lo:x_hi]
            b = post[y_lo + v:y_hi + v, x_lo + u:x_hi + u]
            tall = (a > med + max(4.0 * mad, 1.5)) & (b > med + 0.5 * mad)
            if int(tall.sum()) < 30:
                return 99.0, 0.0
            diffs = a[tall] - b[tall]
            dz = float(np.median(diffs))
            return dz, float(np.mean(np.abs(diffs - dz) < 0.6))

        dz1, in1 = est_dz(du, dv)
        dz2, in2 = est_dz(-du, -dv)
        if 0.0 <= dz1 <= 3.2 and in1 >= in2 and in1 > 0.25:
            return du, dv, dz1
        if 0.0 <= dz2 <= 3.2 and in2 > 0.25:
            return -du, -dv, dz2
        return None

    def _blind_tip_2d(self, z_post: np.ndarray):
        decim = 2 if self.pitch < 2.0 else 1
        step = self.pitch * decim
        img = z_post[::decim, ::decim] if decim > 1 else z_post
        ny, nx = img.shape
        h = int(min(max(4, round(55.0 / step)), min(ny, nx) // 4))
        if ny < 2 * h + 10 or nx < 2 * h + 10:
            return None
        med = float(np.median(img))
        mad = 1.4826 * float(np.median(np.abs(img - med))) + 0.05
        loc_max = maximum_filter(img, size=3)
        is_pk = (img == loc_max) & (img > med + max(4.0 * mad, 0.8))
        is_pk[:h, :] = False; is_pk[-h:, :] = False
        is_pk[:, :h] = False; is_pk[:, -h:] = False
        ys, xs = np.nonzero(is_pk)
        if ys.size < 15:
            return None
        if ys.size > 400:
            top = np.argpartition(img[ys, xs], -400)[-400:]
            ys, xs = ys[top], xs[top]
        ksize = 2 * h + 1
        patches = np.empty((ys.size, ksize, ksize), dtype=np.float64)
        for idx, (py, px) in enumerate(zip(ys, xs)):
            patches[idx] = img[py - h:py + h + 1, px - h:px + h + 1] - img[py, px]
        T_nom = _cone_sphere_kernel(self.r0, step, max(float(np.ptp(img)), 20.0), self.alpha)
        T_floor = np.full((ksize, ksize), -1e6, dtype=np.float64)
        hn = T_nom.shape[0] // 2
        hh = min(h, hn)
        T_floor[h - hh:h + hh + 1, h - hh:h + hh + 1] = T_nom[hn - hh:hn + hh + 1, hn - hh:hn + hh + 1]
        T_est = np.minimum(np.quantile(patches, 0.04, axis=0) + 0.5, 0.0)
        T_est[h, h] = 0.0
        T_est = np.maximum(T_est, T_floor)
        return T_est, decim

    def finalize(self) -> dict:
        pred_cls = 0 if self._trigger_line < 0 else (1 + int(np.argmax(self._cached_p4)))
        radius = self._reconstruct_radius(pred_cls)
        z = self._level_image()
        depth = min(14.0, float(np.ptp(z)))
        if depth <= 0.0:
            return {"tip_radius_per_line": radius.astype(np.float32), "surface": z.astype(np.float32)}

        tip = np.maximum(radius, self.r0)
        tip = self.r0 * 1.2 ** np.round(np.log(tip / self.r0) / np.log(1.2))
        surf = _erode_rows(z, tip, self.pitch, depth, self.alpha)

        if self._trigger_line >= 0 and pred_cls in (3, 4):
            y0 = self._refined_onset()
            if pred_cls == 3:
                off = self._estimate_double_tip_offset(z, y0)
                if off is not None:
                    du, dv, dz = off
                    ny, nx = surf.shape
                    y_lo, y_hi = max(y0, -dv), min(ny, ny - dv)
                    x_lo, x_hi = max(0, -du), min(nx, nx - du)
                    if y_lo < y_hi and x_lo < x_hi:
                        cand = z[y_lo + dv:y_hi + dv, x_lo + du:x_hi + du] + (dz + 0.2)
                        np.minimum(surf[y_lo:y_hi, x_lo:x_hi], cand, out=surf[y_lo:y_hi, x_lo:x_hi])
            elif pred_cls == 4:
                bt = self._blind_tip_2d(z[y0:])
                if bt is not None:
                    T_hat, decim = bt
                    if decim == 1:
                        np.minimum(surf[y0:], grey_erosion(z[y0:], structure=T_hat, mode="nearest"), out=surf[y0:])
                    else:
                        z_sub = z[y0::2, ::2]
                        delta_sub = z_sub - grey_erosion(z_sub, structure=T_hat, mode="nearest")
                        ny_p, nx_p = surf[y0:].shape
                        delta_full = np.repeat(np.repeat(delta_sub, 2, axis=0), 2, axis=1)[:ny_p, :nx_p]
                        np.minimum(surf[y0:], z[y0:] - delta_full, out=surf[y0:])

        return {
            "tip_radius_per_line": radius.astype(np.float32),
            "surface": surf.astype(np.float32),
        }
