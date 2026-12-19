# -*- coding: utf-8 -*-
"""Deterministic causal physics fast-step expert for Challenge 3.10.

Strictly causal (uses rows <= y), NumPy + standard library, deterministic.
Per line y:
  * preprocess: off = median(T-R); z = min(T, R+off) contact profile; avg = (T+R)/2.
    Each row is median-centered; optional quadratic x-detrending in x (tilt/bow/offset)
    is off by default for the final score to match the cached fsn_* features
    (detrend=False, as used for all train selection).
  * row differences: d1 = det_y - det_{y-1}; r2 = det_y - 2 det_{y-1} + det_{y-2};
    d1 is centered by the median of relative differences over flat pixels of row y-1
    (|d_x det_{y-1}| <= 4 * robust scale; fallback median over all pixels).
  * noise scale kappa from baseline rows 4..102 and trailing 64-row medians:
    kappa2 = max(1.4826*median|r2|, 1.75*sigma_y, 0.04);
    kappaJ = max(1.4826*median|J|, 1.5*sigma_y, 0.04).
    'base' = frozen at line 102, 'comb' = max(base, trailing), 'roll' = trailing.
  * 0-line evidence Z0 = log1p(sum max(e+ - a0,0)) - log1p(sum max(e- - a0,0)),
    e+ = min(max(d1,0), max(r2,0))/kappa2 (negative analogue e-).
    Variants: full row, 16-block drop-largest-block, previous-row edge-gated.
  * 1-line confirmation Z1 (candidate c = y-1 confirmed by row y):
    J = d1_c - 0.5*(d1_{c-1} + d1_{c+1}) (second-difference innovation, noise
    sqrt(5)*sigma); shape min(max(J,0), max(d1_c,0), max(r2_c,0)); persistence
    d1_{c+1} >= -0.45*max(d1_c,0) - 2*kappa1; log1p excess above a1 minus
    negative analogue; full / block-drop / edge-gated variants.
  * self-reference to the scan's own earlier max excluding the last 4 rows:
    R(y) = Z(y) / (max_{t<=y-4} Z(t) + c0); guard y >= 103.
  * expert_abrupt-style s_abrupt = min(gm(v_diff), gm(v_mass)) record-ratio spike
    (optional, off by default in the final score).

FINAL FROZEN SCORE (selected on TRAIN clean + TRAIN pre-onset only; never on val):
  S1(y) = lpPg(avg,Z1,comb,gate) - 1.5 * lpNg(avg,Z1,comb,gate), gated by
          npos(avg,Z1) >= 50;  floored at 0.
  S0(y) = lpPg(z,Z0,comb,gate) - 2.0 * lpNg(z,Z0,comb,gate), gated by
          npos(z,Z0) >= 50;  floored at 0.
  raw(y) = max(S1(y), S0(y), 0) for y >= 109 (warmup 103 + early-onset guard
           of 6 rows), else 0.
  p(y)   = 0 for raw <= 0;  p(y) = 1 - exp(-raw / 1.0) for raw > 0.
  Train-only strict calibration (0 clean FA, <=1 pre-onset alarm):
  tau_train = nextafter(0.6078877663508968, inf) = 0.6078877663508969
  (clean peak = scan_train_118 y=254; pre-onset peak = scan_train_005 y=816
   raw 2.267, which causes the single premature trigger at tau_train).

step(y, row_trace, row_retrace) -> dict of scores; 'raw' is the frozen raw
score and 'p' its monotone probability-like map in [0, 1] (p=0 for y<103).
"""
import math
from collections import deque
from bisect import insort, bisect_left

import numpy as np

_DET_CACHE = {}
_EPS = 1e-9

# ---- frozen final-score constants (selected on TRAIN clean + TRAIN pre-onset only) ----
BETA_Z1_AVG = 1.5      # negative-jump asymmetry weight for avg-channel Z1 (1-line innovation)
NMIN_Z1_AVG = 50.0     # minimum supporting pixel count (base kappa) for avg Z1
BETA_Z0_Z = 2.0        # negative-jump asymmetry weight for z-channel Z0 (0-line evidence)
NMIN_Z0_Z = 50.0       # minimum supporting pixel count (base kappa) for z Z0
SCORE_START = 109      # warmup 103 + 6-row early-onset guard (discard rows 103..108)
P_LAMBDA = 1.0         # p = 1 - exp(-raw / P_LAMBDA) for raw > 0, else 0
TAU_TRAIN_STRICT = 0.6078877663508969  # nextafter(train clean peak 0.6078877663508968, inf)
P_TAU_TRAIN_STRICT = 0.45550024509429937  # nextafter(float32 p at tau_train_strict, inf)


def _basis(nx):
    got = _DET_CACHE.get(nx)
    if got is None:
        x = np.linspace(-1.0, 1.0, nx)
        B = np.stack([np.ones(nx), x, x * x], axis=1)
        pinv = np.linalg.pinv(B)
        got = (np.ascontiguousarray(B), np.ascontiguousarray(pinv),
               np.ascontiguousarray(B.T), np.ascontiguousarray(pinv.T))
        _DET_CACHE[nx] = got
    return got


def _med(a):
    """Median of a 1-D array via np.partition (fast, no nan handling)."""
    n = a.size
    if n == 0:
        return 0.0
    k = n >> 1
    if n & 1:
        return float(np.partition(a, k)[k])
    p = np.partition(a, (k - 1, k))
    return 0.5 * float(p[k - 1] + p[k])


def _rscale0(a):
    """1.4826 * median(|a|) for zero-centered residual arrays."""
    return 1.4826 * _med(np.abs(a))


def _grad_central(a):
    g = np.empty_like(a)
    if a.size > 2:
        g[1:-1] = 0.5 * (a[2:] - a[:-2])
    g[0] = a[1] - a[0]
    g[-1] = a[-1] - a[-2]
    return g


def _median_sorted(sl):
    n = len(sl)
    if n == 0:
        return 0.0
    if n & 1:
        return sl[n >> 1]
    return 0.5 * (sl[(n >> 1) - 1] + sl[n >> 1])


class _Win:
    __slots__ = ("W", "vals", "sorted")

    def __init__(self, W):
        self.W = int(W)
        self.vals = deque()
        self.sorted = []

    def push(self, v):
        self.vals.append(v)
        insort(self.sorted, v)
        if len(self.vals) > self.W:
            old = self.vals.popleft()
            self.sorted.pop(bisect_left(self.sorted, old))

    def median(self):
        return _median_sorted(self.sorted)


def _gm_spike(v, runmax_prev, prev_vals, k, cap):
    if runmax_prev <= 0.0 or len(prev_vals) < k:
        return 0.0
    rat = v / (runmax_prev + _EPS)
    pm = max(list(prev_vals)[-k:])
    sp = v / (pm + _EPS)
    if rat > 1.0 and sp > 1.0:
        return math.sqrt(rat * min(sp, cap))
    return 0.0


class FastStep:
    """Per-line causal fast-step expert. Call step(y, row_trace, row_retrace) in order."""

    def __init__(self, scan_info=None, cfg=None):
        si = scan_info or {}
        c = dict(a0=3.8, a1=3.8, warmup=103, nblk=16, W=64,
                 channels=("z", "avg"), edge_mult=4.0, sigma_floor=0.01,
                 kappas=("comb",), variants=("gate",),
                 s_abrupt=False, sa_k=2, sa_cap=3.0,
                 beta_z1=BETA_Z1_AVG, nmin_z1=NMIN_Z1_AVG,
                 beta_z0=BETA_Z0_Z, nmin_z0=NMIN_Z0_Z,
                 score_start=SCORE_START, p_lambda=P_LAMBDA, detrend=False)
        if cfg:
            c.update(cfg)
        self.cfg = c
        self.nx = int(si.get("n_columns", 1024))
        self.pitch = float(si.get("pixel_size_nm", 1.0))
        self.warmup = int(c["warmup"])
        self.nblk = int(c["nblk"])
        self.W = int(c["W"])
        self.a0 = float(c["a0"])
        self.a1 = float(c["a1"])
        self.channels = tuple(c["channels"])
        self.kappas = tuple(c["kappas"])
        self.variants = tuple(c["variants"])
        self.edge_mult = float(c["edge_mult"])
        self.beta_z1 = float(c["beta_z1"])
        self.nmin_z1 = float(c["nmin_z1"])
        self.beta_z0 = float(c["beta_z0"])
        self.nmin_z0 = float(c["nmin_z0"])
        self.score_start = int(c["score_start"])
        self.p_lambda = float(c["p_lambda"])
        self.detrend = bool(c["detrend"])
        self._B, self._pinv, self._Bt, self._pinvT = _basis(self.nx)
        b = max(1, self.nx // self.nblk)
        self._blk_idx = np.arange(0, self.nx, b, dtype=np.int64)
        self.y = -1
        self.st = {}
        for ch in self.channels:
            self.st[ch] = dict(prev1=None, prev2=None, d1_prev1=None, d1_prev2=None,
                               r2_prev1=None,
                               m1_win=_Win(self.W), m2_win=_Win(self.W), mJ_win=_Win(self.W),
                               m1_base=0.0, m2_base=0.0, mJ_base=0.0, sig_base=0.0,
                               buf_m1=[], buf_m2=[], buf_mJ=[], buf_sig=[])
        self.sa_on = bool(c["s_abrupt"])
        if self.sa_on:
            self.sa_prev = None
            self.sa_runmax = {"diff": 0.0, "mass": 0.0}
            self.sa_hist = {"diff": deque(maxlen=int(c["sa_k"]) + 1),
                            "mass": deque(maxlen=int(c["sa_k"]) + 1)}
            self.sa_k = int(c["sa_k"])
            self.sa_cap = float(c["sa_cap"])
            self.sa_prev_det = None
        self.last = {}

    # ---------------- helpers ----------------
    def _center(self, d, flat, nflat):
        if nflat >= 64 and nflat < 0.85 * d.size:
            return d - _med(d[flat])
        return d - _med(d)

    def _blk(self, ex):
        blk = np.add.reduceat(ex, self._blk_idx)
        tot = float(blk.sum())
        return tot, tot - float(blk.max())

    # ---------------- main per-line step ----------------
    def step(self, y, row_trace, row_retrace):
        tr = np.asarray(row_trace, dtype=np.float64)
        rt = np.asarray(row_retrace, dtype=np.float64)
        nx = tr.size
        y = int(y)
        out = {"y": y}
        diff = tr - rt
        off = _med(diff)
        sig = 1.4826 * _med(np.abs(diff - off)) / 1.4142135623730951
        if sig < self.cfg["sigma_floor"]:
            sig = self.cfg["sigma_floor"]
        out["sig"] = sig
        active = y >= self.warmup
        rows = {"z": np.minimum(tr, rt + off), "avg": 0.5 * (tr + rt)}
        for ch in self.channels:
            if self.detrend:
                det = rows[ch] - self._B @ (self._pinv @ rows[ch])
                det -= _med(det)
            else:
                # fsn-cache convention: median-centering only (no quadratic detrend)
                det = rows[ch] - _med(rows[ch])
            st = self.st[ch]
            prev1 = st["prev1"]
            if prev1 is None:
                st["prev1"] = det
                self._emit_zero(out, ch)
                continue
            # gradient / flat-edge mask of previous row
            g = _grad_central(prev1)
            gs = 1.4826 * _med(np.abs(g)) + 1e-9
            flat = np.abs(g) <= self.edge_mult * gs
            nflat = int(flat.sum())
            edge = ~flat
            st["flat"] = flat; st["edge"] = edge
            # d1, r2 (d1 centered on flat pixels of previous row; r2 built from centered d1 concept)
            d1 = self._center(det - prev1, flat, nflat)
            prev2 = st["prev2"]
            if prev2 is not None:
                r2 = det - 2.0 * prev1 + prev2
                r2 -= _med(r2)
            else:
                r2 = None
            # J innovation at candidate c=y-1
            if st["d1_prev2"] is not None:
                J = st["d1_prev1"] - 0.5 * (st["d1_prev2"] + d1)
                J -= _med(J)
            else:
                J = None
            # per-row robust scales
            m1 = _rscale0(d1)
            m2 = _rscale0(r2) if r2 is not None else 0.0
            mJ = _rscale0(J) if J is not None else 0.0
            if 4 <= y <= 102:
                st["buf_m1"].append(m1); st["buf_m2"].append(m2)
                st["buf_mJ"].append(mJ); st["buf_sig"].append(sig)
                if y == 102:
                    st["m1_base"] = _med(np.asarray(st["buf_m1"]))
                    st["m2_base"] = _med(np.asarray(st["buf_m2"]))
                    st["mJ_base"] = _med(np.asarray(st["buf_mJ"]))
                    st["sig_base"] = _med(np.asarray(st["buf_sig"]))
            if not active or r2 is None:
                # trailing-noise windows hold rows strictly before the current row
                # (matches batch_features._rolling_prior: prior W rows ending at y-1)
                if y > 4:
                    st["m1_win"].push(m1); st["m2_win"].push(m2); st["mJ_win"].push(mJ)
                self._push_state(st, det, d1, r2 if r2 is not None else np.zeros(nx), J)
                self._emit_zero(out, ch)
                continue
            sb = st["sig_base"]
            k2_base = max(st["m2_base"], 1.75 * sb, 0.04)
            k2_roll = max(st["m2_win"].median(), 1.75 * sig, 0.04)
            k1_base = max(st["m1_base"], 1.0 * sb, 0.03)
            k1_roll = max(st["m1_win"].median(), 1.0 * sig, 0.03)
            kJ_base = max(st["mJ_base"], 1.5 * sb, 0.04)
            kJ_roll = max(st["mJ_win"].median(), 1.5 * sig, 0.04)
            kv = {"base": (k2_base, kJ_base, k1_base),
                  "comb": (max(k2_base, k2_roll), max(kJ_base, kJ_roll), max(k1_base, k1_roll)),
                  "roll": (k2_roll, kJ_roll, k1_roll)}
            if y > 4:
                st["m1_win"].push(m1); st["m2_win"].push(m2); st["mJ_win"].push(mJ)
            out[ch + "_k2"] = kv["comb"][0]; out[ch + "_kJ"] = kv["comb"][1]
            posd1 = np.maximum(d1, 0.0); negd1 = np.maximum(-d1, 0.0)
            posr2 = np.maximum(r2, 0.0); negr2 = np.maximum(-r2, 0.0)
            want = self.variants
            # npos/nneg counts follow the cached fsn convention: they are computed
            # with the BASE kappa (batch_features emits them in its kn == "base" branch).
            k2b, kJb, k1b = kv["base"]
            invb = 1.0 / k2b
            epos_b = np.minimum(posd1, posr2) * invb
            eneg_b = np.minimum(negd1, negr2) * invb
            out[f"{ch}_Z0_npos"] = float((epos_b > self.a0).sum())
            out[f"{ch}_Z0_nneg"] = float((eneg_b > self.a0).sum())
            if J is not None:
                d1p0 = st["d1_prev1"]; r2p0 = st["r2_prev1"]
                if r2p0 is None:
                    r2p0 = np.zeros(nx)
                invJb = 1.0 / kJb
                pers_pb = d1 >= (-0.45 * np.maximum(d1p0, 0.0) - 2.0 * k1b)
                pers_nb = d1 <= (0.45 * np.maximum(-d1p0, 0.0) + 2.0 * k1b)
                jposb = np.minimum(np.minimum(np.maximum(J, 0.0), np.maximum(d1p0, 0.0)),
                                   np.maximum(r2p0, 0.0))
                jnegb = np.minimum(np.minimum(np.maximum(-J, 0.0), np.maximum(-d1p0, 0.0)),
                                   np.maximum(-r2p0, 0.0))
                out[f"{ch}_Z1_npos"] = float((jposb * pers_pb * invJb > self.a1).sum())
                out[f"{ch}_Z1_nneg"] = float((jnegb * pers_nb * invJb > self.a1).sum())
            for kn in self.kappas:
                k2, kJ, k1 = kv[kn]
                # ---------- Z0 ----------
                inv = 1.0 / k2
                epos = np.minimum(posd1, posr2) * inv
                eneg = np.minimum(negd1, negr2) * inv
                P = np.maximum(epos - self.a0, 0.0)
                N = np.maximum(eneg - self.a0, 0.0)
                if "full" in want:
                    fP, _ = self._blk(P); fN, _ = self._blk(N)
                    out[f"{ch}_Z0_{kn}_lpP"] = math.log1p(fP); out[f"{ch}_Z0_{kn}_lpN"] = math.log1p(fN)
                if "drop" in want:
                    _, dP = self._blk(P); _, dN = self._blk(N)
                    out[f"{ch}_Z0_{kn}_lpPd"] = math.log1p(dP); out[f"{ch}_Z0_{kn}_lpNd"] = math.log1p(dN)
                if "gate" in want:
                    fP, _ = self._blk(P * edge); fN, _ = self._blk(N * edge)
                    out[f"{ch}_Z0_{kn}_lpPg"] = math.log1p(fP); out[f"{ch}_Z0_{kn}_lpNg"] = math.log1p(fN)
                if kn == "base":
                    inv1 = 1.0 / k2
                    P1 = np.maximum(posd1 * inv1 - self.a0, 0.0); N1 = np.maximum(negd1 * inv1 - self.a0, 0.0)
                    fP, _ = self._blk(P1); fN, _ = self._blk(N1)
                    out[f"{ch}_Z0_d1_lpP"] = math.log1p(fP); out[f"{ch}_Z0_d1_lpN"] = math.log1p(fN)
                    P2 = np.maximum(posr2 * inv1 - self.a0, 0.0); N2 = np.maximum(negr2 * inv1 - self.a0, 0.0)
                    fP, _ = self._blk(P2); fN, _ = self._blk(N2)
                    out[f"{ch}_Z0_r2_lpP"] = math.log1p(fP); out[f"{ch}_Z0_r2_lpN"] = math.log1p(fN)
                # ---------- Z1 (J at candidate c=y-1) ----------
                if J is not None:
                    d1p = st["d1_prev1"]; r2p = st["r2_prev1"]
                    if r2p is None:
                        r2p = np.zeros(nx)
                    invJ = 1.0 / kJ
                    pers_p = d1 >= (-0.45 * np.maximum(d1p, 0.0) - 2.0 * k1)
                    pers_n = d1 <= (0.45 * np.maximum(-d1p, 0.0) + 2.0 * k1)
                    jpos = np.minimum(np.minimum(np.maximum(J, 0.0), np.maximum(d1p, 0.0)),
                                      np.maximum(r2p, 0.0))
                    jneg = np.minimum(np.minimum(np.maximum(-J, 0.0), np.maximum(-d1p, 0.0)),
                                      np.maximum(-r2p, 0.0))
                    P1 = np.maximum(jpos * pers_p * invJ - self.a1, 0.0)
                    N1 = np.maximum(jneg * pers_n * invJ - self.a1, 0.0)
                    if "full" in want:
                        fP, _ = self._blk(P1); fN, _ = self._blk(N1)
                        out[f"{ch}_Z1_{kn}_lpP"] = math.log1p(fP); out[f"{ch}_Z1_{kn}_lpN"] = math.log1p(fN)
                    if "drop" in want:
                        _, dP = self._blk(P1); _, dN = self._blk(N1)
                        out[f"{ch}_Z1_{kn}_lpPd"] = math.log1p(dP); out[f"{ch}_Z1_{kn}_lpNd"] = math.log1p(dN)
                    if "gate" in want:
                        fP, _ = self._blk(P1 * edge); fN, _ = self._blk(N1 * edge)
                        out[f"{ch}_Z1_{kn}_lpPg"] = math.log1p(fP); out[f"{ch}_Z1_{kn}_lpNg"] = math.log1p(fN)
                    if kn == "base":
                        ju = np.maximum(J * invJ - self.a1, 0.0)
                        jd = np.maximum(-J * invJ - self.a1, 0.0)
                        fP, _ = self._blk(ju); fN, _ = self._blk(jd)
                        out[f"{ch}_Z1_Ju_lpP"] = math.log1p(fP); out[f"{ch}_Z1_Ju_lpN"] = math.log1p(fN)
                        jp2 = np.minimum(np.minimum(np.maximum(J, 0.0), np.maximum(d1p, 0.0)),
                                         np.maximum(r2p, 0.0))
                        jn2 = np.minimum(np.minimum(np.maximum(-J, 0.0), np.maximum(-d1p, 0.0)),
                                         np.maximum(-r2p, 0.0))
                        P2 = np.maximum(jp2 * invJ - self.a1, 0.0); N2 = np.maximum(jn2 * invJ - self.a1, 0.0)
                        fP, _ = self._blk(P2); fN, _ = self._blk(N2)
                        out[f"{ch}_Z1_NP_lpP"] = math.log1p(fP); out[f"{ch}_Z1_NP_lpN"] = math.log1p(fN)
            self._push_state(st, det, d1, r2, J)
        if self.sa_on:
            out.update(self._step_sa(y, tr, rt, rows["avg"]))
        self._final_score(y, out)
        self.y = y
        self.last = out
        return out

    def _push_state(self, st, det, d1, r2, J):
        st["prev2"] = st["prev1"]; st["prev1"] = det
        st["d1_prev2"] = st["d1_prev1"]; st["d1_prev1"] = d1
        st["r2_prev1"] = r2

    def _emit_zero(self, out, ch):
        for kn in self.kappas:
            for s in ("Z0", "Z1"):
                for suf in ("lpP", "lpN", "lpPd", "lpNd", "lpPg", "lpNg"):
                    out[f"{ch}_{s}_{kn}_{suf}"] = 0.0
            out[f"{ch}_Z0_npos"] = 0.0; out[f"{ch}_Z0_nneg"] = 0.0
            out[f"{ch}_Z1_npos"] = 0.0; out[f"{ch}_Z1_nneg"] = 0.0
        out[f"{ch}_Z0_d1_lpP"] = 0.0; out[f"{ch}_Z0_d1_lpN"] = 0.0
        out[f"{ch}_Z0_r2_lpP"] = 0.0; out[f"{ch}_Z0_r2_lpN"] = 0.0
        out[f"{ch}_Z1_Ju_lpP"] = 0.0; out[f"{ch}_Z1_Ju_lpN"] = 0.0
        out[f"{ch}_Z1_NP_lpP"] = 0.0; out[f"{ch}_Z1_NP_lpN"] = 0.0
        out[f"{ch}_k2"] = 0.0; out[f"{ch}_kJ"] = 0.0

    def _step_sa(self, y, tr, rt, avg):
        """expert_abrupt-style s_abrupt on avg / min / trace detrended rows."""
        rows3 = np.stack([avg, np.minimum(tr, rt), tr], axis=0)
        det = rows3 - (rows3 @ self._pinvT) @ self._Bt
        for i in range(3):
            det[i] -= _med(det[i])
        out = {}
        res = {"s_abrupt": 0.0, "s_diff": 0.0, "s_mass": 0.0, "v_diff": 0.0, "v_mass": 0.0}
        if self.sa_prev_det is not None:
            inv_n = 1.0 / det.shape[1]
            vl = []
            for i in range(3):
                pos = np.maximum(det[i] - self.sa_prev_det[i], 0.0)
                vl.append(math.sqrt(float(np.dot(pos, pos)) * inv_n))
                if i == 0:
                    v_mass = float(pos.sum()) * inv_n
            v_diff = (vl[0] + vl[1] + vl[2]) / 3.0
            res["v_diff"] = v_diff; res["v_mass"] = v_mass
            if y >= self.warmup - 1:
                res["s_diff"] = _gm_spike(v_diff, self.sa_runmax["diff"], self.sa_hist["diff"],
                                          self.sa_k, self.sa_cap)
                res["s_mass"] = _gm_spike(v_mass, self.sa_runmax["mass"], self.sa_hist["mass"],
                                          self.sa_k, self.sa_cap)
                res["s_abrupt"] = min(res["s_diff"], res["s_mass"])
            self.sa_runmax["diff"] = max(self.sa_runmax["diff"], v_diff)
            self.sa_runmax["mass"] = max(self.sa_runmax["mass"], v_mass)
            self.sa_hist["diff"].append(v_diff); self.sa_hist["mass"].append(v_mass)
        self.sa_prev_det = det
        out.update(res)
        return out

    def _final_score(self, y, out):
        """Frozen final fast-step score (see module docstring)."""
        if y < self.warmup:
            out["raw"] = 0.0
            out["p"] = 0.0
            return
        s1 = out.get("avg_Z1_comb_lpPg", 0.0) - self.beta_z1 * out.get("avg_Z1_comb_lpNg", 0.0)
        if out.get("avg_Z1_npos", 0.0) < self.nmin_z1:
            s1 = 0.0
        s0 = out.get("z_Z0_comb_lpPg", 0.0) - self.beta_z0 * out.get("z_Z0_comb_lpNg", 0.0)
        if out.get("z_Z0_npos", 0.0) < self.nmin_z0:
            s0 = 0.0
        raw = s1 if s1 > s0 else s0
        if raw < 0.0 or y < self.score_start:
            raw = 0.0
        out["raw"] = raw
        out["p"] = 0.0 if raw <= 0.0 else 1.0 - math.exp(-raw / self.p_lambda)

    def finalize(self):
        return None


def batch_scores(trace, retrace, pixel_size_nm=1.0, cfg=None, keys_subset=None):
    """Run FastStep over a full scan (same code path as streaming) -> dict of arrays."""
    ny, nx = trace.shape
    fs = FastStep({"n_columns": nx, "pixel_size_nm": pixel_size_nm}, cfg=cfg)
    keys = None
    cols = {}
    for y in range(ny):
        o = fs.step(y, trace[y], retrace[y])
        if keys is None:
            keys = keys_subset if keys_subset is not None else [k for k in o.keys() if k != "y"]
            cols = {k: np.empty(ny, dtype=np.float64) for k in keys}
        for k in keys:
            cols[k][y] = o.get(k, 0.0)
    cols["y"] = np.arange(ny, dtype=np.int32)
    return cols
