# -*- coding: utf-8 -*-
"""Double-tip (class 3) ghost expert for Challenge 3.10 -- NumPy/SciPy-only inference.

Physical cue: a second apex at tip-kernel offset (du, dv) draws a ghost copy of every surface
feature shifted by (+du, +dv) in the image.  For each row y and lag (k, d) in the physical annulus
4 <= hypot(k,d)*pitch <= 40.5 nm we compute normalised cross-correlations between the high-pass
row y (sigma=2 px, quadratic-detrended trace/retrace mean, unit norm) and the row y-k shifted by d:
  G = corr(H_y, H_{y-k}(.-d)), A = corr(P_y, P_{y-k}(.-d)) for positive parts, B = negative parts,
  D = A - B (one-sided ghost asymmetry).
k=0 gives within-row autocorrelation (dv=0 ghosts); signed d covers dv>0 (ghost from a past row)
and dv<0 (matched causally when the direct feature row arrives |dv| rows later).  Per-lag baseline
(mu, sd) comes from the guaranteed-clean rows 4..102; per-row spatial robust z across lags is also
computed.  Two-block persistence (B=16,24; min of consecutive block means) suppresses one-row scene
correlation.  50 summary features per row feed two HistGBDT classifiers (synth-strip-trained and
synth+real-trained) exported to flat numpy arrays; raw = mean logit; p = sigmoid(raw); p=0, raw=0
for y < 103.  Deterministic and strictly causal.

Usage (batch, fastest):
  from ghost import ghost_scores
  raw, p = ghost_scores(trace, retrace, pixel_size_nm)
Streaming:
  ex = GhostExpert(scan_info); p_y = ex.step(y, row_trace, row_retrace)   # raw via ex.raw_y
"""
from __future__ import annotations

import bisect
from collections import deque
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.fft import rfft, irfft

from ghost_feats import (ghost2_feats, build_lags, _detrend_rows, _norm_rows, NFFT, MIN_ONSET,
                         BLK, FLOOR, SIG_HP, BASE)

HERE = Path(__file__).resolve().parent
MODEL_DIR_DEFAULT = HERE / "cache"
MODELS = ("ghost_model_synth0.npz", "ghost_model_real0_syn.npz")

# Order matters: must match ghost_value_keys() used in training (alphabetical npz key order).
VALUE_KEYS = [
    "G_z_rmax", "G_z_rtop2", "G_z_rmean", "G_z_rmax_d2", "G_z_b16_max", "G_z_b16_top2",
    "G_z_b16_max_d2", "G_z_b24_max", "G_z_b24_top2", "G_z_b24_max_d2",
    "G_s_rmax", "G_s_rtop2", "G_s_rmean", "G_s_rmax_d2", "G_s_b16_max", "G_s_b16_top2",
    "G_s_b16_max_d2", "G_s_b24_max", "G_s_b24_top2", "G_s_b24_max_d2",
    "A_z_rmax", "A_z_rtop2", "A_z_rmean", "A_z_rmax_d2", "A_z_b16_max", "A_z_b16_top2",
    "A_z_b16_max_d2", "A_z_b24_max", "A_z_b24_top2", "A_z_b24_max_d2",
    "D_z_rmax", "D_z_rtop2", "D_z_rmean", "D_z_rmax_d2", "D_z_b16_max", "D_z_b16_top2",
    "D_z_b16_max_d2", "D_z_b24_max", "D_z_b24_top2", "D_z_b24_max_d2",
    "D_s_rmax", "D_s_rtop2", "D_s_rmean", "D_s_rmax_d2", "D_s_b16_max", "D_s_b16_top2",
    "D_s_b16_max_d2", "D_s_b24_max", "D_s_b24_top2", "D_s_b24_max_d2",
]
TAU_POOLED_P = 0.9417049533163699      # ensemble (synth0 + real0_syn), pooled-40 clean 3rd-highest peak
TAU_POOLED_SOLO_P = 0.9743221998214723  # solo synth0 model (ghost_solo_{train,val}.npz)
TAU_BLUNT_POOLED_P = 0.8070017740661108


def _load_model(path):
    z = np.load(path)
    n_trees = sum(1 for k in z.files if k.endswith("_feat"))
    trees = []
    for i in range(n_trees):
        trees.append(dict(
            feat=z[f"t{i}_feat"].astype(np.int32), thr=z[f"t{i}_thr"].astype(np.float32),
            left=z[f"t{i}_left"].astype(np.int32), right=z[f"t{i}_right"].astype(np.int32),
            miss=z[f"t{i}_miss"].astype(np.int8), leaf=z[f"t{i}_leaf"].astype(bool),
            val=z[f"t{i}_val"].astype(np.float32), out=int(z[f"t{i}_out"])))
    return dict(trees=trees, baseline=z["baseline"].astype(np.float32))


def _predict_one(model, x):
    """Fast scalar decision_function for one row (pure python lists -> ~0.2 ms)."""
    if "fast" not in model:
        f = model["fast"] = []
        for t in model["trees"]:
            f.append((t["feat"].tolist(), t["thr"].tolist(), t["left"].tolist(),
                      t["right"].tolist(), t["miss"].tolist(), t["leaf"].tolist(),
                      t["val"].tolist()))
    s = float(model["baseline"][0])
    for feat, thr, left, right, miss, leaf, val in model["fast"]:
        i = 0
        while not leaf[i]:
            v = x[feat[i]]
            if v != v:
                i = left[i] if miss[i] == 1 else right[i]
            elif v <= thr[i]:
                i = left[i]
            else:
                i = right[i]
        s += val[i]
    return s


def _predict_raw(model, X):
    X = np.asarray(X, dtype=np.float32)
    n = X.shape[0]
    raw = np.tile(model["baseline"].astype(np.float32), (n, 1))
    for t in model["trees"]:
        idx = np.zeros(n, dtype=np.int32)
        active = ~t["leaf"][idx]
        while active.any():
            ii = np.flatnonzero(active)
            cur = idx[ii]
            x = X[ii, t["feat"][cur]]
            go_left = (x <= t["thr"][cur]) | (np.isnan(x) & (t["miss"][cur] == 1))
            idx[ii] = np.where(go_left, t["left"][cur], t["right"][cur])
            active = ~t["leaf"][idx]
        raw[:, t["out"]] += t["val"][idx]
    return raw[:, 0].astype(np.float64)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


class GhostExpert:
    """Streaming + batch double-tip ghost expert (causal, deterministic)."""

    def __init__(self, scan_info=None, model_dir=None, models=MODELS):
        si = scan_info or {}
        self.pitch = float(si.get("pixel_size_nm", 1.0))
        md = Path(model_dir) if model_dir is not None else MODEL_DIR_DEFAULT
        self._model_dir = md; self._model_names = tuple(models)
        paths = [md / m for m in models if (md / m).exists()]
        if not paths:
            paths = [md / m for m in MODELS]
        self.models = [_load_model(p) for p in paths]
        self.ks, self.ds, self.groups = build_lags(self.pitch)
        self.NL = len(self.ks)
        self.d2 = np.abs(self.ds) >= 2
        self.D = int(self.ks.max())
        # buffers
        self.fbuf = deque(maxlen=self.D + 1)  # (Fh,Fp,Fn) for rows y, y-1, ...
        self.rawG = []; self.rawA = []; self.rawB = []
        self._raw_store = {"G": [], "A": [], "D": []}
        self._cs = {}
        self._cs_hist = {}
        self.mu = None; self.sd = None
        self.zc = {q: deque(maxlen=48) for q in ("G", "A", "D")}
        self.sc = {q: deque(maxlen=48) for q in ("G", "D")}
        self.y = -1
        self.raw_y = 0.0
        self.p_y = 0.0
        self.X_y = None
        self._B = None
        self._x = None
        self._sum = {"G": np.zeros(self.NL), "A": np.zeros(self.NL), "D": np.zeros(self.NL)}
        self._sum2 = {"G": np.zeros(self.NL), "A": np.zeros(self.NL), "D": np.zeros(self.NL)}
        self._nbase = 0

    # ---------------- per-row preprocessing / correlations
    def _row_prep(self, row):
        avg = 0.5 * (np.asarray(row[0], np.float64) + np.asarray(row[1], np.float64))
        nx = avg.size
        x = np.linspace(-1.0, 1.0, nx)
        B = np.stack([np.ones(nx), x, x * x], axis=1)
        coef, *_ = np.linalg.lstsq(B, avg, rcond=None)
        det = avg - B @ coef
        det = det - np.median(det)
        H = det - gaussian_filter1d(det, SIG_HP, mode="nearest")
        H = H - H.mean()
        P = np.maximum(H, 0.0); N = np.maximum(-H, 0.0)
        def nrm(a):
            return (a / max(float(np.sqrt((a * a).sum())), 1e-9)).astype(np.float32)
        Uh, Up, Un = nrm(H), nrm(P), nrm(N)
        return rfft(Uh, n=NFFT), rfft(Up, n=NFFT), rfft(Un, n=NFFT)

    def _corr_row(self, y, F):
        """Compute G,A,B lag vectors for row y using FFT buffer (F of rows y,y-1,...)."""
        ks, ds, groups = self.ks, self.ds, self.groups
        Fh, Fp, Fn = F[0], F[1], F[2]
        avail = [(gi, k) for gi, (k, idx, dk) in enumerate(groups) if k <= y]
        if not avail:
            z = np.zeros(self.NL, np.float32)
            return z, z, z
        prod = np.empty((len(avail), 3, Fh.shape[0]), np.complex64)
        for j, (gi, k) in enumerate(avail):
            gh, gp, gn = Fh, Fp, Fn
            ph = self.fbuf[k][0] if k > 0 else gh
            pp = self.fbuf[k][1] if k > 0 else gp
            pn = self.fbuf[k][2] if k > 0 else gn
            prod[j, 0] = gh * np.conj(ph)
            prod[j, 1] = gp * np.conj(pp)
            prod[j, 2] = gn * np.conj(pn)
        C = irfft(prod, n=NFFT, axis=-1, workers=1)
        G = np.zeros(self.NL, np.float32); A = np.zeros(self.NL, np.float32); B = np.zeros(self.NL, np.float32)
        for j, (gi, k) in enumerate(avail):
            _, idx, dk = groups[gi]
            cols = np.where(dk >= 0, dk, NFFT + dk)
            G[idx] = C[j, 0, cols]; A[idx] = C[j, 1, cols]; B[idx] = C[j, 2, cols]
        return G, A, B

    def _z(self, Q, mu, sd):
        return (Q - mu) / (sd + FLOOR)

    def _s(self, Q):
        med = np.median(Q)
        mad = 1.4826 * np.median(np.abs(Q - med))
        return (Q - med) / (mad + FLOOR)

    def _summaries(self, S, y, suffix, block_scores=None):
        """Row-level or block-level per-row features for a score vector S (NL,)."""
        out = {}
        if block_scores is not None:
            SB = block_scores
        else:
            SB = None
        # row-level stats
        j = int(np.argmax(S)); mx = float(S[j]); kk = int(self.ks[j]); dd = int(self.ds[j])
        if self.NL >= 2:
            t2 = float(np.partition(S, -2)[-2])
        else:
            t2 = -1e9
        Sd2 = S[self.d2]; j2 = int(np.argmax(Sd2)); mx2 = float(Sd2[j2])
        k2 = int(self.ks[self.d2][j2]); d2v = int(self.ds[self.d2][j2])
        return mx, kk, dd, t2, mx2, k2, d2v

    def _row_features(self, y, G, A, B):
        D = A - B
        zG = self._z(G, self.mu["G"], self.sd["G"])
        zA = self._z(A, self.mu["A"], self.sd["A"])
        zD = self._z(D, self.mu["D"], self.sd["D"])
        sG = self._s(G); sD = self._s(D)
        feats = {}

        def block_from_cs(key, Bd):
            # matches ghost2_feats.block_stats: (cs[y+1]-cs[y+1-B])/B with float32 cumsums
            dq = self._cs_hist[key]
            cur = dq[-1]
            b2 = (cur - dq[-1 - Bd]) * np.float32(1.0 / Bd)
            b1 = (dq[-1 - Bd] - dq[-1 - 2 * Bd]) * np.float32(1.0 / Bd)
            return np.minimum(b1, b2).astype(np.float32)

        for q, Sz in (("G", zG), ("A", zA), ("D", zD)):
            Ss = None
            if q == "G":
                Ss = sG
            elif q == "D":
                Ss = sD
            for tname, S in (("z", Sz), ("s", Ss)):
                if S is None:
                    continue
                mx, kk, dd, t2, mx2, k2, d2v = self._summaries(S, y, tname)
                feats[f"{q}_{tname}_rmax"] = mx; feats[f"{q}_{tname}_rargk"] = kk
                feats[f"{q}_{tname}_rargd"] = dd; feats[f"{q}_{tname}_rtop2"] = t2
                feats[f"{q}_{tname}_rmean"] = float(S.mean())
                feats[f"{q}_{tname}_rmax_d2"] = mx2; feats[f"{q}_{tname}_rargk_d2"] = k2
                feats[f"{q}_{tname}_rargd_d2"] = d2v
                for Bd in BLK:
                    SB = block_from_cs(f"{q}_{tname}", Bd)
                    mb, kb, db, t2b, mb2, kb2, db2 = self._summaries(SB, y, tname)
                    feats[f"{q}_{tname}_b{Bd}_max"] = mb; feats[f"{q}_{tname}_b{Bd}_argk"] = kb
                    feats[f"{q}_{tname}_b{Bd}_argd"] = db
                    feats[f"{q}_{tname}_b{Bd}_top2"] = t2b if Bd == 24 else -1e9
                    feats[f"{q}_{tname}_b{Bd}_max_d2"] = mb2
                    feats[f"{q}_{tname}_b{Bd}_argk_d2"] = kb2
                    feats[f"{q}_{tname}_b{Bd}_argd_d2"] = db2
        X = np.array([feats[k] for k in VALUE_KEYS], dtype=np.float32)
        return X

    def step(self, y, row_trace, row_retrace):
        if y != self.y + 1:
            raise ValueError("lines must arrive in order")
        self.y = y
        F = self._row_prep((row_trace, row_retrace))
        self.fbuf.appendleft(F)
        G, A, B = self._corr_row(y, F)
        D = A - B
        # baseline rows 0..102: keep raw rows so the baseline (mu/sd over rows 4..102)
        # and the float32 cumulative sums used for 2-block means are BIT-identical to
        # the offline extractor ghost2_feats (batch path).
        if y <= 102:
            self._raw_store["G"].append(G); self._raw_store["A"].append(A)
            self._raw_store["D"].append(D)
            if y >= 4:
                self.rawG.append(G); self.rawA.append(A); self.rawB.append(B)
            if y == 102:
                Qs = {q: np.stack(self._raw_store[q]) for q in ("G", "A", "D")}
                self.mu = {}; self.sd = {}
                for q in ("G", "A", "D"):
                    Q = Qs[q]
                    self.mu[q] = Q[4:103].mean(axis=0)
                    self.sd[q] = Q[4:103].std(axis=0)
                Sfull = {}
                for q in ("G", "A", "D"):
                    Q = Qs[q]
                    mu = self.mu[q]; sd = self.sd[q]
                    Sfull[f"{q}_z"] = ((Q - mu[None, :]) /
                                       (sd[None, :] + np.float32(FLOOR))).astype(np.float32)
                    if q != "A":
                        med = np.median(Q, axis=1, keepdims=True)
                        mad = np.float32(1.4826) * np.median(np.abs(Q - med), axis=1, keepdims=True)
                        Sfull[f"{q}_s"] = ((Q - med) /
                                           (mad + np.float32(FLOOR))).astype(np.float32)
                nhist = 2 * max(BLK) + 1
                for key, S in Sfull.items():
                    cs = np.zeros((S.shape[0] + 1, S.shape[1]), np.float32)
                    np.cumsum(S, axis=0, dtype=np.float32, out=cs[1:])
                    dq = deque(maxlen=nhist)
                    for t in range(1, cs.shape[0]):
                        dq.append(cs[t].copy())
                    self._cs_hist[key] = dq
                    self._cs[key] = cs[-1].copy()
        if y < MIN_ONSET:
            self.raw_y = 0.0; self.p_y = 0.0
            return 0.0
        if not self._cs:
            self.raw_y = 0.0; self.p_y = 0.0
            return 0.0
        # update float32 cumulative sums with row y (sequential == np.cumsum dtype=float32)
        for key, S in (("G_z", self._z(G, self.mu["G"], self.sd["G"])),
                       ("A_z", self._z(A, self.mu["A"], self.sd["A"])),
                       ("D_z", self._z(D, self.mu["D"], self.sd["D"])),
                       ("G_s", self._s(G)), ("D_s", self._s(D))):
            cur = (self._cs[key] + S).astype(np.float32)
            self._cs[key] = cur
            self._cs_hist[key].append(cur.copy())
        X = self._row_features(y, G, A, B)
        self.X_y = X
        raw = float(np.mean([_predict_one(m, X) for m in self.models]))
        p = float(_sigmoid(raw))
        self.raw_y = raw; self.p_y = p
        return p

    # ---------------- batch
    def score_series(self, trace, retrace, pitch=None):
        """Full-scan batch (identical to streaming). Returns (raw (n,), p (n,))."""
        tr = np.asarray(trace, np.float64); rt = np.asarray(retrace, np.float64)
        if pitch is not None and abs(float(pitch) - self.pitch) > 1e-12:
            ex = GhostExpert({"pixel_size_nm": float(pitch)}, model_dir=self._model_dir,
                             models=self._model_names)
            return ex.score_series(tr, rt)
        F = ghost2_feats(tr, rt, self.pitch)
        X = np.stack([np.asarray(F[k], np.float32) for k in VALUE_KEYS], axis=1)
        raw = np.mean([_predict_raw(m, X) for m in self.models], axis=0)
        raw[:MIN_ONSET] = 0.0
        p = _sigmoid(raw); p[:MIN_ONSET] = 0.0
        return raw, p


def ghost_scores(trace, retrace, pixel_size_nm=1.0, model_dir=None):
    ex = GhostExpert({"pixel_size_nm": float(pixel_size_nm)}, model_dir=model_dir)
    return ex.score_series(trace, retrace)


CONSTANTS = dict(models=list(MODELS), value_keys=VALUE_KEYS, min_onset=MIN_ONSET,
                 tau_pooled_p=TAU_POOLED_P, tau_pooled_solo_p=TAU_POOLED_SOLO_P,
                 p_scale="p=sigmoid(mean logit of 2 exported HistGBDT models)",
                 lag_convention="G_y(k,d)=corr(H_y(x), H_{y-k}(x-d)); ghost at (k=|dv|, d=sign*du)",
                 amplitude_annulus_nm=[4.0, 40.5], nfft=NFFT, highpass_sigma_px=SIG_HP,
                 baseline_rows=[4, 102], block_sizes=list(BLK), z_floor=FLOOR)


if __name__ == "__main__":
    import sys, json
    WS = HERE.parents[1]
    sys.path.insert(0, str(HERE / "lab"))
    from ghost_train import ghost_value_keys
    assert ghost_value_keys() == VALUE_KEYS, "VALUE_KEYS order mismatch with training"
    z = np.load(WS / "cache/raw/train_scan_train_024.npz")
    ex = GhostExpert({"pixel_size_nm": 1.0})
    raw, p = ex.score_series(z["trace"], z["retrace"])
    print("scan_train_024 raw max", raw.max(), "p max", p.max())
    print(json.dumps(CONSTANTS, indent=1)[:500])
