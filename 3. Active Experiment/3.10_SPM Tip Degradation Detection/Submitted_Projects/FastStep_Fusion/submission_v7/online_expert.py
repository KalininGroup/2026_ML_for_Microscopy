# -*- coding: utf-8 -*-
"""Causal per-row expert features for the trigger-aligned classifier (3.10 v7).

Re-implements, in streaming causal form, the discriminating channels of the
offline expert feature extractors:

  * quadratic-detrended avg-row difference stats: a_max, a_l2, a_topk, a_mass,
    a_smax, a_nmin, a_nmass, a_asym_l2 (tilt/bow removed; only rows <= y used)
  * row-shape level features: lv_rough, lv_grad, lv_curv, lv_grad_r, lv_curv_r,
    lv_ptp, ac1 (same-row detrended autocorrelation lag 1)
  * cross-row shifted-correlation ghost novelty (zh_*): for each pair
    (du, dv>0) with 4 <= hypot(du,dv)*pitch <= 40.5 nm,
        C_y(du,dv) = corr(det_y(x), det_{y-dv}(x-du))
    compared as a z-score against the trailing W=64 prior rows (strictly
    earlier rows), plus the spatial robust z across lags.  zt_max is high when
    the row contains a shifted copy of a previous-row surface pattern
    (double-tip ghost / debris lobe).

Verified against the cached batch features (feat_raw / feat_extra /
feat_ghost) on real train/val scans (max diff ~1e-4; see lab/verify_expert.py).
NumPy/SciPy-only, deterministic.
"""
import numpy as np
import scipy.fft as sfft
from scipy.ndimage import uniform_filter1d

LAGS = np.arange(1, 41)


class ExpertRows:
    def __init__(self, pixel_size_nm=1.0, n_columns=1024, W=64, nfft=1152,
                 zfloor=0.02, zrel=0.1):
        self.pitch = float(pixel_size_nm)
        self.nx = int(n_columns)
        self.nfft = int(nfft)
        x = np.linspace(-1.0, 1.0, self.nx)
        B = np.stack([np.ones(self.nx), x, x ** 2], 1)
        pinv = np.linalg.pinv(B)
        self._Bt = np.ascontiguousarray(B.T)
        self._pinvT = np.ascontiguousarray(pinv.T)
        # ghost lag table (same as extract_ghost_feats.ghost_feats)
        D = min(40, max(1, int(np.ceil(40.0 / self.pitch))))
        self.D = D
        lags = [(du, dv) for dv in range(1, D + 1) for du in range(-D, D + 1)
                if 4.0 <= np.hypot(du, dv) * self.pitch <= 40.5]
        if not lags:
            lags = [(1, 1)]
        self.du = np.array([l[0] for l in lags], dtype=np.int64)
        self.dv = np.array([l[1] for l in lags], dtype=np.int64)
        self.nl = len(lags)
        self.dv_idx = [np.flatnonzero(self.dv == d) for d in range(D + 1)]
        self.cols = [np.where(self.du[idx] >= 0, self.du[idx], self.nfft + self.du[idx])
                     for idx in self.dv_idx]
        self.W = int(W)
        self.zfloor = float(zfloor)
        self.zrel = float(zrel)
        self.prev_det = None
        self.prev_det_m = None
        self.hist_F = []          # last D rffts of normalized detrended avg rows
        self.hist_G = []          # last W G rows (float32 arrays) incl zeros for invalid
        self.hist_v = []          # validity row masks for G history
        self.sumA = np.zeros(self.nl, dtype=np.float64)
        self.sumQ = np.zeros(self.nl, dtype=np.float64)
        self.y = -1

    # ------------------------------------------------------------------ helpers
    def _detrend(self, row):
        co = row @ self._pinvT
        out = row - co @ self._Bt
        out -= float(np.median(out))
        return out

    def _ghost_step(self, y, det):
        """Return dict of ghost features for row y (causal trailing window stats)."""
        r = det - det.mean()
        nrm = float(np.sqrt((r * r).sum()))
        U = (r / (nrm + 1e-9)).astype(np.float32)
        Fy = sfft.rfft(U, n=self.nfft, workers=1).astype(np.complex64)
        G = np.zeros(self.nl, dtype=np.float32)
        if self.hist_F:
            D = min(self.D, len(self.hist_F), y)
            for dv in range(1, D + 1):
                idx = self.dv_idx[dv]
                if idx.size == 0:
                    continue
                Fp = self.hist_F[-dv]
                C = sfft.irfft(Fy * np.conj(Fp), n=self.nfft, workers=1)
                G[idx] = C[self.cols[dv]].astype(np.float32)
        # validity: lag visible only if y >= dv
        valid = (y >= self.dv)
        Gv = G.astype(np.float64) * valid
        # trailing window stats over strictly earlier rows in hist_G
        out = {"zh_zt_max": 0.0, "zh_zt_top2": 0.0, "zh_zt_max_pv": 0.0, "zh_zt_max_du0": 0.0,
               "zh_zt_G": 0.0, "zh_zt_du": 0.0, "zh_zt_dv": 0.0, "zh_zsp_max": 0.0,
               "zh_zsp_du": 0.0, "zh_zsp_dv": 0.0}
        if y >= 102 and self.hist_G:
            lo = max(0, y - self.W)
            cnt = np.maximum(0.0, y - np.maximum(lo, self.dv)).astype(np.float64)
            ok = cnt >= 8
            if ok.any():
                m = np.zeros(self.nl)
                q = np.zeros(self.nl)
                m[ok] = self.sumA[ok] / cnt[ok]
                q[ok] = self.sumQ[ok] / cnt[ok]
                sd = np.sqrt(np.maximum(q - m * m, 0.0))
                scale = sd + self.zfloor + self.zrel * np.abs(m)
                zt = np.full(self.nl, -1e9)
                zt[ok] = (G[ok] - m[ok]) / scale[ok]
                j = int(np.argmax(zt))
                out["zh_zt_max"] = float(zt[j])
                out["zh_zt_G"] = float(G[j])
                out["zh_zt_du"] = float(self.du[j])
                out["zh_zt_dv"] = float(self.dv[j])
                mask = ok & (self.du != 0)
                if mask.any():
                    jj = np.flatnonzero(mask)[int(np.argmax(zt[mask]))]
                    out["zh_zt_max_pv"] = float(zt[jj])
                mask0 = ok & (self.du == 0)
                if mask0.any():
                    out["zh_zt_max_du0"] = float(zt[mask0].max())
                ztmp = zt.copy()
                ztmp[j] = -1e9
                out["zh_zt_top2"] = float(ztmp.max())
                gv = G[ok]
                med = float(np.median(gv))
                mad = 1.4826 * float(np.median(np.abs(gv - med)))
                zsp = np.full(self.nl, -1e9)
                zsp[ok] = (gv - med) / (mad + 0.01)
                js = int(np.argmax(zsp))
                out["zh_zsp_max"] = float(zsp[js])
                out["zh_zsp_du"] = float(self.du[js])
                out["zh_zsp_dv"] = float(self.dv[js])
        # update history: append current row, keep W previous rows after step
        self.hist_F.append(Fy)
        if len(self.hist_F) > self.D:
            self.hist_F.pop(0)
        self.hist_G.append(G)
        self.sumA += Gv
        self.sumQ += Gv * Gv
        if len(self.hist_G) > self.W:
            old_G = self.hist_G.pop(0)
            old_y = y - self.W
            old_valid = (old_y >= self.dv)
            old_v = old_G.astype(np.float64) * old_valid
            self.sumA -= old_v
            self.sumQ -= old_v * old_v
        return out

    # ------------------------------------------------------------------ per row
    def step(self, y, row_trace, row_retrace):
        tr = np.asarray(row_trace, dtype=np.float64)
        rt = np.asarray(row_retrace, dtype=np.float64)
        avg = 0.5 * (tr + rt)
        det = self._detrend(avg)
        r = det - det.mean()
        nrm2 = float((r * r).sum()) + 1e-9
        # same-row autocorrelation (lags 1..40) via FFT
        F = sfft.rfft(r, n=2048, workers=1)
        ac = sfft.irfft(F * np.conj(F), n=2048, workers=1)[:41] / nrm2
        ac = ac.astype(np.float64)  # ac[0] ~ 1
        out = {}
        # row-shape level features
        rough = float(det.std())
        grad = float(np.abs(np.diff(det)).mean())
        d2 = np.diff(det, n=2)
        curv = float(np.abs(d2).mean())
        out["lv_rough"] = rough
        out["lv_grad"] = grad
        out["lv_curv"] = curv
        out["lv_grad_r"] = grad / (rough + 1e-3)
        out["lv_curv_r"] = curv / (rough + 1e-3)
        out["lv_ptp"] = float(det.max() - det.min())
        out["ac_fix_1"] = float(ac[1])
        out["ac_fix_r10"] = float(ac[1:11].mean())
        out["ac_fix_r20"] = float(ac[11:21].mean())
        out["ac_fix_max"] = float(ac[1:41].max())
        if self.prev_det is None:
            for k in ("a_max", "a_l2", "a_topk", "a_mass", "a_smax", "a_nmin", "a_nmass", "a_asym_l2", "a_q99"):
                out[k] = 0.0
        else:
            d = det - self.prev_det
            pos = np.maximum(d, 0.0)
            neg = np.minimum(d, 0.0)
            k = min(8, d.size)
            topk = float(np.partition(d, d.size - k)[-k:].mean())
            pl = float(np.sqrt((pos * pos).mean()))
            nl2 = float(np.sqrt((neg * neg).mean()))
            ds = uniform_filter1d(d, size=5, mode="nearest")
            out["a_max"] = float(d.max())
            out["a_l2"] = pl
            out["a_topk"] = topk
            out["a_mass"] = float(pos.mean())
            out["a_smax"] = float(ds.max())
            out["a_nmin"] = float(neg.min())
            out["a_nmass"] = float(neg.mean())
            out["a_asym_l2"] = (pl - nl2) / (pl + nl2 + 1e-6)
            q99 = float(np.quantile(d, 0.99))
            out["a_q99"] = q99
        out.update(self._ghost_step(y, det))
        self.prev_det = det
        self.y = int(y)
        return out
