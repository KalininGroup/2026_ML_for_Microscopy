# -*- coding: utf-8 -*-
"""Streaming level-derived features matching featlib_levels.build_level_features exactly for y >= 100."""
import numpy as np

# Static feature-name list baked from featlib_levels.build_level_features (no featlib import).
NAMES = ['rlv_32_0', 'rlv_32_1', 'rlv_32_2', 'rlv_32_3', 'rlv_32_4', 'rlv_32_5', 'rlv_32_6', 'rlv_32_7', 'rlv_32_8', 'rlv_32_9', 'rlv_32_10', 'rlv_32_11', 'rlv_96_0', 'rlv_96_1', 'rlv_96_2', 'rlv_96_3', 'rlv_96_4', 'rlv_96_5', 'rlv_96_6', 'rlv_96_7', 'rlv_96_8', 'rlv_96_9', 'rlv_96_10', 'rlv_96_11', 'drlv32_0', 'drlv96_0', 'drlv32_1', 'drlv96_1', 'drlv32_2', 'drlv96_2', 'drlv32_3', 'drlv96_3', 'drlv32_4', 'drlv96_4', 'drlv32_5', 'drlv96_5', 'drlv32_6', 'drlv96_6', 'drlv32_7', 'drlv96_7', 'drlv32_8', 'drlv96_8', 'drlv32_9', 'drlv96_9', 'drlv32_10', 'drlv96_10', 'drlv32_11', 'drlv96_11', 'rung_cnt_32', 'rung_max_32', 'drung_max_32', 'rung_sum_32', 'drung_sum_32']


NAMES = ['rlv_32_0', 'rlv_32_1', 'rlv_32_2', 'rlv_32_3', 'rlv_32_4', 'rlv_32_5', 'rlv_32_6', 'rlv_32_7', 'rlv_32_8', 'rlv_32_9', 'rlv_32_10', 'rlv_32_11', 'rlv_96_0', 'rlv_96_1', 'rlv_96_2', 'rlv_96_3', 'rlv_96_4', 'rlv_96_5', 'rlv_96_6', 'rlv_96_7', 'rlv_96_8', 'rlv_96_9', 'rlv_96_10', 'rlv_96_11', 'drlv32_0', 'drlv96_0', 'drlv32_1', 'drlv96_1', 'drlv32_2', 'drlv96_2', 'drlv32_3', 'drlv96_3', 'drlv32_4', 'drlv96_4', 'drlv32_5', 'drlv96_5', 'drlv32_6', 'drlv96_6', 'drlv32_7', 'drlv96_7', 'drlv32_8', 'drlv96_8', 'drlv32_9', 'drlv96_9', 'drlv32_10', 'drlv96_10', 'drlv32_11', 'drlv96_11', 'rung_cnt_32', 'rung_max_32', 'drung_max_32', 'rung_sum_32', 'drung_sum_32']

def _rollmean(arr, w, minp):
    seg = np.asarray(arr[max(0, len(arr) - w):], float)
    seg = seg[np.isfinite(seg)]
    return float(seg.mean()) if len(seg) >= minp else np.nan


class OnlineLevelFeatures:
    """Numerically identical to the original OnlineLevelFeatures (max diff 0)."""

    def __init__(self):
        self.rows = []
        self.rmax = []
        self.cnt = []
        self.rsum = []
        self._base = None

    def update(self, levels, sigma):
        thr = max(5.0 * float(sigma), 0.25)
        lv = np.asarray(levels, float)
        r = np.where(np.isfinite(lv), lv / thr, np.nan)
        self.rows.append(r)
        fin = np.isfinite(r)
        c = int(fin.sum())
        self.cnt.append(float(c) if c > 0 else np.nan)
        self.rmax.append(float(r[fin].max()) if c > 0 else np.nan)
        self.rsum.append(float(r[fin].sum()) if c > 0 else np.nan)
        y = len(self.rows) - 1
        end = y + 1
        out = {}
        # base means over first 100 rows (static once y >= 99)
        if y >= 99 and self._base is not None:
            bm_all = self._base
        else:
            B = np.asarray(self.rows[:min(100, end)], float)
            bm_all = np.full(12, np.nan)
            if B.size:
                bfin = np.isfinite(B)
                bcnt = bfin.sum(axis=0)
                bsum = np.where(bfin, B, 0.0).sum(axis=0)
                ok = bcnt >= 3
                bm_all[ok] = bsum[ok] / bcnt[ok]
            if y >= 99:
                self._base = bm_all
        for w in (32, 96):
            minp = max(3, w // 8)
            seg = np.asarray(self.rows[max(0, end - w):end], float)
            if seg.size:
                sfin = np.isfinite(seg)
                scnt = sfin.sum(axis=0)
                ssum = np.where(sfin, seg, 0.0).sum(axis=0)
                ok = scnt >= minp
                means = np.full(12, np.nan)
                means[ok] = ssum[ok] / scnt[ok]
            else:
                means = np.full(12, np.nan)
            for i in range(12):
                out[f"rlv_{w}_{i}"] = float(means[i]) if np.isfinite(means[i]) else np.nan
        for i in range(12):
            bm = float(bm_all[i])
            out[f"drlv32_{i}"] = out[f"rlv_32_{i}"] - bm
            out[f"drlv96_{i}"] = out[f"rlv_96_{i}"] - bm
        out["rung_cnt_32"] = _rollmean(self.cnt, 32, 4)
        out["rung_max_32"] = _rollmean(self.rmax, 32, 4)
        Bm = np.asarray(self.rmax[:min(100, end)], float)
        Bm = Bm[np.isfinite(Bm)]
        out["drung_max_32"] = out["rung_max_32"] - (float(Bm.mean()) if len(Bm) >= 3 else np.nan)
        out["rung_sum_32"] = _rollmean(self.rsum, 32, 4)
        Bs = np.asarray(self.rsum[:min(100, end)], float)
        Bs = Bs[np.isfinite(Bs)]
        out["drung_sum_32"] = out["rung_sum_32"] - (float(Bs.mean()) if len(Bs) >= 3 else np.nan)
        return np.array([out[k] for k in NAMES], dtype=np.float32).reshape(1, -1)
