# -*- coding: utf-8 -*-
"""Streaming per-line feature extractor matching featlib_synth.build_features exactly
for lines y >= 100 (baseline = first 100 lines)."""
import numpy as np

EPS = 1e-6
# Static feature-name list baked from featlib_synth.build_features (no pandas/featlib import).
NAMES = ['b_med', 'b_q25', 'b_mad', 'b_fin', 'pitch', 'lr_q25_8', 'd_q25_8', 'lr_q50_8', 'd_q50_8', 'lr_q75_8', 'd_q75_8', 'lr_q90_8', 'd_q90_8', 'fin_8', 'lr_max_8', 'd_max_8', 'lr_q25_24', 'd_q25_24', 'lr_q50_24', 'd_q50_24', 'lr_q75_24', 'd_q75_24', 'lr_q90_24', 'd_q90_24', 'fin_24', 'lr_max_24', 'd_max_24', 'lr_q25_48', 'd_q25_48', 'lr_q50_48', 'd_q50_48', 'lr_q75_48', 'd_q75_48', 'lr_q90_48', 'd_q90_48', 'fin_48', 'lr_max_48', 'd_max_48', 'lr_q25_96', 'd_q25_96', 'lr_q50_96', 'd_q50_96', 'lr_q75_96', 'd_q75_96', 'lr_q90_96', 'd_q90_96', 'fin_96', 'lr_max_96', 'd_max_96', 'lr_q25_192', 'd_q25_192', 'lr_q50_192', 'd_q50_192', 'lr_q75_192', 'd_q75_192', 'lr_q90_192', 'd_q90_192', 'fin_192', 'lr_max_192', 'd_max_192', 'z_q25_8', 'z_q50_8', 'z_q25_24', 'z_q50_24', 'z_q25_48', 'z_q50_48', 'z_q25_96', 'z_q50_96', 'z_q25_192', 'z_q50_192', 'trend_16', 'trend_q25_16', 'trend_48', 'trend_q25_48', 'trend_96', 'trend_q25_96', 'rise_32', 'rise_med_32', 'rise_64', 'rise_med_64', 'rise_96', 'rise_med_96', 'exp_med', 'd_exp_med', 'sharp_base', 'sharp_d_24', 'sharp_z_24', 'sharp_trend_24', 'sharp_d_96', 'sharp_z_96', 'sharp_trend_96', 'trdiff_base', 'trdiff_d_24', 'trdiff_z_24', 'trdiff_trend_24', 'trdiff_d_96', 'trdiff_z_96', 'trdiff_trend_96', 'zstd_base', 'zstd_d_24', 'zstd_z_24', 'zstd_trend_24', 'zstd_d_96', 'zstd_z_96', 'zstd_trend_96']
_IDX = {k: i for i, k in enumerate(NAMES)}
N_FEATURES = len(NAMES)


NAMES = ['b_med', 'b_q25', 'b_mad', 'b_fin', 'pitch', 'lr_q25_8', 'd_q25_8', 'lr_q50_8', 'd_q50_8', 'lr_q75_8', 'd_q75_8', 'lr_q90_8', 'd_q90_8', 'fin_8', 'lr_max_8', 'd_max_8', 'lr_q25_24', 'd_q25_24', 'lr_q50_24', 'd_q50_24', 'lr_q75_24', 'd_q75_24', 'lr_q90_24', 'd_q90_24', 'fin_24', 'lr_max_24', 'd_max_24', 'lr_q25_48', 'd_q25_48', 'lr_q50_48', 'd_q50_48', 'lr_q75_48', 'd_q75_48', 'lr_q90_48', 'd_q90_48', 'fin_48', 'lr_max_48', 'd_max_48', 'lr_q25_96', 'd_q25_96', 'lr_q50_96', 'd_q50_96', 'lr_q75_96', 'd_q75_96', 'lr_q90_96', 'd_q90_96', 'fin_96', 'lr_max_96', 'd_max_96', 'lr_q25_192', 'd_q25_192', 'lr_q50_192', 'd_q50_192', 'lr_q75_192', 'd_q75_192', 'lr_q90_192', 'd_q90_192', 'fin_192', 'lr_max_192', 'd_max_192', 'z_q25_8', 'z_q50_8', 'z_q25_24', 'z_q50_24', 'z_q25_48', 'z_q50_48', 'z_q25_96', 'z_q50_96', 'z_q25_192', 'z_q50_192', 'trend_16', 'trend_q25_16', 'trend_48', 'trend_q25_48', 'trend_96', 'trend_q25_96', 'rise_32', 'rise_med_32', 'rise_64', 'rise_med_64', 'rise_96', 'rise_med_96', 'exp_med', 'd_exp_med', 'sharp_base', 'sharp_d_24', 'sharp_z_24', 'sharp_trend_24', 'sharp_d_96', 'sharp_z_96', 'sharp_trend_96', 'trdiff_base', 'trdiff_d_24', 'trdiff_z_24', 'trdiff_trend_24', 'trdiff_d_96', 'trdiff_z_96', 'trdiff_trend_96', 'zstd_base', 'zstd_d_24', 'zstd_z_24', 'zstd_trend_24', 'zstd_d_96', 'zstd_z_96', 'zstd_trend_96']

_QQ = {"q25": 0.25, "q50": 0.50, "q75": 0.75, "q90": 0.90, "median": 0.5}


def _q_sorted(s, q):
    """Linear-interpolation quantile of a sorted array (numpy 'linear' method)."""
    n = s.size
    h = q * (n - 1)
    lo = int(h)
    hi = lo + 1 if lo + 1 < n else lo
    frac = h - lo
    return float(s[lo] + (s[hi] - s[lo]) * frac)


class OnlineFeatures:
    """Feed one line per step; get the feature vector for the current line.

    Numerically identical to the original OnlineFeatures (verified max diff 0 on
    train/val scans); avoids repeated list->array conversions and memoises
    repeated rolling-window statistics inside each update.
    """

    def __init__(self, pitch):
        self.pitch = float(pitch)
        self.lr = []
        self.sharp = []
        self.trdiff = []
        self.zstd = []
        self._lr_base = None
        self._sig_base = {}

    def update(self, lr, sharp, trdiff, zstd):
        self.lr.append(float(lr))
        self.sharp.append(float(np.log(max(float(sharp), EPS))))
        self.trdiff.append(float(np.log(max(float(trdiff), EPS))))
        self.zstd.append(float(np.log(max(float(zstd), EPS))))
        y = len(self.lr) - 1
        end = y + 1
        lr_np = np.asarray(self.lr, dtype=float)
        out = {}
        cache = {}

        scache = {}

        def _win(e, w):
            key = (e, w)
            got = scache.get(key)
            if got is None:
                seg = lr_np[max(0, e - w):e]
                fin = seg[np.isfinite(seg)]
                minp = max(3, w // 8)
                got = (np.sort(fin) if fin.size >= minp else None, fin)
                scache[key] = got
            return got

        def R(w, how, e=None):
            e = end if e is None else e
            key = (e, w, how)
            v = cache.get(key)
            if v is not None:
                return v
            srt, fin = _win(e, w)
            if srt is None:
                v = np.nan
            elif how == "mean":
                v = float(fin.mean())
            elif how == "max":
                v = float(fin.max())
            else:
                v = _q_sorted(srt, _QQ[how])
            cache[key] = v
            return v

        # ---- baseline from first 100 lines
        if y >= 99 and self._lr_base is not None:
            b_med, b_q25, b_q75, b_q90, b_mad, b_fin = self._lr_base
        else:
            Bn = lr_np[:min(100, end)]
            fin = np.isfinite(Bn)
            if fin.sum() >= 5:
                bf = Bn[fin]
                b_med = float(np.median(bf))
                b_q25 = float(np.quantile(bf, 0.25))
                b_q75 = float(np.quantile(bf, 0.75))
                b_q90 = float(np.quantile(bf, 0.90))
                b_mad = float(np.median(np.abs(bf - b_med))) + 0.05
                b_fin = float(fin.mean())
            else:
                b_med = b_q25 = b_q75 = b_q90 = np.nan
                b_mad = 0.2
                b_fin = float(fin.mean()) if len(fin) else 0.0
            if y >= 99:
                self._lr_base = (b_med, b_q25, b_q75, b_q90, b_mad, b_fin)
        out["b_med"] = b_med
        out["b_q25"] = b_q25
        out["b_mad"] = b_mad
        out["b_fin"] = b_fin
        out["pitch"] = self.pitch

        # ---- lr rolling stats and deltas
        for w in (8, 24, 48, 96, 192):
            for how, b in (("q25", b_q25), ("q50", b_med), ("q75", b_q75), ("q90", b_q90)):
                v = R(w, how)
                out[f"lr_{how}_{w}"] = v
                if how == "q25":
                    out[f"d_q25_{w}"] = v - b_q25
                elif how == "q50":
                    out[f"d_q50_{w}"] = v - b_med
                elif how == "q75":
                    out[f"d_q75_{w}"] = v - b_q75
                else:
                    out[f"d_q90_{w}"] = v - b_q90
            out[f"fin_{w}"] = float(np.isfinite(lr_np[max(0, end - w):end]).mean())
            mx = R(w, "max")
            out[f"lr_max_{w}"] = mx
            out[f"d_max_{w}"] = mx - b_q90
        for w in (8, 24, 48, 96, 192):
            out[f"z_q25_{w}"] = out[f"d_q25_{w}"] / b_mad
            out[f"z_q50_{w}"] = out[f"d_q50_{w}"] / b_mad

        # ---- trend (mean/q25 of window w vs value w lines ago)
        for w in (16, 48, 96):
            m1 = R(w, "mean")
            out[f"trend_{w}"] = m1 - (R(w, "mean", end - w) if y >= w else np.nan)
            q1 = R(w, "q25")
            out[f"trend_q25_{w}"] = q1 - (R(w, "q25", end - w) if y >= w else np.nan)

        # ---- lagged reference rise
        for w in (32, 64, 96):
            lag = R(w, "q90", end - w) if y >= w else np.nan
            out[f"rise_{w}"] = R(w, "q25") - lag
            out[f"rise_med_{w}"] = R(w, "q50") - lag

        # ---- expanding median
        fa = lr_np[np.isfinite(lr_np)]
        exp_med = float(np.median(fa)) if fa.size >= 20 else np.nan
        out["exp_med"] = exp_med
        out["d_exp_med"] = R(48, "q25") - exp_med

        # ---- sharp / trdiff / zstd
        for nm, arr in (("sharp", self.sharp), ("trdiff", self.trdiff), ("zstd", self.zstd)):
            a_np = np.asarray(arr[:end], dtype=float)
            if y >= 99 and nm in self._sig_base:
                bm, bmad = self._sig_base[nm]
            else:
                Ba = a_np[:min(100, end)]
                bm = float(np.nanmedian(Ba))
                bmad = float(np.nanmedian(np.abs(Ba - bm))) + 0.05
                if y >= 99:
                    self._sig_base[nm] = (bm, bmad)
            out[f"{nm}_base"] = bm
            for w in (24, 96):
                a = a_np[max(0, end - w):end]
                minp = max(3, w // 8)
                m = float(np.nanmean(a)) if np.isfinite(a).sum() >= minp else np.nan
                out[f"{nm}_d_{w}"] = m - bm
                out[f"{nm}_z_{w}"] = (m - bm) / bmad
                if y >= w:
                    seg = a_np[max(0, end - 2 * w):end - w]
                    prev = float(np.nanmean(seg)) if np.isfinite(seg).sum() >= minp else np.nan
                else:
                    prev = np.nan
                out[f"{nm}_trend_{w}"] = m - prev

        X = np.array([out[k] for k in NAMES], dtype=np.float32).reshape(1, -1)
        return X
