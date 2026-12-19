# -*- coding: utf-8 -*-
"""Causal per-row raw-image features for the trigger-aligned classifier (3.10 v7).

NumPy/SciPy-only, ~0.2-0.4 ms per 1024-pixel row.  Uses only the current row and
the previous row (the first row returns zeros for row-difference features).
Feature definitions are shared with the offline training-set builder so that
training and runtime inputs are bit-comparable.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

RAW_SIGNAL_NAMES = (
    "hp_rms", "hp_absmax", "grad_rms", "grad_absmax", "grad_asym",
    "rd_pos_mass", "rd_pos_l2", "rd_pos_max", "rd_neg_mass", "rd_neg_l2", "rd_neg_max",
    "rd_npos", "rd_nneg", "rd_asym",
    "acf_b1", "acf_b2", "acf_b3", "acf_b4", "acf_max", "acf_lag_nm",
    "high3_frac", "z_range", "flat_frac",
)
N_RAW = len(RAW_SIGNAL_NAMES)
_I = {k: i for i, k in enumerate(RAW_SIGNAL_NAMES)}


def _acf_bands(pixel_size_nm, nx=1024):
    bands = []
    for a, b in ((4.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 40.0)):
        lo = max(1, int(np.ceil(a / pixel_size_nm - 1e-9)))
        hi = min(nx - 1, int(np.floor(b / pixel_size_nm + 1e-9)))
        if hi < lo:
            lag = int(np.clip(round(0.5 * (a + b) / pixel_size_nm), 1, nx - 1))
            lags = np.array([lag], dtype=np.int64)
        else:
            lags = np.arange(lo, hi + 1, dtype=np.int64)
        bands.append(lags)
    maxlag = int(np.clip(np.floor(40.0 / pixel_size_nm + 1e-9), 1, min(64, nx - 1)))
    return bands, maxlag


class RawRowFeatures:
    """Streaming raw-row feature extractor. Call step(y, trace_row, retrace_row)."""

    def __init__(self, pixel_size_nm=1.0, n_columns=1024):
        self.pitch = float(pixel_size_nm)
        self.nx = int(n_columns)
        self.bands, self.maxlag = _acf_bands(self.pitch, self.nx)
        self.prev_zc = None
        self.last = np.zeros(N_RAW, dtype=np.float64)

    def step(self, y, row_trace, row_retrace):
        tr = np.asarray(row_trace, dtype=np.float64)
        rt = np.asarray(row_retrace, dtype=np.float64)
        nx = tr.size
        if nx != self.nx:
            self.nx = nx
            self.bands, self.maxlag = _acf_bands(self.pitch, nx)
        diff = tr - rt
        off = float(np.median(diff))
        sig = 1.4826 * float(np.median(np.abs(diff - off))) / 1.4142135623730951
        if sig < 0.01:
            sig = 0.01
        z = np.minimum(tr, rt + off)
        zc = z - float(np.median(z))
        # high-pass and gradient
        hp = zc - gaussian_filter1d(zc, 3.0)
        hp_rms = float(np.sqrt(np.mean(hp * hp)))
        hp_absmax = float(np.max(np.abs(hp)))
        g = np.diff(zc)
        grad_rms = float(np.sqrt(np.mean(g * g)))
        grad_absmax = float(np.max(np.abs(g)))
        g_sum = float(np.sum(g))
        g_abs = float(np.sum(np.abs(g))) + 1e-12
        grad_asym = float(np.log1p(0.5 * (g_abs + g_sum)) - np.log1p(0.5 * (g_abs - g_sum)))
        # row difference
        if self.prev_zc is None:
            pos_mass = pos_l2 = pos_max = neg_mass = neg_l2 = neg_max = 0.0
            npos = nneg = 0
            asym = 0.0
        else:
            d = zc - self.prev_zc
            d = d - float(np.median(d))
            pos = np.maximum(d, 0.0)
            neg = np.maximum(-d, 0.0)
            pos_mass = float(pos.mean())
            pos_l2 = float(np.sqrt(np.mean(pos * pos)))
            pos_max = float(pos.max())
            neg_mass = float(neg.mean())
            neg_l2 = float(np.sqrt(np.mean(neg * neg)))
            neg_max = float(neg.max())
            npos = int((pos > 3.0 * sig).sum())
            nneg = int((neg > 3.0 * sig).sum())
            asym = float(np.log1p(pos.sum()) - np.log1p(neg.sum()))
        self.prev_zc = zc
        # gradient autocorrelation (FFT)
        gg = g - g.mean()
        F = np.fft.rfft(gg)
        ac = np.fft.irfft(F * np.conj(F), nx)
        den = float(ac[0]) + 1e-12
        ac = ac / den
        bvals = [float(ac[lags].mean()) for lags in self.bands]
        seg = ac[1:self.maxlag + 1]
        if seg.size:
            k = int(np.argmax(seg))
            acf_max = float(seg[k])
            acf_lag_nm = float((k + 1) * self.pitch)
        else:
            acf_max = 0.0
            acf_lag_nm = 0.0
        # plateau / flatness
        k20 = max(1, int(round(0.2 * (nx - 1))))
        p20 = float(np.partition(zc, k20)[k20])
        high3_frac = float((zc > p20 + 3.0).mean())
        k01 = max(1, int(round(0.01 * (nx - 1))))
        k99 = max(1, int(round(0.99 * (nx - 1))))
        zrange = float(np.partition(zc, k99)[k99] - np.partition(zc, k01)[k01])
        flat_frac = float((np.abs(g) < 0.3).mean())
        out = np.array([
            hp_rms, hp_absmax, grad_rms, grad_absmax, grad_asym,
            pos_mass, pos_l2, pos_max, neg_mass, neg_l2, neg_max,
            npos, nneg, asym,
            bvals[0], bvals[1], bvals[2], bvals[3], acf_max, acf_lag_nm,
            high3_frac, zrange, flat_frac,
        ], dtype=np.float64)
        self.last = out
        return out
