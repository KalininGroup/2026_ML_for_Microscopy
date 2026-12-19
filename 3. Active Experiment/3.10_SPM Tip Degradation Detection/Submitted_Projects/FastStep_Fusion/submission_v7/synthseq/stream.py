# -*- coding: utf-8 -*-
"""Streaming causal SynthSeq detector (NumPy/SciPy-only) + batch equivalence helpers.

Protocol: Detector(scan_info); step(y, row_trace, row_retrace) -> (p_deg, class_probs[5]);
predictions at y>=103 only (p=0 before).  Uses only rows 0..y and is deterministic.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402
import model_numpy as MN  # noqa: E402

MIN_ONSET = F.MIN_ONSET
SPANS = (4, 16, 64, 256)


def _ctx_indices():
    return [F.BASE_NAMES.index(F.CTX_RAW_IDX[nm]) for nm in F.EXTRA_NAMES[3:]]


class SynthSeqDetector:
    """Strictly causal streaming detector for one scan."""

    def __init__(self, scan_info, model_path=None, floors=None):
        if model_path is None:
            model_path = HERE / "models" / "synthseq_mlp.npz"
        exp, z = MN.load_npz(str(model_path))
        self.exp = exp
        self.floors = np.asarray(floors if floors is not None else z["floors"], np.float64)
        self.pitch = float(scan_info.get("pixel_size_nm", 1.0))
        self.n_lines = int(scan_info.get("n_lines", 1024))
        self.n_columns = int(scan_info.get("n_columns", 1024))
        self.pitch_is5 = 1.0 if self.pitch > 2.5 else 0.0
        self.ctx_idx = _ctx_indices()
        n = self.n_lines
        self.Xt = np.empty((min(100, n), F.N_BASE), np.float64)
        self.z_buf = np.zeros((n, F.N_BASE), np.float32)
        self.med = None
        self.scale = None
        self.emas = None
        self.prev_trace = None
        self.prev_retrace = None
        self.ready = False
        self.clean_probs = np.array([1.0, 0.0, 0.0, 0.0, 0.0], np.float64)

    def _ema_init(self, z0):
        return {s: z0.astype(np.float64).copy() for s in SPANS}

    def _mem_row(self, y):
        zb = self.z_buf
        zy = zb[y].astype(np.float64)
        seg = zb[:y + 1]
        max6 = seg[max(0, y - 5):y + 1].max(axis=0).astype(np.float64)
        max16 = seg[max(0, y - 15):y + 1].max(axis=0).astype(np.float64)
        max32 = seg[max(0, y - 31):y + 1].max(axis=0).astype(np.float64)
        maxW = seg[max(0, y - 255):y + 1].max(axis=0).astype(np.float64)
        maxW_prev = seg[max(0, y - 256):y].max(axis=0).astype(np.float64) if y > 0 else zy
        last = zy - (zb[y - 1].astype(np.float64) if y > 0 else zy)
        peak_before = zy - maxW_prev
        if y < F.LAG:
            old_seg = seg
        else:
            # matches features.memory_features: rows [y-(WIN-1) .. y-LAG] (<= WIN-LAG rows)
            start = max(0, y - (F.WIN - 1))
            old_seg = seg[start:y - F.LAG + 1]
        old_max = old_seg.max(axis=0).astype(np.float64)
        old_mean = old_seg.mean(axis=0).astype(np.float64)
        e4 = self.emas[4] - old_mean
        e16 = self.emas[16] - old_mean
        e64 = self.emas[64] - old_mean
        e256 = self.emas[256]
        rec6 = max6 - old_max
        rec16 = max16 - old_max
        rec32 = max32 - old_max
        peak_old = np.maximum(maxW, old_max) - old_max
        mem = np.concatenate([zy, last, peak_before, rec6, rec16, rec32,
                              e4, e16, e64, e256, old_mean, peak_old])
        yv = float(min(y, 383))
        extras = np.concatenate([
            [self.pitch_is5, yv / 1024.0, np.log1p(yv) / 7.0],
            self.med[self.ctx_idx],
        ])
        X = np.concatenate([mem, extras]).astype(np.float32)
        return X

    def step(self, y, row_trace, row_retrace):
        y = int(y)
        tr = np.asarray(row_trace, np.float64)
        rt = np.asarray(row_retrace, np.float64)
        if y == 0 or self.prev_trace is None:
            tr2 = tr[None, :]
            rt2 = rt[None, :]
        else:
            tr2 = np.stack([self.prev_trace, tr])
            rt2 = np.stack([self.prev_retrace, rt])
        self.prev_trace = tr
        self.prev_retrace = rt
        Xraw = F.base_row_features(tr2, rt2, self.pitch)[-1]
        Xt_row = F.transform_base(Xraw[None, :])[0]
        if y < 99:
            self.Xt[y] = Xt_row
            return 0.0, self.clean_probs.copy()
        if y == 99:
            self.Xt[y] = Xt_row
            med, mad = F.scan_baseline_stats(self.Xt[:100])
            self.med = med
            self.scale = np.maximum(mad, self.floors)
            z0 = np.clip((self.Xt[:100] - med[None, :]) / self.scale[None, :],
                         -F.CLIP_Z, F.CLIP_Z).astype(np.float32)
            self.z_buf[:100] = z0
            self.emas = {}
            for s in SPANS:
                a = 2.0 / (s + 1.0)
                e = z0[0].astype(np.float64).copy()
                for t in range(1, 100):
                    e = (1.0 - a) * e + a * z0[t].astype(np.float64)
                self.emas[s] = e
            self.ready = True
            return 0.0, self.clean_probs.copy()
        # y >= 100
        if not self.ready:
            # e.g. scan shorter than 100 lines: stay silent
            return 0.0, self.clean_probs.copy()
        zrow = np.clip((Xt_row - self.med) / self.scale, -F.CLIP_Z, F.CLIP_Z).astype(np.float32)
        if y < self.n_lines:
            self.z_buf[y] = zrow
        for s in SPANS:
            a = 2.0 / (s + 1.0)
            self.emas[s] = (1.0 - a) * self.emas[s] + a * zrow.astype(np.float64)
        X = self._mem_row(y)
        probs = MN.predict_probs(X[None, :], self.exp)[0].astype(np.float64)
        p = 0.0 if y < MIN_ONSET else float(1.0 - probs[0])
        return p, probs

    def finalize(self):
        return None


def batch_predict_scan(trace, retrace, pitch, exp=None, floors=None, model_path=None):
    """Offline causal equivalent: returns (p_deg (T,), cls_last (5,))."""
    if exp is None:
        if model_path is None:
            model_path = HERE / "models" / "synthseq_mlp.npz"
        exp, z = MN.load_npz(str(model_path))
        if floors is None:
            floors = z["floors"]
    X = F.scan_features(np.asarray(trace, np.float64), np.asarray(retrace, np.float64),
                        float(pitch), np.asarray(floors, np.float64))
    probs = MN.predict_probs(X, exp)
    p = 1.0 - probs[:, 0]
    p[:MIN_ONSET] = 0.0
    return p.astype(np.float32), probs[-1].astype(np.float32)
