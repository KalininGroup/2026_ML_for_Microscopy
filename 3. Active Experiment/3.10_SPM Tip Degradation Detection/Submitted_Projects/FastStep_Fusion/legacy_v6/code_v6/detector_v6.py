# -*- coding: utf-8 -*-
"""Submission Detector v6 for challenge 3.10 (SPM Tip Degradation Detection).

v6 = v5 detection (max of det_synth_v2/v3 HistGBDT) + radius/surface modules unchanged,
with an anchor-consistent classifier:
  * anchor rule (identical in training, offline evaluation and deployment):
        ystar = first y >= 103 with det-v1 p_deg(y) >= 0.9894
                else argmax_{y >= 103} det-v1 p_deg(y)      (no constant-512 fallback)
  * 4-class HistGBDT trained on all degraded synthetic training scans whose det-v1
    anchor lies at y >= 103 (train_synth_cls_v2.py / cls_v3_experiments.py: model
    cls_synth_v3_model.joblib).  Lines < 103 are never used as anchor (the spec bounds
    the onset to 103..921; offline features before line 100 use future rows).

Streaming protocol:
    det = Detector(scan_info)
    p_deg, class_probs = det.step(y, row_trace, row_retrace)   # y = 0..n_lines-1
    out = det.finalize()   # {"tip_radius_per_line", "surface"}

Components
  * per-line features: official apparent log-radius + 12 residual rungs, noise sigma,
    high-frequency sharpness, zstd, trdiff; 105 causal window features (online_feats)
  * p_deg: synthetic-trained HistGradientBoosting (train_synth_det.py)
  * class_probs[1:4]: synthetic-trained 4-class HistGradientBoosting on anchor-aligned
    features, computed at the last line (train_synth_cls.py)
  * tip_radius_per_line: synthetic-trained per-line radius regressor on centred
    window features of the log-radius series (explore_radius2.py)
  * surface: level_image + erode_rows with the estimated per-line tip radius
"""
import os
_THREAD_ENV_SET = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # avoid OpenMP thread-team thrashing on single-row predicts

import sys
from pathlib import Path

import numpy as np
import joblib
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(HERE))

from detector import (  # noqa: E402
    CONFIG, RADII_NM, _LOG_RADII, cap_profile, opening_1d, combine_channels, upsample,
    apparent_log_radius, cone_sphere_kernel, erode_rows, level_image,
)
from online_feats import OnlineFeatures  # noqa: E402
from online_levels import OnlineLevelFeatures  # noqa: E402
from stream_features import cls_features, radius_features  # noqa: E402


MODELS = HERE / "models"
if not MODELS.exists():
    MODELS = WS / "synth"

_DET2_PACK = joblib.load(MODELS / "det_synth_v2_model.joblib")
_DET2 = _DET2_PACK["model"] if isinstance(_DET2_PACK, dict) else _DET2_PACK
_DET3_PACK = joblib.load(MODELS / "det_synth_v3_model.joblib")
_DET3 = _DET3_PACK["model"] if isinstance(_DET3_PACK, dict) else _DET3_PACK
_DET_V1 = joblib.load(MODELS / "det_synth_v1_model.joblib")
_CLS = joblib.load(MODELS / "cls_synth_v3_model.joblib")
_RAD = joblib.load(MODELS / "radius_v1_model.joblib")
_RAD2 = joblib.load(MODELS / "radius_v2_model.joblib")

TAU_ANCHOR = 0.9894   # v1-model p_deg threshold used to anchor class features (matches cls training)
MIN_ONSET = 103
R0_DEFAULT = 2.0
EROSION_DEPTH_NM = 12.0
LADDER_RATIO = 1.25


def _dummy_cls_names():
    n = 8
    d = {"lr": np.full(1024, np.nan), "levels": np.full((1024, 12), np.nan),
         "sigma": np.full(1024, np.nan), "sharp": np.full(1024, np.nan),
         "trdiff": np.full(1024, np.nan), "zstd": np.full(1024, np.nan)}
    return list(cls_features(d, 512, 1.0, -1).keys())


_CLS_NAMES = _dummy_cls_names()


def lr_rich(row_trace, row_retrace, pixel_size_nm, config=CONFIG):
    """Official apparent_log_radius plus residual levels at each radius rung."""
    z, sigma = combine_channels(row_trace, row_retrace)
    factor = max(1, int(round(pixel_size_nm / config["work_step_nm"])))
    if factor > 1:
        z = upsample(z, factor)
    step = pixel_size_nm / factor
    threshold = max(config["noise_sigmas"] * sigma, config["residual_floor_nm"])
    kth = config["count"] * factor
    previous = 0.0
    levels = np.full(len(RADII_NM), np.nan)
    for i, radius in enumerate(RADII_NM):
        residual = z - opening_1d(z, cap_profile(radius, step, config["cap_fraction"]))
        level = np.partition(residual, -kth)[-kth]
        levels[i] = level
        if level > threshold:
            if i == 0:
                lr = float(_LOG_RADII[0])
            else:
                part = (threshold - previous) / (level - previous)
                lr = float(_LOG_RADII[i - 1] + part * (_LOG_RADII[i] - _LOG_RADII[i - 1]))
            return lr, levels, float(sigma), float(threshold)
        previous = max(level, 0.0)
    return float("nan"), levels, float(sigma), float(threshold)


class Detector:
    def __init__(self, scan_info):
        self.pitch = float(scan_info["pixel_size_nm"])
        self.r0 = float(scan_info.get("nominal_R0_nm", R0_DEFAULT))
        self.alpha = float(scan_info.get("nominal_alpha_deg", 15.0))
        self.n_lines = int(scan_info.get("n_lines", 1024))
        self.n_columns = int(scan_info.get("n_columns", 1024))
        self.feats = OnlineFeatures(self.pitch)
        self.lfeats = OnlineLevelFeatures()
        self.trace, self.retrace = [], []
        self.lr, self.levels, self.sigma = [], [], []
        self.sharp, self.trdiff, self.zstd = [], [], []
        self.pdeg = []
        self.p1 = []
        self.ystar = -1

    # ------------------------------------------------------------------ streaming
    def step(self, y, row_trace, row_retrace):
        if y != len(self.pdeg):
            raise ValueError("lines must arrive in order, starting at 0")
        tr = np.array(row_trace, dtype=np.float32)
        rt = np.array(row_retrace, dtype=np.float32)
        self.trace.append(tr); self.retrace.append(rt)
        lr, levels, sigma, _ = lr_rich(tr, rt, self.pitch, CONFIG)
        z, sig = combine_channels(tr, rt)
        hp = z - gaussian_filter1d(z, 3.0)
        sharp = float(np.sqrt(np.mean(hp * hp)))
        trdiff = float(sig)
        zstd = float(np.std(z))
        self.lr.append(lr); self.levels.append(levels); self.sigma.append(sigma)
        self.sharp.append(sharp); self.trdiff.append(trdiff); self.zstd.append(zstd)

        x = self.feats.update(lr, sharp, trdiff, zstd)
        p1 = float(np.clip(_DET_V1.predict_proba(x)[0, 1], 0.0, 1.0))
        self.p1.append(p1)
        if self.ystar < 0 and y >= MIN_ONSET and p1 >= TAU_ANCHOR:
            self.ystar = y
        x2 = self.lfeats.update(levels, sigma)
        x = np.concatenate([x, x2], axis=1)
        if y < MIN_ONSET:
            p = 0.0
        else:
            p2 = float(_DET2.predict_proba(x)[0, 1])
            p3 = float(_DET3.predict_proba(x)[0, 1])
            p = float(np.clip(max(p2, p3), 0.0, 1.0))
        self.pdeg.append(p)
        if y == self.n_lines - 1:
            probs = self._class_probs(p)
        else:
            probs = np.array([1.0 - p, p / 4.0, p / 4.0, p / 4.0, p / 4.0])
        return p, probs

    def _class_probs(self, p):
        d = {
            "lr": np.asarray(self.lr, float), "levels": np.asarray(self.levels, float),
            "sigma": np.asarray(self.sigma, float), "sharp": np.asarray(self.sharp, float),
            "trdiff": np.asarray(self.trdiff, float), "zstd": np.asarray(self.zstd, float),
        }
        if self.ystar >= 0:
            ystar = int(self.ystar)
        else:
            seg = np.asarray(self.p1[MIN_ONSET:], float)
            seg = np.where(np.isfinite(seg), seg, -1.0)
            ystar = MIN_ONSET + (int(np.argmax(seg)) if len(seg) else 0)
        f = cls_features(d, ystar, self.pitch, self.ystar)
        X = np.array([[f[k] for k in _CLS_NAMES]], float)
        q = _CLS.predict_proba(X)[0]
        classes = list(_CLS.classes_)
        probs = np.zeros(5)
        probs[0] = 1.0 - p
        for cls, val in zip(classes, q):
            probs[int(cls)] = p * float(val)
        probs = np.clip(probs, 0.0, None)
        s = probs.sum()
        probs = probs / s if s > 0 else np.array([1.0, 0, 0, 0, 0])
        return probs

    # ------------------------------------------------------------------ finalize
    def radius_per_line(self):
        n = len(self.lr)
        lr = np.asarray(self.lr, float)
        sharp = np.asarray(self.sharp, float); zstd = np.asarray(self.zstd, float)
        X, _ = radius_features(lr, sharp, zstd, self.pitch)
        rad = 0.5 * (_RAD["model"].predict(X) + _RAD2["model"].predict(X))
        rad = np.where(np.isfinite(rad), rad, self.r0)
        return np.maximum(rad, self.r0)

    def finalize(self):
        radius = self.radius_per_line()
        image = level_image(np.array(self.trace), np.array(self.retrace))
        tip = self.r0 * LADDER_RATIO ** np.round(
            np.log(np.maximum(radius, self.r0) / self.r0) / np.log(LADDER_RATIO))
        depth = min(EROSION_DEPTH_NM, float(np.ptp(image)))
        surface = erode_rows(image, tip, self.pitch, depth, self.alpha) if depth > 0 else image
        return {"tip_radius_per_line": radius.astype(np.float32),
                "surface": surface.astype(np.float32)}
