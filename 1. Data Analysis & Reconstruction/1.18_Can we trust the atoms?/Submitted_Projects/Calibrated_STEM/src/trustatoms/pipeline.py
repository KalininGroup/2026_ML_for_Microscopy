"""End-to-end inference for every compared method on one image.

Methods
-------
starter-raw, starter-gaussian : the starter baseline (unchanged), for reference.
fstar                         : F* (fixed finder) on the raw image.
enh-<name>                    : F* on an enhanced image (controlled enhancer comparison).
heatmap                       : U-Net direct atom model (heatmap peaks).
fused   (primary submission)  : heatmap + F* + permissive raw candidates, each scored with a
                                calibrated P(true column) that uses raw-data evidence; keep
                                p > 0.5.

For every method except the starter, the trust layer supplies a per-column calibrated
probability, a per-column positional sigma (px), image confidence = calibrated predicted F1,
and audit flags:
  * ``unsupported``: a reported column whose raw-data probability is < 0.5 (possibly invented)
  * ``erased``: a candidate *not* reported by the method but supported by raw data (p > 0.5)
"""

from pathlib import Path

import joblib
import numpy as np

from .calibrate import expected_f1
from .data import ROOT
from .denoisers import ENHANCERS
from .finder import FinderParams
from .trust import COLUMN_FEATURES, column_table, heatmap_peaks

_STATE = {}


def load_state(params_path=None, trust_path=None, heat_ckpt=None, den_ckpt=None, device="cpu"):
    import json

    params_path = params_path or ROOT / "configs" / "finder_tuned.json"
    _STATE["params"] = FinderParams(**json.loads(Path(params_path).read_text())["params"])
    _STATE["trust"] = joblib.load(trust_path or ROOT / "models" / "trust.joblib")
    _STATE["device"] = device
    _STATE["heat_ckpts"] = heat_ckpt or sorted((ROOT / "checkpoints").glob("unet_heatmap_s*.pt"))
    _STATE["den_ckpt"] = den_ckpt or ROOT / "checkpoints" / "unet_denoise_s0.pt"
    return _STATE


def _unet(kind):
    from .unet import Predictor

    key = "unet_" + kind
    if key not in _STATE:
        if kind == "heatmap":
            from .unet import Ensemble

            _STATE[key] = Ensemble(_STATE["heat_ckpts"], device=_STATE["device"])
        else:
            _STATE[key] = Predictor(_STATE["den_ckpt"], device=_STATE["device"])
    return _STATE[key]


def enhance(name, image):
    if name == "unet_denoise":
        return _unet("denoise")(image)
    return ENHANCERS[name](image)


def _sigma(crlb, kind):
    s = _STATE["trust"]["sigma"][kind]
    return np.sqrt((s["a"] * np.minimum(np.nan_to_num(crlb, nan=5.0), 5)) ** 2 + s["b"] ** 2)


def _agnostic_p(features):
    T = _STATE["trust"]
    return T["agnostic"].predict(features)


def _result(table, p, keep, iso, sigma_kind, extra=None):
    xy = table["xy"]
    f_exp = expected_f1(p, keep) if len(p) else 0.0
    conf = float(iso.predict([f_exp])[0]) if len(p) else 0.0
    res = {
        "xy": xy[keep],
        "confidence": p[keep],
        "sigma": _sigma(table["evidence"]["crlb"], sigma_kind)[keep] if len(p) else np.empty(0),
        "image_confidence": conf,
        "expected_f1": f_exp,
        "unsupported": (p[keep] < 0.5),
        "erased_xy": xy[(~keep) & (p > 0.5)],
        "erased_p": p[(~keep) & (p > 0.5)],
        "candidates_xy": xy,
        "candidates_p": p,
        "candidates_keep": keep,
        "table": table,
    }
    if extra:
        res.update(extra)
    return res


def run_method(method, image):
    P = _STATE["params"]
    T = _STATE["trust"]
    if method.startswith("starter-"):
        from atoms_challenge.baseline import predict

        out = predict(image, 0.0 if method == "starter-raw" else 1.0)
        return {"xy": out["xy"], "confidence": out["confidence"], "image_confidence": out["image_confidence"]}
    if method == "fstar":
        t = column_table(image, None, P)
        p = _agnostic_p(t["features"])
        keep = t["member"][:, 1].astype(bool)
        return _result(t, p, keep, T["iso_agnostic"], "fstar")
    if method.startswith("enh-"):
        name = method[4:]
        enhanced = enhance(name, image)
        t = column_table(image, enhanced, P)
        p = _agnostic_p(t["features"])
        keep = t["member"][:, 0].astype(bool)
        return _result(t, p, keep, T["iso_agnostic"], "fstar", {"enhanced": enhanced})
    if method in ("heatmap", "fused"):
        key = (image.shape, hash(np.asarray(image, np.float64).tobytes()))
        if _STATE.get("heat_cache_key") != key:
            heat, heat_std = _unet("heatmap")(image)
            pts, sc = heatmap_peaks(heat)
            t = column_table(image, None, P, enh_points=pts, enh_scores=sc, heat=heat, heat_std=heat_std)
            _STATE["heat_cache_key"], _STATE["heat_cache"] = key, (heat, heat_std, t)
        heat, heat_std, t = _STATE["heat_cache"]
        if method == "heatmap":
            p = _agnostic_p(t["features"])
            keep = t["member"][:, 0].astype(bool)
            return _result(t, p, keep, T["iso_agnostic"], "heatmap", {"heat": heat, "heat_std": heat_std})
        p = T["fused"].predict(t["features"])
        keep = p > 0.5
        r = _result(t, p, keep, T["iso_fused"], "fused", {"heat": heat, "heat_std": heat_std})
        # audit of the fused output against raw evidence only (enhancer-agnostic model)
        p_raw = _agnostic_p(t["features"])
        r["unsupported"] = p_raw[keep] < 0.5
        r["erased_xy"] = t["xy"][(~keep) & (p_raw > 0.5)]
        r["raw_p"] = p_raw[keep]
        return r
    raise KeyError(method)


assert "log_glrt_z" in COLUMN_FEATURES
