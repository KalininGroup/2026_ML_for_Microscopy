"""Public engine API: ``assess_image`` / ``assess_pair``.

Example
-------
>>> from afm_quality import assess_image
>>> result = assess_image(r"G:\\michack-afm\\datasets\\1.12\\Albert_A_1.nhf")
>>> result["score"], result["subscores"]
(48.7..., {'detail': ..., 'noise': ..., 'line': ..., 'consistency': ...})

Arrays passed directly to :func:`assess_pair` must be in nanometres.  NHF
files are loaded with the shared ``afm_nhf_io`` package and converted from
metres to nanometres automatically (unit string recorded in the result).
"""
from __future__ import annotations

import pathlib
from typing import Any

import numpy as np

from . import config as cfgmod
from .baselines import baseline_table
from .features import compute_features, prepare_pair
from .scoring import SUBSCORE_NAMES, combine_subscores, subscores_from_features


def _merge_config(config: dict | None, scoring_path: str | pathlib.Path | None = None) -> dict:
    base = cfgmod.load_scoring_config(scoring_path)
    if config:
        base = cfgmod._deep_merge(base, config)
    return base


def _session_from_name(name: str) -> str:
    stem = pathlib.Path(name).stem
    return stem.split("_")[0] if "_" in stem else "unknown"


def load_nhf_pair(path: str | pathlib.Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load Forward/Backward Topography of one NHF file in nm, plus metadata."""
    from afm_nhf_io import load_image  # lazy: only needed for NHF input

    p = pathlib.Path(path)
    img = load_image(p)
    for dname, d in (("forward", img.forward), ("backward", img.backward)):
        if "Topography" not in d:
            raise KeyError(f"{p.name}: {dname} scan lacks Topography channel; available={sorted(d)}")
    unit = str(img.units.get("Topography", "")).strip().lower()
    if unit in ("m", "meter", "metre", "meters", "metres"):
        scale = 1e9
    elif unit in ("nm", "nanometer", "nanometre", "nanometers", "nanometres"):
        scale = 1.0
    else:
        raise ValueError(f"{p.name}: unsupported Topography unit {unit!r}; expected 'm' or 'nm'")
    F = np.asarray(img.forward["Topography"], dtype=np.float64) * scale
    B = np.asarray(img.backward["Topography"], dtype=np.float64) * scale
    params = img.params if isinstance(img.params, dict) else {}
    meta: dict[str, Any] = {
        "source": str(p),
        "file": p.name,
        "session_prefix": _session_from_name(p.name),
        "channel": "Topography",
        "raw_unit": unit,
        "unit_scale_to_nm": scale,
        "shape": list(img.shape),
        "measurement": getattr(img, "measurement", ""),
        "n_forward_channels": len(img.forward),
        "n_backward_channels": len(img.backward),
    }
    for key in ("created", "item_name", "probe_model", "probe_uuid", "probe_k",
                "resonance_frequency", "setpoint", "wavemode_amplitude",
                "rect_axis_range", "rect_rotation", "scan_line_rate", "scan_direction"):
        if key in params:
            val = params[key]
            try:
                if isinstance(val, np.generic):
                    val = val.item()
                elif isinstance(val, np.ndarray):
                    val = val.tolist()
            except Exception:
                val = str(val)
            meta[key] = val
    return F, B, meta


def assess_pair(
    forward_nm: np.ndarray,
    backward_nm: np.ndarray,
    config: dict | None = None,
    calibration: dict | None = None,
    meta: dict | None = None,
    scoring_path: str | pathlib.Path | None = None,
    calibration_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Assess a forward/backward topography pair given in nanometres."""
    cfg = _merge_config(config, scoring_path)
    cal = calibration if calibration is not None else cfgmod.load_calibration(calibration_path)

    prepared = prepare_pair(forward_nm, backward_nm, margin=int(cfg["trim_margin_px"]))
    features = compute_features(prepared, cfg)
    subs = subscores_from_features(features, cal, cfg)
    score = combine_subscores(subs, cfg)
    baselines = baseline_table(features, score)

    warnings: list[str] = []
    if prepared.n_nonfinite_replaced:
        warnings.append(f"nonfinite_pixels_replaced={prepared.n_nonfinite_replaced}")
    if features["ncc_mid"] <= 0.0:
        warnings.append("no_reproducible_midband_signal_ncc<=0")
    if features["spike_fraction"] > 0.01:
        warnings.append(f"high_spike_fraction={features['spike_fraction']:.4g}")
    if features["coh_mid_nm"] < 0.25 * float(cal["d50_mid_nm"]):
        warnings.append("very_low_midband_detail")
    if features["genuine_detail_nm"] < 0.25 * float(cal["cohort_feature_summary"]["genuine_detail_nm"]["median"]):
        warnings.append("very_low_reproducible_detail")
    if features["noise_sigma_nm"] > 4.0 * float(cal["noise50_nm"]):
        warnings.append("very_high_noise")
    if any(v <= float(cfg.get("subscore_floor", 1e-3)) * 1.0001 for v in subs.values()):
        warnings.append("subscore_at_floor")

    result: dict[str, Any] = {
        "score": float(score),
        "subscores": {k: float(subs[k]) for k in SUBSCORE_NAMES},
        "features": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                     for k, v in features.items()},
        "baselines": baselines,
        "weights": {k: float(cfg["weights"][k]) for k in SUBSCORE_NAMES},
        "calibration_used": {k: cal[k] for k in ("d50_mid_nm", "d50_coarse_nm", "noise50_nm",
                                                 "row50_nm", "col50_nm", "ncc50", "p_ncc")},
        "warnings": warnings,
        "meta": dict(meta) if meta else {},
    }
    return result


def assess_image(image_or_path: Any, config: dict | None = None,
                 calibration: dict | None = None,
                 scoring_path: str | pathlib.Path | None = None,
                 calibration_path: str | pathlib.Path | None = None) -> dict[str, Any]:
    """Assess one AFM image.

    Parameters
    ----------
    image_or_path :
        * ``str`` / ``pathlib.Path`` to a Nanosurf ``.nhf`` file, or
        * an ``afm_nhf_io.ImageData``-like object with ``forward``/``backward``
          channel dicts, or
        * a mapping ``{"forward": array_nm, "backward": array_nm, ...}`` or a
          ``(forward_nm, backward_nm)`` tuple (arrays in nm).
    config : optional dict overriding entries of ``configs/scoring.json``.
    calibration : optional calibration dict (defaults to ``configs/calibration.json``).
    """
    meta: dict[str, Any] = {}
    if isinstance(image_or_path, (str, pathlib.Path)):
        p = pathlib.Path(image_or_path)
        if p.suffix.lower() == ".nhf":
            if not p.exists():
                raise FileNotFoundError(f"NHF file not found: {p}")
            F, B, meta = load_nhf_pair(p)
        else:
            raise ValueError(f"unsupported file type {p.suffix!r}; pass .nhf or arrays")
    elif isinstance(image_or_path, dict):
        F = np.asarray(image_or_path["forward"], dtype=np.float64)
        B = np.asarray(image_or_path["backward"], dtype=np.float64)
        meta = {k: v for k, v in image_or_path.items() if k not in ("forward", "backward")}
    elif isinstance(image_or_path, (tuple, list)) and len(image_or_path) == 2:
        F = np.asarray(image_or_path[0], dtype=np.float64)
        B = np.asarray(image_or_path[1], dtype=np.float64)
    elif hasattr(image_or_path, "forward") and hasattr(image_or_path, "backward"):
        obj = image_or_path
        unit = str(getattr(obj, "units", {}).get("Topography", "m")).strip().lower()
        scale = 1e9 if unit in ("m", "meter", "metre", "meters", "metres") else 1.0
        F = np.asarray(obj.forward["Topography"], dtype=np.float64) * scale
        B = np.asarray(obj.backward["Topography"], dtype=np.float64) * scale
        meta = {"source": getattr(obj, "path", "<ImageData>"), "raw_unit": unit,
                "unit_scale_to_nm": scale, "shape": list(obj.shape)}
    else:
        raise TypeError("image_or_path must be an .nhf path, ImageData, {'forward','backward'} or (F, B)")

    return assess_pair(F, B, config=config, calibration=calibration, meta=meta,
                       scoring_path=scoring_path, calibration_path=calibration_path)


def explain_score(result: dict[str, Any]) -> str:
    """Human-readable per-feature breakdown of one assessment."""
    s = result["subscores"]
    f = result["features"]
    w = result["weights"]
    c = result["calibration_used"]
    lines = [
        f"Quality score Q = {result['score']:.2f} / 100  (weighted geometric mean)",
        f"  Detail        {s['detail']:6.1f}  (w={w['detail']:.2f})  coh_mid={f['coh_mid_nm']:.4f} nm, "
        f"coh_coarse={f['coh_coarse_nm']:.4f} nm, combined={f['genuine_detail_nm']:.4f} nm",
        f"  Noise         {s['noise']:6.1f}  (w={w['noise']:.2f})  noise_sigma={f['noise_sigma_nm']:.4f} nm",
        f"  Line/Artifact {s['line']:6.1f}  (w={w['line']:.2f})  row_excess={f['row_offset_excess_nm']:.4f} nm, "
        f"col_excess={f['col_offset_excess_nm']:.4f} nm, spikes={f['spike_fraction']:.3g} "
        f"({f['n_spike_pixels']} px)",
        f"  Consistency   {s['consistency']:6.1f}  (w={w['consistency']:.2f})  ncc_mid={f['ncc_mid']:.3f}, "
        f"ncc_coarse={f['ncc_coarse']:.3f}, ncc_full={f['ncc_full_detrended']:.3f}",
        f"  Reference (cohort medians): mid={c['d50_mid_nm']:.4f} nm, coarse={c['d50_coarse_nm']:.4f} nm, "
        f"noise={c['noise50_nm']:.4f} nm, row={c['row50_nm']:.4f} nm, col={c['col50_nm']:.4f} nm, "
        f"ncc={c['ncc50']:.3f}",
        f"  Baselines: Rq={f['Rq_T_nm']:.4f} nm, SNR(Rq/sigma)={f['snr_Rq']:.2f}, "
        f"Laplacian var={f['lapvar_T_nm2']:.4f} nm^2, Brenner={f['brenner_T_nm2']:.4f} nm^2",
    ]
    if result.get("warnings"):
        lines.append("  Warnings: " + "; ".join(result["warnings"]))
    return "\n".join(lines)
