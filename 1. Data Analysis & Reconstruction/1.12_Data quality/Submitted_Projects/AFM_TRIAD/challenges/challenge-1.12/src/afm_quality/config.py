"""Configuration handling for the AFM image-quality engine (Challenge 1.12).

All scientific constants live in JSON files under ``configs/`` so that every
number used by the score can be audited and regenerated:

* ``configs/scoring.json``     – structural parameters, spike threshold, weights
* ``configs/calibration.json`` – cohort-median reference constants derived from
  the 40 real experimental NHF scans (no quality labels are used)
* ``configs/corruptions.json`` – controlled-corruption levels and seed rule
"""
from __future__ import annotations

import copy
import json
import pathlib
from typing import Any

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


# Structural defaults.  These mirror configs/scoring.json; tests check that the
# two stay in sync.  Calibration constants are intentionally NOT embedded here:
# they must come from configs/calibration.json (or be supplied explicitly).
DEFAULT_SCORING: dict[str, Any] = {
    "units": "nm",
    "trim_margin_px": 12,
    "bands_px": {
        "mid": [1.0, 4.0],
        "coarse": [4.0, 12.0],
    },
    "spike_threshold_sigma": 6.0,
    "spike_reference_fraction": 1.0e-4,
    "line_weights": {"row": 0.5, "col": 0.5},
    "cohort_median_subscore": 75.0,
    "detail_scale_weights": {"mid": 0.8, "coarse": 0.2},
    "weights": {"detail": 0.40, "noise": 0.20, "line": 0.15, "consistency": 0.25},
    "subscore_floor": 0.001,
    "baseline_reference": "higher_is_better_except_roughness",
}


def load_json(path: str | pathlib.Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_json(obj: Any, path: str | pathlib.Path) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=False)
        fh.write("\n")


def default_scoring() -> dict:
    return copy.deepcopy(DEFAULT_SCORING)


def load_scoring_config(path: str | pathlib.Path | None = None) -> dict:
    cfg = default_scoring()
    p = pathlib.Path(path) if path is not None else CONFIG_DIR / "scoring.json"
    if p.exists():
        cfg = _deep_merge(cfg, load_json(p))
    return cfg


def load_calibration(path: str | pathlib.Path | None = None, required: bool = True) -> dict:
    p = pathlib.Path(path) if path is not None else CONFIG_DIR / "calibration.json"
    if not p.exists():
        if required:
            raise FileNotFoundError(
                f"Calibration file not found: {p}. Run `python run.py --calibrate` "
                "with the 40 real NHF files available (or `run.py --all`)."
            )
        return {}
    cal = load_json(p)
    for key in ("d50_mid_nm", "d50_coarse_nm", "noise50_nm", "row50_nm", "col50_nm",
                "ncc50", "p_ncc"):
        if key not in cal:
            raise KeyError(f"calibration file {p} lacks required constant {key!r}")
    return cal


def load_corruption_config(path: str | pathlib.Path | None = None) -> dict:
    p = pathlib.Path(path) if path is not None else CONFIG_DIR / "corruptions.json"
    return load_json(p)


def resolve_data_dir(data_dir: str | pathlib.Path | None = None) -> pathlib.Path:
    """Resolve the read-only NHF data directory (never written to)."""
    import os

    candidates: list[pathlib.Path] = []
    if data_dir is not None:
        candidates.append(pathlib.Path(data_dir))
    env = os.environ.get("AFM_112_DATA_DIR")
    if env:
        candidates.append(pathlib.Path(env))
    candidates.append(pathlib.Path(r"G:\michack-afm\datasets\1.12"))
    candidates.append(PROJECT_ROOT.parent / "datasets" / "1.12")
    for c in candidates:
        if c.exists() and any(c.glob("*.nhf")):
            return c
    raise FileNotFoundError(
        "No NHF data directory with *.nhf files found. Provide --data-dir or set "
        "AFM_112_DATA_DIR. Searched: " + ", ".join(str(c) for c in candidates)
    )


def list_nhf_files(data_dir: str | pathlib.Path) -> list[pathlib.Path]:
    d = pathlib.Path(data_dir)
    files = sorted(d.glob("*.nhf"), key=lambda p: p.name)
    if not files:
        raise FileNotFoundError(f"No *.nhf files in {d}")
    return files
