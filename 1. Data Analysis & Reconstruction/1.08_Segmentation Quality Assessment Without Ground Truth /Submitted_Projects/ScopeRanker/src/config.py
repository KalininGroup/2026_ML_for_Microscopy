"""Configuration handling. Defaults live in code so the package works without a YAML file."""
from __future__ import annotations
from copy import deepcopy

DEFAULT_CONFIG = {
    "data": {"foreground_label": None, "npz_key": None, "max_voxels": 4_000_000},
    "preprocessing": {"p_low": 1.0, "p_high": 99.0, "smooth_sigma": 1.0},
    "structure": {"min_object_voxels": 8},
    "boundary": {"shift": 2},
    "spatial": {"patch_2d": 32, "patch_3d": 16},
    "uncertainty": {"instability_size": 5, "region_threshold": 0.3, "min_region_voxels": 10},
    "anomaly": {"method": "isolation_forest", "top_fraction": 0.1, "seed": 0},
    "ranking": {
        "group_weights": {"agreement": 1.0, "boundary": 1.0, "structure": 1.0, "spatial": 1.0, "anomaly": 1.0},
        "n_draws": 500, "dirichlet_concentration": 20.0, "clip_z": 3.0,
    },
}


def _merge(base: dict, new: dict) -> dict:
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | None = None, overrides: dict | None = None) -> dict:
    cfg = deepcopy(DEFAULT_CONFIG)
    if path:
        import yaml
        with open(path) as fh:
            _merge(cfg, yaml.safe_load(fh) or {})
    if overrides:
        _merge(cfg, overrides)
    return cfg
