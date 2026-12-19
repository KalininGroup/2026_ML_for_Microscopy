"""Shared utilities for Challenge 2.2: Graphene Force-Field Discovery."""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import logging
import random
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 42
DEFAULT_TRAIN_FRAMES = list(range(40))
DEFAULT_HOLDOUT_FRAMES = list(range(40, 50))
FRAME_DT_SEC = 33.5
GRAPHENE_CC_REF_ANG = 1.420
GRAPHENE_A_REF_ANG = 1.420 * np.sqrt(3.0)  # 2.459512 Å


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Fix Python, NumPy, and (if available) PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass
    return np.random.default_rng(seed)


def ensure_dirs(base_dir: str | Path = ".") -> dict[str, Path]:
    """Create ./src, ./logs, and ./figs directories if needed."""
    base = Path(base_dir)
    dirs = {
        "src": base / "src",
        "logs": base / "logs",
        "figs": base / "figs",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def setup_logger(name: str, log_path: str | Path) -> logging.Logger:
    """Configure a logger writing both to stdout and to a log file."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def load_data(data_dir: str | Path = "data") -> tuple[np.ndarray, dict[int, np.ndarray], list[int]]:
    """Load raw STEM image stack and atomic coordinate dictionary (read-only)."""
    data_dir = Path(data_dir)
    stem_stack = np.load(data_dir / "3DStack13-1-exp.npy")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coord_raw = np.load(data_dir / "3DStack13-1-coord.npy", allow_pickle=True)
    coord_dict = coord_raw[()]
    frame_keys = sorted(int(k) for k in coord_dict.keys())
    coord_clean = {int(k): np.asarray(coord_dict[k], dtype=np.float64) for k in frame_keys}
    return stem_stack, coord_clean, frame_keys


def configure_mpl() -> None:
    """Set publication-quality matplotlib defaults."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
    })


def save_fig(fig: plt.Figure, out_path: str | Path) -> Path:
    """Save a matplotlib figure cleanly and close it."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_json(data: Any, out_path: str | Path) -> Path:
    """Save JSON with NumPy scalar/array conversion."""
    def _default(obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_default)
    return out_path


def load_json(in_path: str | Path) -> Any:
    """Load a JSON file."""
    with open(in_path, "r", encoding="utf-8") as f:
        return json.load(f)
