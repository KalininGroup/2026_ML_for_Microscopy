"""Shared pytest fixtures and synthetic pattern helpers (Challenge 1.12)."""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from afm_quality import load_calibration, load_corruption_config, load_scoring_config  # noqa: E402
from afm_quality.config import resolve_data_dir  # noqa: E402


def synthetic_texture(n: int = 192, seed: int = 11, amp_mid: float = 0.12,
                      amp_coarse: float = 0.15, amp_rows: float = 0.20) -> np.ndarray:
    """Deterministic multi-scale surface pattern in nm (no noise)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n]
    w = rng.standard_normal((n, n))
    mid = gaussian_filter(w, 2.0, mode="reflect") - gaussian_filter(w, 6.0, mode="reflect")
    mid = mid / mid.std() * amp_mid
    w2 = rng.standard_normal((n, n))
    coarse = gaussian_filter(w2, 8.0, mode="reflect") - gaussian_filter(w2, 24.0, mode="reflect")
    coarse = coarse / coarse.std() * amp_coarse
    rows = gaussian_filter(rng.standard_normal((n, 1)), 1.5, mode="reflect")
    rows = rows / rows.std() * amp_rows
    return mid + coarse + rows + 0.05 * np.sin(xx / 7.0)


def make_pair(n: int = 192, seed: int = 1, noise: float = 0.02,
              amp_mid: float = 0.12, amp_coarse: float = 0.15, amp_rows: float = 0.20,
              tilt: bool = True):
    """Return (Forward_nm, Backward_nm, truth_nm) with shared topography + independent noise."""
    rng = np.random.default_rng(seed)
    truth = synthetic_texture(n, seed=seed + 100, amp_mid=amp_mid, amp_coarse=amp_coarse, amp_rows=amp_rows)
    yy, xx = np.mgrid[0:n, 0:n]
    plane_F = (1000.0 + 0.02 * xx - 0.015 * yy) if tilt else 0.0
    plane_B = (1000.0 + 0.018 * xx - 0.012 * yy) if tilt else 0.0
    F = truth + plane_F + noise * rng.standard_normal((n, n))
    B = truth + plane_B + noise * rng.standard_normal((n, n))
    return F, B, truth


@pytest.fixture(scope="session")
def cfg():
    return load_scoring_config()


@pytest.fixture(scope="session")
def cal():
    return load_calibration()


@pytest.fixture(scope="session")
def corr_cfg():
    return load_corruption_config()


@pytest.fixture(scope="session")
def synthetic_pair():
    return make_pair()


@pytest.fixture(scope="session")
def data_dir():
    try:
        return resolve_data_dir(None)
    except FileNotFoundError:
        return None
