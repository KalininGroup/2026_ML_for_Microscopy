"""Core objects: channel, transform, scene, evidence, action, and sample state."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

EvidenceState = Literal["established", "probable", "undecidable", "hypothesis"]


def state_from_fraction(f: float) -> EvidenceState:
    """State of a conclusion given the fraction of draws in which it holds."""
    if f >= 0.95:
        return "established"
    if f >= 0.70:
        return "probable"
    return "undecidable"


def format_number(v: float, decimals: int | None = None) -> str:
    """Number with `decimals` decimal places, for ledger text.

    Without `decimals`, the shortest float representation is used, so configuration constants appear as written
    ("0.0279").
    """
    return repr(float(v)) if decimals is None else f"{v:.{decimals}f}"


@dataclass
class Channel:
    name: str
    data: np.ndarray  # float64; 2D, or 3D (y, x, energy) in the EDS cube
    mask: np.ndarray  # bool 2D; True = valid value
    px_um: tuple[float, float]  # (dy, dx)
    unit: str
    origin: dict  # file, read sidecar, applied transforms
    energy_kev: np.ndarray | None = None


@dataclass
class Transform:
    fixed: str
    moving: str
    A: np.ndarray  # 2 x 3, maps moving µm to fixed µm, in (y, x)
    cov: np.ndarray  # 6 x 6, covariance of A parameters in the order of A.ravel()
    diag: dict  # z, z_runner_up, z_halves, half_difference_um, width_um, block_agreement

    def apply(self, pts_um: np.ndarray) -> np.ndarray:
        """Maps points (n, 2) in µm, in (y, x), from moving to fixed."""
        return pts_um @ self.A[:, :2].T + self.A[:, 2]

    def inverse(self) -> "Transform":
        """From fixed to moving, with covariance propagated to first order."""
        h_inv = np.linalg.inv(np.vstack([self.A, [0.0, 0.0, 1.0]]))
        # With H = [A; 0 0 1], the small change in the inverse is
        # -L * d(A) * H_inv, where L is the 2 x 2 block of H_inv.
        # In the order of A.ravel(), the Jacobian is -kron(L, transposed H_inv).
        jac = -np.kron(h_inv[:2, :2], h_inv.T)
        return Transform(self.moving, self.fixed, h_inv[:2], jac @ self.cov @ jac.T, dict(self.diag))


@dataclass
class Scene:
    sample: str
    channels: dict[str, Channel]
    transforms: dict[tuple[str, str], Transform]
    findings: list[dict]  # {"kind", "file"|"channel", "detail"}


@dataclass
class Evidence:
    conclusion: str
    value: float | str
    interval: tuple[float, float] | None
    contributions: dict[str, float]  # channel -> log likelihood ratio or variance share
    scale_um: float
    test: str
    state: EvidenceState


@dataclass
class Action:
    kind: str  # "eds_block", "afm_window", "afm_frame", "fire_frame", "eds_map", "se_image"
    footprint_um: tuple[float, float, float, float]  # y0, x0, y1, x1
    cost_s: float
    target: str


@dataclass
class SampleState:
    shape: tuple[int, int]
    px_um: tuple[float, float]
    prob: dict[str, np.ndarray]  # class -> probability per pixel
    height_um: np.ndarray | None
    height_variance: dict[str, np.ndarray]  # band -> variance
    mechanics: dict[str, np.ndarray]  # polymer: stiffness, adhesion
    ledger: list[Evidence]
