"""The mobility ladder D(k): diffusion coefficient of a particle holding k bonds.

Model of record (07 § 1 item 3; fitted in WP2 by scripts/fit_emission.py):

    D(k) = D_anchor / (k + δ),   k = 1 … N

Physical reading: a particle held by k lipid anchors feels the friction of its k anchors plus a
constant term of its own (hydrodynamic drag of the capsid near the bilayer), ξ(k) = ξ_a (k + δ),
so δ is the particle's own drag in units of one anchor's drag and D(1) = D_anchor / (1 + δ).

Competing laws for the model comparison (each written with its own scale parameter):

    one_over_k    D(k) = D₁ / k                   (anchors only, δ = 0)
    power         D(k) = D₁ · k^(−α)
    log           D(k) = D₁ / (1 + γ ln k)
    free          D(k) = D₁ · exp(ρ_k), ρ_1 = 0   (saturated: one level per k)

Units: D in µm²/s.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def ladder(D_anchor_um2_s: float, n_sites: int, delta: float) -> np.ndarray:
    """D(k) = D_anchor / (k + δ) for k = 1…n_sites (µm²/s), decreasing in k."""
    if n_sites < 1:
        raise ValueError("n_sites must be >= 1")
    k = np.arange(1, n_sites + 1, dtype=float)
    return D_anchor_um2_s / (k + delta)


@dataclass(frozen=True)
class LadderLaw:
    """A family D(k) = D_scale · g(k; shape). ``scale_name`` says what D_scale means."""

    name: str
    scale_name: str
    shape_names: tuple[str, ...]
    shape_init: tuple[float, ...]
    shape_bounds: tuple[tuple[float, float], ...]

    def levels(self, D_scale_um2_s: float, shape: np.ndarray, n_sites: int) -> np.ndarray:
        """D(k) for k = 1…n_sites (µm²/s)."""
        k = np.arange(1, n_sites + 1, dtype=float)
        sh = np.asarray(shape, float)
        if self.name == "k_plus_delta":
            return D_scale_um2_s / (k + sh[0])
        if self.name == "one_over_k":
            return D_scale_um2_s / k
        if self.name == "power":
            return D_scale_um2_s * k ** (-sh[0])
        if self.name == "log":
            return D_scale_um2_s / (1.0 + sh[0] * np.log(k))
        if self.name == "free":
            rho = np.concatenate([[0.0], sh[: n_sites - 1]])
            return D_scale_um2_s * np.exp(rho)
        raise ValueError(self.name)


def free_law(n_sites: int) -> LadderLaw:
    """Saturated law with one free level per k (log ratios to D(1))."""
    init = tuple(float(-np.log(k)) for k in range(2, n_sites + 1))
    return LadderLaw("free", "D1", tuple(f"rho{k}" for k in range(2, n_sites + 1)), init,
                     tuple((-6.0, 3.0) for _ in range(n_sites - 1)))


LAWS: dict[str, LadderLaw] = {
    "k_plus_delta": LadderLaw("k_plus_delta", "D_anchor", ("delta",), (0.25,), ((-0.9, 10.0),)),
    "one_over_k": LadderLaw("one_over_k", "D1", (), (), ()),
    "power": LadderLaw("power", "D1", ("alpha",), (0.9,), ((0.0, 3.0),)),
    "log": LadderLaw("log", "D1", ("gamma",), (1.0,), ((0.0, 50.0),)),
}


def log_midpoints(D_k_um2_s: np.ndarray) -> np.ndarray:
    """Geometric midpoints between neighbouring levels: the boundary between k and k + 1."""
    D = np.asarray(D_k_um2_s, float)
    return np.sqrt(D[:-1] * D[1:])


def snap_to_ladder(D_um2_s: np.ndarray, D_k_um2_s: np.ndarray) -> np.ndarray:
    """Nearest ladder level in log space, as a bond count 1…N.

    Values at or below 0 (possible after a noise correction) and NaN map to N, the slowest level
    (NaN should not occur; callers fill it first).
    """
    D = np.asarray(D_um2_s, float)
    bounds = log_midpoints(D_k_um2_s)          # decreasing
    k = 1 + np.sum(D[:, None] < bounds[None, :], axis=1)
    n = len(D_k_um2_s)
    k = np.where(np.isfinite(D) & (D > 0), k, n)
    return k.astype(np.int64)
