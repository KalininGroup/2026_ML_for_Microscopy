"""Continuous-time bond chain: generator with killing and bridge integrals (07 § 3.1, § 3.2).

States k = 1…N (index a = k − 1). Up-rate per free site α (= kon·c), loss rate per bond b:

    Q[k, k+1] = α (N − k),   Q[k, k−1] = b k (k ≥ 2),   Q[k, k] = −(α (N − k) + b k)

The 1 → 0 transition (detachment) is killing: its rate stays on the diagonal without a target, so
rows of P(Δt) = exp(Q Δt) sum to the probability of not having detached.

Van Loan: exp([[Q, R], [0, Q]] Δt) = [[P, G], [0, P]] with G = ∫₀^Δt e^{Qs} R e^{Q(Δt−s)} ds;
with R = diag(D(1…N)), G[a, b] / P[a, b] is the expected ∫D dt over a step from a to b.

This module starts WP3's ``generator.py``; WP2 uses it to predict the first-step diffusion
coefficient of a movie from its rates and ladder. Units: rates 1/s, times s, D µm²/s.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm


def generator_matrix(n_sites: int, up_per_free_site: float, loss_per_bond: float) -> np.ndarray:
    """Q (N × N, 1/s) with killing at the loss of the last bond."""
    N = int(n_sites)
    k = np.arange(1, N + 1, dtype=float)
    up = up_per_free_site * (N - k)
    down = loss_per_bond * k
    Q = np.diag(-(up + down))
    Q[np.arange(N - 1), np.arange(1, N)] = up[:-1]
    Q[np.arange(1, N), np.arange(N - 1)] = down[1:]
    return Q


def van_loan(Q: np.ndarray, R: np.ndarray, dt_s: float) -> tuple[np.ndarray, np.ndarray]:
    """(P, G) for a step of duration dt_s: P = e^{QΔt}, G = ∫₀^Δt e^{Qs} R e^{Q(Δt−s)} ds."""
    N = Q.shape[0]
    M = np.zeros((2 * N, 2 * N))
    M[:N, :N] = Q
    M[N:, N:] = Q
    M[:N, N:] = R
    E = expm(M * dt_s)
    return E[:N, :N], E[:N, N:]


def landing_start_vector(Q: np.ndarray, dt_s: float, p_gap: float = 0.0, g_max: int = 3,
                         n_nodes: int = 8) -> np.ndarray:
    """Distribution of k at the first observed position of a track (07 § 3.4).

    The particle lands with k = 1 at a time uniform in the frame interval before its first
    observation, or g frames earlier if the first g frames were missed (weight p_gap^g (1 − p_gap)).
    Normalised over survivors (a particle that detaches before its first frame leaves no track).
    """
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    u = 0.5 * (x + 1.0)
    w = 0.5 * w
    N = Q.shape[0]
    acc = np.zeros(N)
    for g in range(g_max + 1):
        wg = p_gap**g * (1.0 - p_gap)
        for ui, wi in zip(u, w):
            acc += wg * wi * expm(Q * (ui + g) * dt_s)[0]
    return acc / acc.sum()


def expected_first_step_d(n_sites: int, kon_per_s: float, kloss_per_s: float,
                          levels_um2_s: np.ndarray, dt_s: float, p_gap: float = 0.0,
                          max_dframe: int = 3) -> float:
    """Expected first-step diffusion coefficient of a track, E[∫D dt] / Δt (µm²/s).

    Start from :func:`landing_start_vector`; the first step spans m frames with probability
    ∝ p_gap^(m−1) (1 − p_gap); conditioned on the particle not detaching during the step; mean
    particle mobility scale 1; noise excluded (compare with a noise-corrected estimator).
    """
    Q = generator_matrix(n_sites, kon_per_s, kloss_per_s)
    pi0 = landing_start_vector(Q, dt_s, p_gap)
    R = np.diag(np.asarray(levels_um2_s, float))
    num = den = 0.0
    for m in range(1, max_dframe + 1):
        wm = p_gap ** (m - 1) * (1.0 - p_gap)
        P, G = van_loan(Q, R, m * dt_s)
        num += wm * float(pi0 @ G.sum(1)) / float(pi0 @ P.sum(1)) / (m * dt_s)
        den += wm
    return num / den


# ---------------------------------------------------------------------------------------------
# Per-movie tables for the HMM (WP3)
# ---------------------------------------------------------------------------------------------

R_MAX = 7  # end vectors are tabulated for 1…R_MAX frames after the last position; R ≥ R_MAX → R_MAX


@dataclass
class MovieTables:
    """Everything the forward pass needs that depends on the movie parameters (07 § 3).

    ``P[d]``: P(d·dt) without detaching, d = 0…d_max (``P[0]`` = I). ``Dbar[d][a, b]``: bridge
    mean of D over a step of d frames from k = a+1 to k = b+1 (µm²/s), clipped to the ladder's
    range. ``pi0``: k at the first position (§ 3.4). ``beta_end[R]``: end vector for a track
    whose last position is followed by R frames of the movie (R = 0: censored, ones; § 3.5).
    """

    n_sites: int
    dt_s: float
    kon_per_s: float
    kloss_per_s: float
    levels_um2_s: np.ndarray
    p_gap: float
    P: np.ndarray
    Dbar: np.ndarray
    pi0: np.ndarray
    beta_end: np.ndarray


def build_tables(n_sites: int, kon_per_s: float, kloss_per_s: float, levels_um2_s: np.ndarray,
                 dt_s: float, max_dframe: int, p_gap: float, n_nodes: int = 8) -> MovieTables:
    """Transition, bridge, start and end tables for one parameter set (constant c = 1).

    One 2N × 2N block exponential per Δframe (Van Loan) gives P and the bridge means; the start
    vector uses the landing model of § 3.4 (uniform landing time in the frame interval before
    the first observation, up to 3 missed frames); the end vector the detachment / missed-frame
    sum of § 3.5, truncated at R_MAX frames (the neglected terms are ≤ p_gap^R_MAX).
    """
    N = int(n_sites)
    lev = np.asarray(levels_um2_s, float)
    Q = generator_matrix(N, kon_per_s, kloss_per_s)
    R = np.diag(lev)
    d_max = max(int(max_dframe), R_MAX)
    P = np.empty((d_max + 1, N, N))
    Dbar = np.empty((d_max + 1, N, N))
    P[0] = np.eye(N)
    Dbar[0] = np.diag(lev)
    mid = 0.5 * (lev[:, None] + lev[None, :])
    for d in range(1, d_max + 1):
        Pd, Gd = van_loan(Q, R, d * dt_s)
        Pd = np.clip(Pd, 0.0, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            Db = np.where(Pd > 1e-250, Gd / (Pd * d * dt_s), mid)
        P[d] = Pd
        Dbar[d] = np.clip(Db, lev.min(), lev.max())

    # start vector: e1ᵀ exp(Q u dt) P(g dt), u uniform in (0, 1), g = 0…3 missed frames
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    u, w = 0.5 * (x + 1.0), 0.5 * w
    row = np.zeros(N)
    for ui, wi in zip(u, w):
        row += wi * expm(Q * ui * dt_s)[0]
    pi0 = np.zeros(N)
    for g in range(4):
        pi0 += p_gap**g * (1.0 - p_gap) * (row @ P[g])
    pi0 = np.clip(pi0, 0.0, None)
    pi0 /= pi0.sum()

    # end vectors
    detach1 = np.clip(1.0 - P[1].sum(1), 0.0, None)   # detachment within one frame interval
    beta_end = np.ones((R_MAX + 1, N))
    for r in range(1, R_MAX + 1):
        b = np.zeros(N)
        for g in range(r):
            b += p_gap**g * (P[g] @ detach1)
        b += p_gap**r * P[r].sum(1)
        beta_end[r] = b
    return MovieTables(n_sites=N, dt_s=float(dt_s), kon_per_s=float(kon_per_s),
                       kloss_per_s=float(kloss_per_s), levels_um2_s=lev, p_gap=float(p_gap),
                       P=P, Dbar=Dbar, pi0=pi0, beta_end=beta_end)


@dataclass
class LeveledTables:
    """Tables for several LPS levels c (WP5, 07 § 6): the up-rate per free site is kon·c.

    Arrays carry a leading level axis: ``P[l, d]``, ``Dbar[l, d]``, ``pi0[l]``,
    ``beta_end[l, R]``; ``c_levels[l]`` is the factor of kon at level l (the relative LPS
    concentration, possibly times a binding multiplier).
    ``kon_per_s`` is the c = 1 value (the parameter the challenge asks for).
    """

    n_sites: int
    dt_s: float
    kon_per_s: float
    kloss_per_s: float
    levels_um2_s: np.ndarray
    p_gap: float
    c_levels: np.ndarray
    P: np.ndarray
    Dbar: np.ndarray
    pi0: np.ndarray
    beta_end: np.ndarray


def build_leveled_tables(n_sites: int, kon_per_s: float, kloss_per_s: float,
                         levels_um2_s: np.ndarray, dt_s: float, max_dframe: int, p_gap: float,
                         c_levels: np.ndarray, loss_factors: np.ndarray | None = None
                         ) -> LeveledTables:
    """One :func:`build_tables` per level, with up-rate kon·c (and loss rate kloss·f). A level
    is any positive factor of kon: the LPS level c ∈ (0, 1], or c times a particle's binding
    multiplier u; ``loss_factors`` (same length, default 1) multiply kloss (a particle's loss
    multiplier; WP5)."""
    c_levels = np.asarray(c_levels, float)
    f_loss = np.ones_like(c_levels) if loss_factors is None else np.asarray(loss_factors, float)
    if np.any(c_levels <= 0) or np.any(f_loss <= 0) or f_loss.shape != c_levels.shape:
        raise ValueError("levels must be positive (and loss factors one per level)")
    tabs = [build_tables(n_sites, kon_per_s * c, kloss_per_s * fl, levels_um2_s, dt_s,
                         max_dframe, p_gap) for c, fl in zip(c_levels, f_loss)]
    return LeveledTables(
        n_sites=int(n_sites), dt_s=float(dt_s), kon_per_s=float(kon_per_s),
        kloss_per_s=float(kloss_per_s), levels_um2_s=np.asarray(levels_um2_s, float),
        p_gap=float(p_gap), c_levels=c_levels, P=np.stack([t.P for t in tabs]),
        Dbar=np.stack([t.Dbar for t in tabs]), pi0=np.stack([t.pi0 for t in tabs]),
        beta_end=np.stack([t.beta_end for t in tabs]))
