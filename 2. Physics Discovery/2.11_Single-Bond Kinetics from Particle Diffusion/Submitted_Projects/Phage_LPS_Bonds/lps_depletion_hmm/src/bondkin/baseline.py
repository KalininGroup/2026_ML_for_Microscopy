"""WP1 baseline (v0): bonds from a windowed diffusion coefficient, rates from the resulting path.

This is the floor that every later version must beat, not a model of record.

Bonds. For each position, D̂ = Σ(r² − 4σ²) / (4 ΣΔt) over the steps of its track that lie
entirely within ±H frames of it (time window: steps across gaps keep their true Δt; σ² per axis
from :mod:`bondkin.nuisance`). D̂ is snapped in log space to the ladder D_anchor/(k + δ)
(:mod:`bondkin.ladder`), with D_anchor = (noise-corrected first-step D) / r and r the provisional
first-step ratio (config/constants.toml). Assumptions: one mobility for all particles (no
particle scale), Gaussian steps, no use of the bond dynamics; the window blurs every change of k
over ±H frames.

Rates by **flux balance** on the snapped path (default, :func:`balance_rates`). Counting events
on the snapped path is biased upward by construction: noise makes the path flicker between
neighbouring levels (16–17 % of steps change level in the example movies against 2–9 % with the
true k), and every flicker adds an up and a down event. The balance uses occupancy times only:

- detachment happens only from k = 1, at rate kloss (loss of the last bond), so
  E[n_detach] = kloss · T₁, with n_detach the tracks that end before the last frame of the movie
  (right-censored tracks do not detach) and T_k the time spent at level k;
- across each boundary k | k + 1 (k = 1…N − 1), ups − downs = net_k = (tracks whose final state
  is above k) − (tracks whose first state is above k), detached tracks ending at 0; with
  E[ups] = kon (N − k) T_k and E[downs] = kloss (k + 1) T_{k+1}, summing over k gives
  kon = (kloss Σ_{j≥2} j T_j + Σ_k net_k) / Σ_{k<N} (N − k) T_k.

T_k: half of each step's Δt to the level at each end; half a frame at k_last after the last
position of a detached track. Assumptions: rates homogeneous over particles and time (kon is a
time average of kon·c(t)); errors of the path move time between neighbouring levels. On the
true paths of examples_bonds the balance and direct event counting differ by 7–13 % (cause not
analysed; changes within a frame are one candidate). The choice of the balance over counting was
made after looking at the example movies, so the baseline's rate scores are partly in-sample.

The event-counting estimator is kept as a diagnostic (:func:`count_rates`).

The split of kloss into koff and kdig is a fixed placeholder share (config/constants.toml).

Units: D in µm²/s, rates in 1/s, times in s.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .ladder import ladder, snap_to_ladder
from .prep import MovieSteps

_KEY_STRIDE = 1 << 22  # > n_frames + 2·H for every movie (n_frames ≤ 18,000)


def windowed_d(steps: MovieSteps, sigma2_um2: float, half_window_frames: int) -> np.ndarray:
    """Noise-corrected D̂ (µm²/s) per position from the steps within ±H frames, same track.

    Positions whose window holds no step get the mean D̂ of their track (cannot happen for tracks
    of ≥ 2 positions unless a gap exceeds H frames on both sides).
    """
    H = int(half_window_frames)
    key = steps.track_index.astype(np.int64) * _KEY_STRIDE + steps.frame
    a = np.searchsorted(key, key - H, side="left")           # first position in the window
    b = np.searchsorted(key, key + H, side="right") - 1      # last position in the window
    r2 = np.cumsum(np.where(steps.is_step, steps.r2_um2, 0.0))
    dt = np.cumsum(steps.dt_step_s)
    n = np.cumsum(steps.is_step.astype(np.int64))
    s_r2 = r2[b] - r2[a]
    s_dt = dt[b] - dt[a]
    s_n = n[b] - n[a]
    with np.errstate(invalid="ignore", divide="ignore"):
        D = (s_r2 - 4.0 * sigma2_um2 * s_n) / (4.0 * s_dt)
    empty = s_dt <= 0
    if empty.any():
        tr = steps.track_index
        tot_r2 = np.bincount(tr, weights=np.where(steps.is_step, steps.r2_um2, 0.0))
        tot_dt = np.bincount(tr, weights=steps.dt_step_s)
        with np.errstate(invalid="ignore", divide="ignore"):
            D_track = tot_r2 / (4.0 * tot_dt)
        D[empty] = D_track[tr[empty]]
    return D


@dataclass(frozen=True)
class CountRates:
    kon_per_s: float
    kloss_per_s: float
    n_up: int
    n_down: int
    n_detach_losses: int
    free_site_time_s: float
    bond_time_s: float
    n_changes: int             # steps where the snapped k changes
    share_changing_steps: float

    def as_dict(self) -> dict:
        return asdict(self)


def count_rates(steps: MovieSteps, k: np.ndarray, n_sites: int) -> CountRates:
    """Diagnostic: rates by counting changes of a bond path k (per position, sorted order).

    Up/down events are the positive/negative parts of k(i) − k(i − 1); a detached track adds
    k_last losses and half a frame of exposure. Exact on a true path up to changes within a
    frame; biased upward on a noisy path (module docstring).
    """
    k = np.asarray(k, np.int64)
    st = steps.is_step
    i = np.flatnonzero(st)
    dk = k[i] - k[i - 1]
    kbar = 0.5 * (k[i] + k[i - 1])
    dt = steps.dt_step_s[i]
    n_up = int(dk[dk > 0].sum())
    n_down = int(-dk[dk < 0].sum())
    free_t = float(np.sum((n_sites - kbar) * dt))
    bond_t = float(np.sum(kbar * dt))
    ended = ~steps.censored
    last = steps.track_start[1:] - 1
    k_last = k[last[ended]]
    n_det = int(k_last.sum())
    half = 0.5 * steps.dt_s
    free_t += float(np.sum((n_sites - k_last) * half))
    bond_t += float(np.sum(k_last * half))
    changes = int(np.count_nonzero(dk))
    return CountRates(
        kon_per_s=n_up / free_t if free_t > 0 else float("nan"),
        kloss_per_s=(n_down + n_det) / bond_t if bond_t > 0 else float("nan"),
        n_up=n_up, n_down=n_down, n_detach_losses=n_det,
        free_site_time_s=free_t, bond_time_s=bond_t,
        n_changes=changes, share_changing_steps=changes / max(i.size, 1),
    )


def baseline_bonds(steps: MovieSteps, n_sites: int, sigma2_um2: float, D_anchor_um2_s: float,
                   delta: float, half_window_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """(k per position in sorted order, D̂ per position in µm²/s)."""
    D_hat = windowed_d(steps, sigma2_um2, half_window_frames)
    k = snap_to_ladder(D_hat, ladder(D_anchor_um2_s, n_sites, delta))
    return k, D_hat


@dataclass(frozen=True)
class BalanceRates:
    kon_per_s: float
    kloss_per_s: float
    n_detach: int               # tracks ending before the last frame
    occupancy_time_s: tuple     # T_k for k = 1…N (s)
    net_up_crossings: int       # Σ_k net_k

    def as_dict(self) -> dict:
        d = asdict(self)
        d["occupancy_time_s"] = list(self.occupancy_time_s)
        return d


def occupancy_times(steps: MovieSteps, k: np.ndarray, n_sites: int) -> np.ndarray:
    """T_k (s) for k = 0…N: half of each step's Δt to each end level, plus half a frame at k_last
    after the last position of each detached track. Index 0 is always 0."""
    k = np.asarray(k, np.int64)
    i = np.flatnonzero(steps.is_step)
    half = 0.5 * steps.dt_step_s[i]
    T = (np.bincount(k[i - 1], weights=half, minlength=n_sites + 1)
         + np.bincount(k[i], weights=half, minlength=n_sites + 1))
    last = steps.track_start[1:] - 1
    det = ~steps.censored
    T += np.bincount(k[last[det]], weights=np.full(int(det.sum()), 0.5 * steps.dt_s),
                     minlength=n_sites + 1)
    return T[: n_sites + 1]


def balance_rates(steps: MovieSteps, k: np.ndarray, n_sites: int) -> BalanceRates:
    """kon, kloss (1/s) from occupancy times and track ends by flux balance (module docstring)."""
    k = np.asarray(k, np.int64)
    N = int(n_sites)
    T = occupancy_times(steps, k, N)
    det = ~steps.censored
    n_det = int(det.sum())
    last = steps.track_start[1:] - 1
    first = steps.track_start[:-1]
    k_end = np.where(det, 0, k[last])
    net = int(np.sum(np.maximum(k_end - 1, 0) - np.maximum(k[first] - 1, 0)))
    levels = np.arange(N + 1)
    kloss = n_det / T[1] if T[1] > 0 else float("nan")
    free = float(np.sum((N - levels[1:N]) * T[1:N]))
    kon = (kloss * float(np.sum(levels[2:] * T[2:])) + net) / free if free > 0 else float("nan")
    return BalanceRates(kon_per_s=float(kon), kloss_per_s=float(kloss), n_detach=n_det,
                        occupancy_time_s=tuple(float(t) for t in T[1:]), net_up_crossings=net)
