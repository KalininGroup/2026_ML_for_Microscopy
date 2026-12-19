"""Direct (model-light) estimators of the per-movie nuisance quantities.

Model and assumptions (07 § 1, items 7, 8; § 5):

- **Positional noise.** Each observed position is the true position plus white Gaussian noise of
  variance σ² per axis, independent between frames. The true path has independent increments
  (diffusion, whatever the bond count), so two adjacent steps of one track share only the noise of
  their common position: cov(Δx_i, Δx_{i+1}) = −σ². Estimator: σ² = −mean(Δx_i Δx_{i+1}) over
  both axes and all pairs of adjacent steps that each span one frame (as in probe P5). The
  standard error is sd(products)/√n, which ignores the overlap of neighbouring pairs (slightly
  optimistic). The raw value can be negative by sampling error; ``sigma2_um2`` is clipped at 0.
  Motion blur would bias this estimator (not modelled; check listed in 07 § 15).
- **Gaps.** Each frame between the first and the last position of a track is missing
  independently with probability p_gap (missing at random, independent of k: [M] P1). The first
  and last positions are observed by definition, so p_gap = missing interior frames / interior
  frames, pooled over tracks.
- **First-step D.** The first step of a track is mostly at k = 1 (95–99.5 % of tracks start at
  k = 1 in the bond examples). D_first = mean over tracks of (r² − 4σ²)/(4 Δt) for the first step,
  with Δt from the frames (the first step may span a gap). Planning probe P3 found that the raw
  first-step D is 0.76–0.87 (mean 0.81) of the true D_anchor at dt = 1 s; that ratio is a
  provisional constant (config/constants.toml) until WP2/WP3 replace it.

Units: σ² in µm² per axis, D in µm²/s, probabilities dimensionless.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .prep import MovieSteps


@dataclass(frozen=True)
class Nuisance:
    sigma2_um2: float          # positional noise variance per axis, clipped at 0 (µm²)
    sigma2_raw_um2: float      # unclipped lag-1 estimate (µm²)
    sigma2_se_um2: float       # its standard error (µm²)
    n_lag1_pairs: int          # adjacent one-frame step pairs used (per axis)
    p_gap: float               # probability that an interior frame of a track is missing
    n_interior_frames: int
    n_missing_frames: int
    share_gap_steps: float     # share of steps spanning more than one frame
    max_dframe: int            # longest step in frames
    D_first_um2_s: float       # mean first-step D, noise-corrected (µm²/s)
    D_first_raw_um2_s: float   # same without the noise correction (µm²/s)
    D_first_se_um2_s: float    # standard error over tracks (µm²/s)
    n_first_steps: int

    def as_dict(self) -> dict:
        return asdict(self)


def lag1_noise(steps: MovieSteps) -> tuple[float, float, int]:
    """σ² (µm², per axis) from the lag-1 covariance of one-frame steps: (raw value, se, n pairs)."""
    one = steps.dframe == 1
    # pair (i, i + 1): both steps span one frame; i + 1 is not a track start, so same track.
    pair = one[:-1] & one[1:]
    idx = np.flatnonzero(pair)
    if idx.size == 0:
        return float("nan"), float("nan"), 0
    prod = np.concatenate(
        [steps.dx_um[idx] * steps.dx_um[idx + 1], steps.dy_um[idx] * steps.dy_um[idx + 1]]
    )
    raw = -float(prod.mean())
    se = float(prod.std(ddof=1) / np.sqrt(prod.size)) if prod.size > 1 else float("nan")
    return raw, se, int(idx.size)


def lag1_noise_by_level(steps: MovieSteps, k: np.ndarray, n_sites: int) -> pd.DataFrame:
    """σ² per bond level from the lag-1 covariance, using only pairs of one-frame steps whose
    three positions share the same (true) k. Columns: k, sigma2_um2 (raw), se_um2, n_pairs.

    Tests whether the positional noise (or a wobble) depends on the number of bonds.
    """
    k = np.asarray(k, np.int64)
    one = steps.dframe == 1
    idx = np.flatnonzero(one[:-1] & one[1:])
    same = (k[idx - 1] == k[idx]) & (k[idx] == k[idx + 1])
    idx = idx[same]
    rows = []
    for level in range(1, int(n_sites) + 1):
        j = idx[k[idx] == level]
        if j.size < 10:
            rows.append({"k": level, "sigma2_um2": np.nan, "se_um2": np.nan, "n_pairs": int(j.size)})
            continue
        prod = np.concatenate([steps.dx_um[j] * steps.dx_um[j + 1], steps.dy_um[j] * steps.dy_um[j + 1]])
        rows.append({"k": level, "sigma2_um2": -float(prod.mean()),
                     "se_um2": float(prod.std(ddof=1) / np.sqrt(prod.size)), "n_pairs": int(j.size)})
    return pd.DataFrame(rows)


def gap_probability(steps: MovieSteps) -> tuple[float, int, int]:
    """(p_gap, interior frames, missing interior frames), pooled over the tracks of the movie."""
    spanned = steps.last_frame - steps.first_frame + 1
    interior = int(np.sum(spanned - 2))
    missing = int(np.sum(spanned - steps.n_pos))
    p = missing / interior if interior > 0 else float("nan")
    return p, interior, missing


def first_step_d(steps: MovieSteps, sigma2_um2: float = 0.0) -> tuple[float, float, float, int]:
    """Mean first-step D (µm²/s): (noise-corrected, raw, se, n tracks with a step)."""
    has_step = steps.n_pos >= 2
    i = steps.track_start[:-1][has_step] + 1
    dt = steps.dt_step_s[i]
    raw = steps.r2_um2[i] / (4.0 * dt)
    corr = (steps.r2_um2[i] - 4.0 * sigma2_um2) / (4.0 * dt)
    se = float(raw.std(ddof=1) / np.sqrt(raw.size)) if raw.size > 1 else float("nan")
    return float(corr.mean()), float(raw.mean()), se, int(raw.size)


def estimate_nuisance(steps: MovieSteps) -> Nuisance:
    """All nuisance estimates of one movie (see the module docstring for the model)."""
    raw, se, n_pairs = lag1_noise(steps)
    sigma2 = max(raw, 0.0) if np.isfinite(raw) else 0.0
    p_gap, interior, missing = gap_probability(steps)
    d_corr, d_raw, d_se, n_first = first_step_d(steps, sigma2)
    is_step = steps.is_step
    return Nuisance(
        sigma2_um2=sigma2,
        sigma2_raw_um2=raw,
        sigma2_se_um2=se,
        n_lag1_pairs=n_pairs,
        p_gap=p_gap,
        n_interior_frames=interior,
        n_missing_frames=missing,
        share_gap_steps=float(np.mean(steps.dframe[is_step] > 1)) if is_step.any() else 0.0,
        max_dframe=int(steps.dframe.max()),
        D_first_um2_s=d_corr,
        D_first_raw_um2_s=d_raw,
        D_first_se_um2_s=d_se,
        n_first_steps=n_first,
    )
