"""Controlled corruptions of real trace/retrace topography pairs.

Design
------
Every corruption is applied to the **plane-detrended** forward/backward pair
``(F_d, B_d)`` in nanometres, i.e. to the same normalised signals the engine
scores.  The engine then runs its usual plane detrending (a no-op for these
arrays apart from round-off).  Severity levels are expressed relative to the
clean image roughness ``Rq`` (RMS of the plane-detrended trace-retrace average
inside the trimmed region), so a given level is equally severe in relative
terms for smooth and rough scans.

Corruption families
-------------------
``noise``
    Independent Gaussian white noise added to F and B, standard deviation
    ``alpha * Rq`` per direction.
``row_offsets``
    Direction-specific scan-line offsets: one constant ``N(0, (beta*Rq)^2)``
    drawn independently for every row, added to F and to B separately
    (models line-to-line z-jitter of the feedback loop).
``row_gain``
    Direction-specific scan-line gain modulation: every row is multiplied by
    a log-normal gain ``exp(gamma * eps)``, ``eps ~ N(0,1)`` drawn
    independently for F and B (models line-to-line feedback/amplitude stripes).
``spikes_density`` / ``spikes_amplitude``
    Single-pixel spikes placed at uniformly random pixel/direction cells
    without replacement; each spike has a random sign and amplitude
    ``amplitude_Rq * Rq`` and is added to one direction only (so it is a
    direction-specific outlier).
``blur``
    Isotropic Gaussian low-pass applied identically to F and B, sigma in
    pixels (1 px = 2 nm nominal lateral sampling for these 1 um / 500 px scans).
    Used for the over-smoothing / detail-preservation experiment.
``shared_stripe`` (diagnostic / adversarial)
    Per-row log-normal gain applied *identically* to F and B.  A stripe shared
    by both scan directions is indistinguishable from reproducible surface
    corrugation for any trace-retrace metric; this family documents that
    limitation and is not used as a success case.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

CORRUPTION_KINDS = ("noise", "row_offsets", "row_gain", "spikes_density",
                    "spikes_amplitude", "blur", "shared_stripe")


def corruption_seed(base_seed: int, file_index: int, kind_code: int, level_index: int) -> int:
    """Deterministic seed for one (file, corruption family, level) experiment."""
    return int(base_seed + 100003 * int(file_index) + 1009 * int(kind_code) + 7 * int(level_index))


def _row_gain(n_rows: int, gamma: float, rng: np.random.Generator) -> np.ndarray:
    return np.exp(gamma * rng.standard_normal(n_rows))


def corrupt_pair(
    forward_detrended: np.ndarray,
    backward_detrended: np.ndarray,
    kind: str,
    level: float,
    rq_ref: float,
    seed: int | None = None,
    **fixed: Any,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return corrupted ``(F, B)`` copies and a description dict.

    Parameters
    ----------
    forward_detrended, backward_detrended : 2-D float arrays in nm.
    kind : one of :data:`CORRUPTION_KINDS`.
    level : severity level (meaning depends on ``kind``; ignored for blur? no,
        for blur ``level`` is sigma in pixels).
    rq_ref : clean roughness Rq in nm used to scale relative levels.
    seed : RNG seed (ignored/None for deterministic blur).
    fixed : extra parameters, e.g. ``amplitude_rq`` for ``spikes_density`` or
        ``density`` for ``spikes_amplitude``.
    """
    if kind not in CORRUPTION_KINDS:
        raise ValueError(f"unknown corruption kind {kind!r}; choose from {CORRUPTION_KINDS}")
    F = np.array(forward_detrended, dtype=np.float64, copy=True)
    B = np.array(backward_detrended, dtype=np.float64, copy=True)
    if F.shape != B.shape or F.ndim != 2:
        raise ValueError("forward/backward must be 2-D arrays of equal shape")
    if kind != "blur" and not (rq_ref > 0):
        raise ValueError("rq_ref must be positive")
    rows, cols = F.shape
    rng = np.random.default_rng(seed) if seed is not None else None
    info: dict[str, Any] = {
        "kind": kind, "level": float(level), "seed": None if seed is None else int(seed),
        "rq_ref_nm": float(rq_ref),
    }
    rq = float(rq_ref)

    if kind == "noise":
        sigma = float(level) * rq
        if rng is None:
            raise ValueError("noise corruption requires a seed")
        F = F + sigma * rng.standard_normal(F.shape)
        B = B + sigma * rng.standard_normal(B.shape)
        info.update({"alpha": float(level), "added_sigma_per_direction_nm": sigma})

    elif kind == "row_offsets":
        sigma = float(level) * rq
        if rng is None:
            raise ValueError("row_offsets corruption requires a seed")
        dF = sigma * rng.standard_normal(rows)
        dB = sigma * rng.standard_normal(rows)
        F = F + dF[:, None]
        B = B + dB[:, None]
        info.update({"beta": float(level), "row_offset_sigma_per_direction_nm": sigma})

    elif kind == "row_gain":
        gamma = float(level)
        if rng is None:
            raise ValueError("row_gain corruption requires a seed")
        gF = _row_gain(rows, gamma, rng)
        gB = _row_gain(rows, gamma, rng)
        F = F * gF[:, None]
        B = B * gB[:, None]
        info.update({"gamma": gamma, "gain_log_sd": gamma,
                     "gain_F_min": float(gF.min()), "gain_F_max": float(gF.max()),
                     "gain_B_min": float(gB.min()), "gain_B_max": float(gB.max())})

    elif kind in ("spikes_density", "spikes_amplitude"):
        if rng is None:
            raise ValueError("spike corruption requires a seed")
        if kind == "spikes_density":
            density = float(level)
            amp_rq = float(fixed.get("amplitude_rq", 8.0))
        else:
            density = float(fixed.get("density", 1e-3))
            amp_rq = float(level)
        amp = amp_rq * rq
        n_cells = int(round(density * rows * cols))
        n_cells = max(1, min(n_cells, 2 * rows * cols))
        # Choose distinct pixels (without replacement); each spike is written to
        # exactly one direction (Forward or Backward, probability 1/2 each).
        pix = rng.choice(rows * cols, size=min(n_cells, rows * cols), replace=False)
        in_f = rng.integers(0, 2, size=pix.size).astype(bool)
        signs = rng.integers(0, 2, size=pix.size) * 2 - 1
        rr, cc = np.divmod(pix, cols)
        vals = signs.astype(np.float64) * amp
        F[rr[in_f], cc[in_f]] += vals[in_f]
        B[rr[~in_f], cc[~in_f]] += vals[~in_f]
        n_cells = int(pix.size)
        info.update({"density": density, "amplitude_rq": amp_rq,
                     "spike_amplitude_nm": amp, "n_spikes": n_cells,
                     "n_spikes_F": int(in_f.sum()), "n_spikes_B": int((~in_f).sum())})

    elif kind == "blur":
        sigma = float(level)
        if sigma < 0:
            raise ValueError("blur sigma must be >= 0")
        if sigma > 0:
            F = gaussian_filter(F, sigma=sigma, mode="reflect", truncate=4.0)
            B = gaussian_filter(B, sigma=sigma, mode="reflect", truncate=4.0)
        info.update({"sigma_px": sigma})

    elif kind == "shared_stripe":
        gamma = float(level)
        if rng is None:
            raise ValueError("shared_stripe corruption requires a seed")
        g = _row_gain(rows, gamma, rng)
        F = F * g[:, None]
        B = B * g[:, None]
        info.update({"gamma": gamma, "gain_log_sd": gamma,
                     "gain_min": float(g.min()), "gain_max": float(g.max())})

    return F, B, info
