"""TEM task: Scherzer focus without astigmatism, from the microscope's CTF fit.

Same measurement as the kit's baseline (``analyze("fit_ctf")`` on Thon rings; the baseline is
TEM-view's example ``auto_focus_stig.py`` by Roberto dos Reis), with two changes that follow
from scans of the fit against the true defocus (``scripts/ctf_bias_scan.py``): the hidden
defocus offset is estimated from several fits at known knob steps instead of one, and the
fit's own errors (a defocus bias and an astigmatism it reports when there is none, both fixed
functions of the true defocus) are removed with a table.

Works on the restricted microscope only. numpy only, so a submission can carry a copy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# The CTF fit's errors on this simulator, by true defocus: -95 to -35 nm in 0.5 nm steps.
# Measured with the answer key on training seed 300001 with the astigmatism cancelled; identical
# on seed 300002 (scripts/ctf_bias_scan.py --start -130 --stop -35 --step 0.5).
TABLE_START_NM, TABLE_STEP_NM = -95, 0.5
TABLE_BIAS_NM = (  # fitted minus true defocus
    -1.6, -1.4, -1.2, -1, -0.9, -0.8, -0.7, -0.7, -0.7, -0.7, -0.7, -0.7, -0.7, -0.8, -0.8,
    -0.9, -0.9, -0.9, -1, -0.9, -0.9, -0.8, -0.8, -0.8, -0.7, -0.7, -0.7, -0.7, -0.7, -0.7,
    -0.7, -0.6, -0.5, -0.4, -0.4, -0.3, -0.3, -0.2, -0.3, -0.2, -0.2, -0.3, -0.4, -0.4, -0.5,
    -0.6, -0.6, -0.7, -0.8, -0.9, -0.9, -0.9, -1, -1, -1.1, -1.1, -1.2, -1.2, -1.2, -1.3, -1.3,
    -1.3, -1.3, -1.3, -1.3, -1.3, -1.3, -1.3, -1.4, -1.4, -1.4, -1.4, -1.4, -1.4, -1.4, -1.4,
    -1.4, -1.4, -1.4, -1.4, -1.3, -1.3, -1.2, -1.1, -1.1, -1, -1, -1, -1, -0.9, -0.9, -0.8,
    -0.8, -0.8, -0.7, -0.7, -0.7, -0.6, -0.6, -0.6, -0.6, -0.6, -0.6, -0.7, -0.7, -0.8, -0.8,
    -0.8, -0.9, -1, -1, -1.1, -1.1, -1.1, -1.2, -1.2, -1.2, -1.1, -1.1, -1.1, -1.1,
)
TABLE_ASTIG_X_NM = (  # astigmatism reported when there is none, as a vector at twice the angle
    0.464, 0.569, 0.562, 0.475, 0.484, 0.484, 0.388, 0.285, 0.2, 0.082, 0, -0.033, -0.1, -0.1,
    -0.091, -0.069, -0.071, -0.055, -0.053, -0, -0, 0.024, 0.095, 0.166, 0.283, 0.283, 0.283,
    0.283, 0.283, 0.212, 0.212, 0.166, 0.141, 0.09, 0.091, 0, 0.071, 0.071, 0.086, 0.09, 0.026,
    0, -0, -0.1, -0.1, -0.084, -0.179, -0.192, -0.176, -0.264, -0.268, -0.276, -0.383, -0.291,
    -0.291, -0.294, -0.296, -0.2, -0.2, -0.1, -0.09, 0, 0.1, 0.071, 0.179, 0.179, 0.141, 0.141,
    0.118, 0.202, 0.212, 0.212, 0.13, 0.167, 0.259, 0.291, 0.291, 0.3, 0.3, 0.294, 0.294, 0.274,
    0.268, 0.252, 0.167, 0.183, 0.089, 0.093, 0.1, 0.068, -0.001, -0, -0, -0.063, -0.061,
    -0.015, -0, -0.042, 0, 0, 0.071, 0.071, 0.089, 0.18, 0.19, 0.196, 0.294, 0.3, 0.3, 0.296,
    0.389, 0.389, 0.38, 0.283, 0.361, 0.278, 0.179, 0.183, 0.071, 0, -0.058,
)
TABLE_ASTIG_Y_NM = (
    0.186, 0.189, 0.211, 0.156, 0.126, 0.124, 0.097, 0.095, 0, 0.057, 0, 0.094, 0, 0, -0.042,
    -0.073, -0.071, -0.083, -0.085, -0.2, -0.2, -0.199, -0.285, -0.25, -0.283, -0.283, -0.283,
    -0.283, -0.283, -0.212, -0.212, -0.25, -0.141, -0.179, -0.041, 0, 0.071, 0.071, 0.18, 0.179,
    0.097, 0.1, 0, 0, 0.001, -0.054, -0.09, -0.056, -0.096, -0.143, -0.134, -0.117, -0.116,
    -0.073, -0.073, -0.059, -0.051, 0, 0, 0, 0.043, 0, 0, -0.071, -0.09, -0.09, -0.141, -0.141,
    -0.161, -0.222, -0.212, -0.212, -0.152, -0.111, -0.151, -0.073, -0.073, 0, 0, 0.059, 0.059,
    0.121, 0.134, 0.163, 0.111, 0.081, 0.045, 0.038, 0, -0.074, -0.1, -0.1, -0.2, -0.19, -0.19,
    -0.199, -0.1, -0.091, 0, 0, 0.071, 0.071, 0.045, 0.088, 0.063, 0.04, 0.059, 0.017, 0,
    -0.049, -0.094, -0.093, -0.126, -0.101, -0.173, -0.112, -0.09, -0.08, -0.071, 0, 0.082,
)


@dataclass(frozen=True)
class FocusConfig:
    good_fit: float = 0.4  # minimum fit score to trust a measurement (the baseline's value)
    work_defocus_nm: float = -65.0  # middle of the range the table covers
    steps_nm: tuple[float, ...] = (-20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0)  # knob steps around it
    stig_rounds: int = 3
    stig_done_nm: float = 0.15
    fit_bias_nm: float = -1.3  # fitted minus true defocus outside the table


def fit_errors(true_nm: float) -> tuple[float, complex]:
    """Defocus bias and spurious astigmatism vector of the fit at a true defocus (table, clamped)."""
    grid = TABLE_START_NM + TABLE_STEP_NM * np.arange(len(TABLE_BIAS_NM))
    return (float(np.interp(true_nm, grid, TABLE_BIAS_NM)),
            complex(np.interp(true_nm, grid, TABLE_ASTIG_X_NM), np.interp(true_nm, grid, TABLE_ASTIG_Y_NM)))


def true_defocus(fit_nm: float) -> float:
    """Invert ``fit = true + bias(true)`` by fixed-point iteration (the bias changes slowly)."""
    true = fit_nm + 1.0
    for _ in range(4):
        true = fit_nm - fit_errors(true)[0]
    return true


def measure(tem: Any) -> tuple[float, float, float, float]:
    """One CTF fit: signed defocus (nm), astigmatism (nm), its angle (deg), fit score."""
    r = tem.analyze("fit_ctf")["result"]
    return float(r["defocus_nm"]), float(r["astigmatism_nm"]), float(r["astigmatism_deg"]), float(r["score"])


def correct_astigmatism(tem: Any, a_nm: float, a_deg: float) -> None:
    """Subtract a measured two-fold astigmatism from the stigmator knob (vectors at 2 x angle)."""
    ab = tem.state()["aberrations"]
    knob = ab["A1"] * np.exp(2j * np.deg2rad(ab["A1a"]))
    new = knob - a_nm * np.exp(2j * np.deg2rad(a_deg))
    tem.aberrations(A1=(float(abs(new)), float(np.degrees(np.angle(new)) / 2 % 180)))


def estimate_offset(knobs: np.ndarray, fits: np.ndarray) -> tuple[float, float]:
    """Hidden defocus offset from fits at known knob settings: ``true = knob + offset``.

    The fit can return the wrong sign of the defocus. Both branches are tried (``fit`` and
    ``-fit``), and the one in which the fits move with the knob wins. Returns the offset and
    the spread of the single-fit estimates in the winning branch.
    """
    knobs, fits = np.asarray(knobs, float), np.asarray(fits, float)
    best = None
    for sign in (1.0, -1.0):
        estimates = sign * np.abs(fits) - knobs
        spread = float(np.std(estimates))
        if best is None or spread < best[1]:
            best = (float(np.median(estimates)), spread)
    return best


def focus_and_stigmate(tem: Any, target_df_nm: float, cfg: FocusConfig | None = None) -> dict:
    """Bring the objective to ``target_df_nm`` (true defocus) with no astigmatism."""
    cfg = cfg or FocusConfig()
    start = float(tem.state()["defocus_nm"])
    log: dict = {"analyses": 0}

    # 1. find a knob setting with a trustworthy fit, then a first estimate of the offset
    offset = None
    for trial in (0.0, -60.0, 60.0, -120.0, 120.0):
        tem.set(defocus_nm=start + trial)
        df0, _, _, score0 = measure(tem)
        tem.set(defocus_nm=start + trial + 20.0)
        df1, _, _, score1 = measure(tem)
        log["analyses"] += 2
        if min(score0, score1) >= cfg.good_fit and abs(df0) > 25 and abs(df1) > 25:
            offset, _ = estimate_offset(np.array([start + trial, start + trial + 20.0]), np.array([df0, df1]))
            break
    if offset is None:
        tem.set(defocus_nm=start)
        log["failed"] = "no trustworthy CTF fit"
        return log

    # 2. stigmate at the working defocus, where the table describes the fit
    offset -= cfg.fit_bias_nm
    tem.set(defocus_nm=cfg.work_defocus_nm - offset)
    for _ in range(cfg.stig_rounds):
        df, a_nm, a_deg, score = measure(tem)
        log["analyses"] += 1
        if score < cfg.good_fit:
            break
        residual = a_nm * np.exp(2j * np.deg2rad(a_deg)) - fit_errors(true_defocus(-abs(df)))[1]
        if abs(residual) <= cfg.stig_done_nm:
            break
        correct_astigmatism(tem, abs(residual), float(np.degrees(np.angle(residual)) / 2))

    # 3. refine the offset, and the astigmatism, from several fits around the working defocus
    centre = cfg.work_defocus_nm - offset
    knobs, fits, astig = [], [], []
    for step in cfg.steps_nm:
        tem.set(defocus_nm=centre + step)
        df, a_nm, a_deg, score = measure(tem)
        log["analyses"] += 1
        if score >= cfg.good_fit:
            knobs.append(float(tem.state()["defocus_nm"]))
            fits.append(df)
            astig.append(a_nm * np.exp(2j * np.deg2rad(a_deg)))
    if len(fits) >= 2:
        knobs_a, fits_a = np.array(knobs), np.array(fits)
        under = np.array([true_defocus(-abs(f)) for f in fits_a]) - knobs_a  # table branch: underfocus
        over = np.abs(fits_a) - cfg.fit_bias_nm - knobs_a
        if np.std(under) <= np.std(over):
            offset, log["offset_spread_nm"] = float(np.mean(under)), float(np.std(under))
            residual = np.mean([a - fit_errors(k + offset)[1] for a, k in zip(astig, knobs_a, strict=True)])
            correct_astigmatism(tem, abs(residual), float(np.degrees(np.angle(residual)) / 2))
            log["astig_residual_nm"] = float(abs(residual))
        else:
            offset, log["offset_spread_nm"] = float(np.median(over)), float(np.std(over))
    log["offset_nm"] = offset
    tem.set(defocus_nm=target_df_nm - log["offset_nm"])
    return log
