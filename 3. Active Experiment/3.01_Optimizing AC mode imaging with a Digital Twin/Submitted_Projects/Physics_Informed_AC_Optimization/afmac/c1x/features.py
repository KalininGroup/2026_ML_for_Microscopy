"""Physics features of an AM-AFM operating point, from the instrument calibration only.

Symbols: A0 free amplitude, r = A_sp / A0 setpoint ratio, k spring constant, Q quality
factor, f0 resonance, F_cap the force limit.
"""
from __future__ import annotations

import math

NM, NN = 1e-9, 1e-9


def amplitude_response_time(q: float, f0: float) -> float:
    """Time constant of the oscillation amplitude, tau = Q / (pi f0). The amplitude cannot
    report a change of the tip-surface gap faster than this."""
    return q / (math.pi * f0)


def pixel_dwell(rate: float, points: int) -> float:
    """Time per pixel in one direction: a line period covers trace and retrace."""
    return 1.0 / (2.0 * rate * points)


def force_scale(k: float, q: float, A0: float, r: float) -> float:
    """Energy-balance estimate of the mean repulsive force for a lever driven at resonance:
    the power the tip dissipates equals the drive power lost by lowering the amplitude, which
    gives <F> ~ (k A0 / Q) sqrt(1 - r^2). A scale for the force, not a prediction of the peak."""
    return k * A0 / q * math.sqrt(max(0.0, 1.0 - r * r))


def features(inst, A0: float, r: float, gain: float, rate: float, points: int,
             relief: float | None = None, f_cap: float | None = None) -> dict:
    """All derived quantities for one setting. ``inst`` is a ``core.Instrument``."""
    A_sp = r * A0
    reserve = A0 * (1.0 - r)
    tau = amplitude_response_time(inst.q, inst.f0)
    dwell = pixel_dwell(rate, points)
    out = dict(
        A0_nm=A0 / NM, r=r, gain=gain, rate=rate,
        A_setpoint_nm=A_sp / NM,
        tracking_reserve_nm=reserve / NM,
        oscillation_energy_aJ=0.5 * inst.k * A0 ** 2 * 1e18,
        response_time_ms=tau * 1e3,
        # how many pixels the amplitude needs to settle: > 1 means the amplitude lags the
        # surface by more than a pixel whatever the gain
        lag_pixels=tau / dwell,
        force_scale_nN=force_scale(inst.k, inst.q, A0, r) / NN,
    )
    if relief:
        # can the oscillation follow the deepest drop without saturating at A0?
        out["reserve_over_relief"] = reserve / relief
    if f_cap:
        out["force_scale_over_cap"] = force_scale(inst.k, inst.q, A0, r) / f_cap
    return out
