"""Conditional fine focus + stigmator (strategy L2 + stig), shared by every edge-fit solver.

A Gaussian blur's sigma grows linearly with focus error and with stigY error (the fake and the playbook's blur
model), so sigma^2 is a parabola in each control: three frames at x0 and x0 +- step find its vertex. The caller
passes a frame function that returns the fitted blur, so the score is the measurement's own edge fit.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from microscopy.instrument import Instrument

FrameFn = Callable[[np.ndarray, float], dict]  # (image, pixel) -> {"ok", "sigma_px", "W_px", optional "cost"}


def _cost(fr: dict) -> float:
    """Quantity that is a parabola in each control, lower = sharper: the frame's own "cost" if it gives one (e.g.
    -ln of a grating harmonic's amplitude, which is affine in sigma^2), else the fitted sigma^2."""
    return float(fr["cost"]) if "cost" in fr else float(fr["sigma_px"]) ** 2


def _api():
    from microscopy import measure as m

    return m


BUDGET = "run budget spent"  # log entry: the instrument refused a write (RunBudgetSpent); fa is the last good reading


def budget_spent(e: BaseException) -> bool:
    """The instrument's RunBudgetSpent (a RuntimeError, on the instrument branch), matched by name so this module does
    not depend on that class existing; any other error is not a budget stop."""
    return any(c.__name__ == "RunBudgetSpent" for c in type(e).__mro__)


def spent(log: list[dict]) -> bool:
    """True if tuning stopped because the run budget is spent: the controls may sit at a probe value, so the caller
    should answer from the reading it has (no frame B at these settings)."""
    return any(t.get("control") == BUDGET for t in log)


def tune(inst: Instrument, control: str, step: float, cost0: float, frame_fn: FrameFn) -> dict:
    """Probe one control at +-step; fit a parabola to the cost and set its vertex (within +-2 steps)."""
    m = _api()
    x0 = float(m._control(inst, control))
    pts = {x0: cost0}
    for x in (x0 - step, x0 + step):
        m._set(inst, f"{control} step", **{control: x})
        im, r = m._frame(inst, f"{control} frame")
        fr = frame_fn(im, m._pixel(r))
        if fr.get("ok"):
            pts[x] = _cost(fr)
    best = min(pts, key=pts.get)
    if len(pts) == 3:
        z = np.array(sorted(pts))
        c = np.polyfit(z - x0, np.array([pts[q] for q in z]), 2)
        if c[0] > 0:
            best = float(np.clip(x0 - c[1] / (2 * c[0]), z[0] - step, z[-1] + step))
    m._set(inst, control, **{control: best})
    return {"control": control, "start": x0, "set": best, "cost": [round(pts[q], 3) for q in sorted(pts)]}


def sharpen(inst: Instrument, fa: dict, frame_fn: FrameFn, tol: float) -> tuple[list[dict], dict]:
    """Focus (+-40 um), stigY then stigX (+-0.2), each only while the fitted blur exceeds max(3 px, 2 x tol x W).

    The bar ties blur to the error budget: a box fit with edge rims stays within ~0.5 px while blur is at most the
    rim width and drifts ~1.5 % at twice it (tests/test_measure.py). On the fake, main's align leaves focus up to
    65 um and stigY up to 0.34 off: 7-11 px of blur at a track view, half of it from stigY, which focus cannot fix.
    """
    m = _api()
    log = []
    # stigX: the two axes focus apart by 2 K_stig sx; the sum of both axes' sigma^2 (and each axis alone, at fixed
    # focus) is a parabola in sx. Fake pillar seed 4 came out of align with stigX 0.31: ~14 px of blur at 8.5 nm/px.
    # stigX goes last: tried before stigY, it moved the wrong way on ASIC M1 seed 8 (all stigY blur, saturated fit).
    for control, step in (("focus", 40e-6), ("stigY", 0.2), ("stigX", 0.2)):
        if not fa.get("ok") or fa["sigma_px"] <= max(3.0, 2 * tol * fa["W_px"]):
            break
        try:
            log.append(tune(inst, control, step, _cost(fa), frame_fn))
            img, ro = m._frame(inst, f"frame after {control}")
            fa = frame_fn(img, m._pixel(ro))
        except RuntimeError as e:  # out of writes or time: keep the reading we have
            if not budget_spent(e):
                raise
            log.append({"control": BUDGET, "why": str(e)})
            m.note_budget(inst, str(e))
            break
    return log, fa
