"""Let a coarse grid request another exposure without changing the fine-grid mask."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scale_workflow import BSE, PIXELS, SE, Measurement

if TYPE_CHECKING:
    from collections.abc import Callable

    from reliable_sem.core import Replay
    from scale_workflow import Predictor

RULES = ("first", "endpoint", "sentinel", "always")
Row = dict[str, Any]


def decide(
    rule: str, observe: Callable[[str, int], int], *, can_pay: Callable[[], bool] = lambda: True
) -> Row:
    """Request 512 first. Only the sentinel consults 256, and only on interior areas.

    Counts are on the delivered 1024 grid. The alternative detector may be read
    only after committing to acquire it. A blocked request cannot issue a result.
    """
    if rule not in RULES:
        raise ValueError(f"Unknown policy {rule}")
    calls = []

    def read(view: str, side: int) -> int:
        """Record the measured count and the order in which the grids were visited."""
        x = observe(view, side)
        if not isinstance(x, int) or not 0 <= x <= PIXELS:
            raise ValueError("Invalid area count")
        calls.append((view, side))
        return x

    def stage(view: str) -> tuple[int, str]:
        """Check area extremes before requesting a second grid for comparison.

        Args:
            view: Detector observation to measure.

        Returns:
            The foreground reading and the reason to stop or request another view.
        """
        x = read(view, 512)
        if rule in ("always", "first"):
            return x, "baseline"
        if 20 * x <= PIXELS:
            return x, "empty"
        if 20 * (PIXELS - x) <= PIXELS:
            return x, "full"
        if rule == "sentinel" and 10 * abs(read(view, 256) - x) > PIXELS:
            return x, "conflict"
        return x, "interior"

    first, initial = stage(BSE)
    need = rule == "always" or initial not in ("interior", "baseline")
    buy = need and can_pay()
    final, check = stage(SE) if buy else (first, initial)
    return {
        "rule": rule,
        "initial512": first,
        "final512": final,
        "reason": initial,
        "final_reason": check,
        "purchased": int(buy),
        "issued": int((not need or buy) and check in ("interior", "baseline")),
        "blocked": int(need and not buy),
        "passes": 3 * len(calls),
        "reads": ";".join(f"{v}/{g}" for v, g in calls),
    }


def uncertainty(percent: float, reader: str, calibration: Row) -> Row:
    """Describe errors on reciprocal training fields, without assigning a guarantee.

    Args:
        percent: Measured area on a percent scale.
        reader: BSE (low), SE (se) or the equal probability average (both).
        calibration: Out-of-specimen errors for the two permitted training specimens.

    Returns:
        Typical and worst donor errors, support and a bounded empirical range.
    """
    errors = calibration["errors"][reader]
    radius = errors["max_pp"]
    return {
        "fields": calibration["n"],
        "specimens": len(calibration["specimens"]),
        "median_error_pp": errors["median_pp"],
        "max_error_pp": radius,
        "range_pct": [max(0.0, percent - radius), min(100.0, percent + radius)],
    }


def prediction(predict: Predictor, frame: np.ndarray, side: int) -> np.ndarray:
    """Reject malformed frames and maps before thresholding a fractional area."""
    if frame.shape != (1024, 1024):
        raise ValueError("Expected registered crop")
    values = np.asarray(predict(frame, side))
    if values.shape != (side, side) or not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Invalid probability map")
    return values


def measure(
    stream: Replay, predict: Predictor, rule: str = "sentinel", *, calibration: Row | None = None
) -> Measurement:
    """Apply the selective policy to an unused replay and return a consistent mask and fraction.

    Args:
        stream: Challenge replay with a short BSE exposure available.
        predict: Foreground probabilities from the acquired image and requested side.
        rule: First or always for forced controls, endpoint or sentinel for a rechecked report.
        calibration: Optional reciprocal training errors for reporting only.

    Returns:
        The 512 hard mask repeated on the original grid and its foreground fraction,
        or neither on abstention. The audit retains the charges and both alarm states.
    """
    if stream.requested or stream.cost:
        raise ValueError("Use a fresh replay")
    frames: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    steps: list[Row] = []

    def observe(view: str, side: int) -> int:
        """Buy each detector view once and count the predicted pixels at the requested grid.

        Args:
            view: Requested detector exposure.
            side: Side of the prediction grid in pixels.

        Returns:
            Foreground area as a pixel count on the reference grid.
        """
        if view not in frames:
            frames[view] = stream.request(view).image
        hard = prediction(predict, frames[view], side) >= 0.5
        pixels = int(hard.sum()) * (PIXELS // side**2)
        percent = 100 * pixels / PIXELS
        if side == 512:
            masks[view] = hard
            reader = "low" if view == BSE else "se"
            steps.append(
                {
                    "view": view,
                    "cumulative_us_per_pixel": float(stream.cost) / PIXELS,
                    "fine_pct": percent,
                    "coarse_pct": None,
                    "gap_pp": None,
                    "donor_errors": uncertainty(percent, reader, calibration)
                    if calibration
                    else None,
                }
            )
        else:
            steps[-1].update(coarse_pct=percent, gap_pp=abs(percent - steps[-1]["fine_pct"]))
        return pixels

    def can_pay() -> bool:
        """Check both availability and the remaining dwell before requesting SE."""
        return SE in stream.available and (
            stream.cost + stream.available[SE] * 1e6 * PIXELS <= stream.budget + 1e-8
        )

    details = decide(rule, observe, can_pay=can_pay)
    for i, step in enumerate(steps):
        reason = details["reason" if i == 0 else "final_reason"]
        step["endpoint"] = None if reason == "baseline" else reason in ("empty", "full")
        step["reason"] = "no alarm" if reason == "interior" else reason
        step["action"] = "issue" if details["issued"] else "withhold"
        if i == 0 and details["purchased"]:
            step["action"] = "request SE"
        elif details["blocked"]:
            step["action"] = "withhold, SE unavailable or over budget"
    details.update(
        steps=steps,
        requests=list(stream.requested),
        cost_proxy=float(stream.cost),
        dwell_us_per_pixel=float(stream.cost) / PIXELS,
    )
    if not details["issued"]:
        return Measurement(None, None, details)
    result = masks[SE if details["purchased"] else BSE].repeat(2, 0).repeat(2, 1)
    if int(result.sum()) != details["final512"]:
        raise ArithmeticError("Report changed the amount")
    return Measurement(float(result.mean()), result, details)
