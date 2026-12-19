"""Measure a field from paid images, with no reference mask or specimen input."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.ndimage import zoom

if TYPE_CHECKING:
    from collections.abc import Callable

    from reliable_sem.core import Replay

    Predictor = Callable[[np.ndarray, int], np.ndarray]

PIXELS = 1024**2
RULES = ("conflict", "extended", "single", "fusion")
BSE = "bse_low"
SE = "se_low"


@dataclass(frozen=True)
class Measurement:
    """An abstention has no issued fraction or mask. The audit keeps the readings."""

    fraction: float | None
    mask: np.ndarray | None
    audit: dict[str, Any]


def measure(stream: Replay, predict: Predictor, rule: str = "conflict") -> Measurement:
    """Apply one specified policy to one new label-free challenge replay.

    Args:
        stream: Official Replay object. Only the two short observations can be requested.
        predict: Foreground probabilities from the paid image and grid side alone.
        rule: Use conflict for the original controller, extended for the exploratory
            endpoint warning with SE-only readout, single or fusion for fixed controls.

    Returns:
        An issued fraction on [0,1] and a matching full-grid binary mask, or neither
        when withheld. The audit records observations and charges on either path.
        Half the gap bounds the larger component error from below. It cannot certify
        the accuracy of the midpoint or supply a probability of success.

    Raises:
        ValueError: For an unknown policy, a reused stream, an invalid image or map
            or a first observation that exceeds the available budget.
    """
    if rule not in RULES or stream.requested or stream.cost:
        raise ValueError("Select one policy and a fresh replay")
    sides = {"single": (512,), "fusion": (256,)}.get(rule, (256, 512))

    def observe(view: str) -> list[np.ndarray]:
        """Only pass the purchased frame and grid to the image model."""
        frame = stream.request(view).image
        if frame.shape != (1024, 1024):
            raise ValueError("Use the registered 1024 by 1024 crop")
        maps = []
        for n in sides:
            values = np.asarray(predict(frame, n), dtype=np.float64)
            if values.shape != (n, n) or not np.all((values >= 0) & (values <= 1)):
                raise ValueError("A finite foreground probability is required at each cell")
            maps.append(values)
        return maps

    maps = observe(BSE)
    first = _read(maps)
    need = (
        rule == "fusion"
        or (rule == "conflict" and first["warning"] == "conflict")
        or (rule == "extended" and first["warning"] != "interior")
    )
    funds = SE in stream.available and (
        stream.cost + stream.available[SE] * 1e6 * PIXELS <= stream.budget + 1e-8
    )
    fused = False
    if need and funds:
        extra = observe(SE)
        fused = rule != "extended"
        maps = [(x + y) / 2 for x, y in zip(maps, extra, strict=True)] if fused else extra
    last = _read(maps)
    accepted = not (need and not funds)
    if rule in ("conflict", "extended"):
        accepted &= last["warning"] == "interior" or (
            rule == "conflict" and last["warning"] != "conflict"
        )
    audit = {
        "rule": rule,
        "sides": list(sides),
        "requests": list(stream.requested),
        "cost_proxy": float(stream.cost),
        "dwell_us_per_pixel": float(stream.cost) / PIXELS,
        "action": "accept" if accepted else "abstain",
        "readout": "BSE + SE" if fused else "SE" if need and funds else "BSE",
        "before": first,
        "after": last,
        "additional_frame_unavailable": need and not funds,
    }
    if not accepted:
        return Measurement(None, None, audit)
    mask = _locate(maps)
    fraction = float(mask.mean())
    if fraction != last["fraction"]:
        raise ArithmeticError("The mask changed the amount")
    return Measurement(fraction, mask, audit)


def _read(maps: list[np.ndarray]) -> dict[str, Any]:
    """Apply the five-point tolerance with a strict conflict and closed pass band."""
    fractions = [float((m >= 0.5).mean()) for m in maps]
    if len(fractions) == 1:
        return {
            "fraction": fractions[0],
            "readings": fractions,
            "radius_pp": None,
            "warning": None,
        }
    lo, hi = sorted(fractions)
    radius = 50 * (hi - lo)
    if radius > 5:
        warning = "conflict"
    elif hi <= 0.05:
        warning = "empty"
    elif lo >= 0.95:
        warning = "full"
    else:
        warning = "interior"
    return {
        "fraction": (hi + lo) / 2,
        "readings": fractions,
        "radius_pp": radius,
        "warning": warning,
    }


def _locate(maps: list[np.ndarray]) -> np.ndarray:
    """Keep hard agreements and rank the pooled disputes at the exact midpoint area."""
    hard = []
    for m in maps:
        n = 1024 // m.shape[0]
        hard.append((m >= 0.5).repeat(n, 0).repeat(n, 1))
    if len(hard) == 1:
        return hard[0]
    disputed = hard[0] ^ hard[1]
    result = hard[0] & hard[1]
    if disputed.any():
        score = np.zeros(int(disputed.sum()), dtype=np.float64)
        for m in maps:
            fine = zoom(
                m, 1024 // m.shape[0], order=1, mode="nearest", grid_mode=True, prefilter=False
            )
            score += fine[disputed]
        take = np.argsort(-score, kind="stable")[: score.size // 2]
        result.flat[np.flatnonzero(disputed)[take]] = True
    return result
