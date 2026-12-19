"""Label-free SEM controller. Neither the decision nor estimator can open a test label."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from common import VIEWS, require
from scipy.ndimage import gaussian_filter

if TYPE_CHECKING:
    from decision import Policy
    from measure import Estimate, Predictor
    from reliable_sem.core import Replay

LOW = "bse_low"
HIGH = "bse_high"
SE = "se_low"
SH = "se_high"
CAPS = (0.0, 0.5, 10.0, 10.5, 20.5)
MAIN_CAP = 10.5
TOLERANCE = 5.0
FIXED = {
    "low": (LOW,),
    "high": (LOW, HIGH),
    "secondary": (LOW, SE),
    "secondary_high": (LOW, SH),
    "fuse_bse": (LOW, HIGH),
    "fuse_low": (LOW, SE),
    "fuse_all": (LOW, SE, HIGH, SH),
    "smooth": (LOW,),
}


@dataclass(frozen=True)
class Report:
    """A final segmentation and its complete cost and decision history.

    An abstention retains the last candidate for failure analysis only.
    """

    mask: np.ndarray
    selected: str
    accepted: bool
    risk_pp: float | None
    requested: tuple[str, ...]
    cost_proxy: float
    steps: list[dict[str, Any]]

    @property
    def fraction(self) -> float:
        """Read the exact percentage numerator at the prediction grid."""
        return float(self.mask.mean())


def dwell(stream: Replay) -> dict[str, float]:
    """Expose the known price list without touching a pixel."""
    require(set(stream.available) == set(VIEWS), "Need all four registered views")
    return {name: float(seconds * 1e6) for name, seconds in stream.available.items()}


def stage(name: str, prediction: Estimate, stream: Replay) -> dict[str, Any]:
    """Create a log row after acquiring and analysing one image."""
    return dict(view=name, cost_proxy=float(stream.cost), **prediction.features)


def decide(
    stream: Replay,
    predictor: Predictor,
    policy: Policy,
    cap: float = MAIN_CAP,
    *,
    allow_abstain: bool = True,
    assigned: tuple[str, ...] | None = None,
) -> Report:
    """Issue a strictly sequential sequence of requests before making a report.

    Args:
        stream: Fresh official replay exposing only requested observations.
        predictor: Callable from a single image to a frozen estimate.
        policy: Rule fitted entirely on the two training specimens.
        cap: Incremental dwell per registered pixel, excluding mandatory low BSE.
        allow_abstain: Whether an unreliable terminal mask may be withheld.
        assigned: Optional fixed purchase list for an exact matched comparison.
            This bypasses acquisition selection but always reselects the mask.

    Returns:
        The terminal reporting action, selected measurement, ordered requests and cost.

    Raises:
        ValueError: Invalid state, duplicate purchase, or budget breach.
    """
    require(
        not stream.requested and math.isfinite(cap) and cap >= 0,
        "Expected a fresh stream and a nonnegative cap",
    )
    costs = dwell(stream)
    if assigned is not None:
        require(
            len(set(assigned)) == len(assigned) and set(assigned) <= set(VIEWS) - {LOW},
            "Invalid assignment",
        )
        require(math.fsum(costs[v] for v in assigned) <= cap + 1e-12, "Schedule unaffordable")
    seen: dict[str, dict[str, float]] = {}
    reports: dict[str, np.ndarray] = {}
    steps = []
    acquire = LOW
    for _i in range(4):
        require(acquire in costs and acquire not in seen, "Duplicate or invalid acquisition")
        observation = stream.request(acquire)
        prediction = predictor(observation.image)
        reports[acquire] = prediction.mask
        step = stage(acquire, prediction, stream)
        seen[acquire] = {k: v for k, v in step.items() if k not in ("view", "cost_proxy")}
        spent = math.fsum(costs[v] for v in seen if v != LOW)
        require(spent <= cap + 1e-12, "Purchased beyond declared budget")
        steps.append(step)
        if assigned is not None and len(seen) <= len(assigned):
            acquire = assigned[len(seen) - 1]
            step.update(action=acquire, reason="assigned sequence")
            continue
        remaining = max(0.0, cap - spent) if assigned is None else 0.0
        result = policy.decide(seen, costs, remaining, allow_abstain)
        action = str(result["action"])
        choice = str(result["selected"])
        require(
            choice in seen and float(result["fraction"]) == float(reports[choice].mean()),
            "Unobserved or inconsistent report",
        )
        step.update(
            action=action,
            reason=result["reason"],
            selected=choice,
            risk_pp=result["risk_pp"],
            remaining_us=remaining,
        )
        if action in ("accept", "abstain"):
            return Report(
                reports[choice],
                choice,
                action == "accept",
                float(result["risk_pp"]),
                tuple(stream.requested),
                float(stream.cost),
                steps,
            )
        require(
            assigned is None and action in costs and costs[action] <= remaining + 1e-12,
            "Invalid action",
        )
        acquire = action
    raise ValueError("No terminal action")


def fixed(stream: Replay, predictor: Predictor, name: str) -> Report:
    """Compare single observations, numerical smoothing and equal-probability fusion."""
    require(not stream.requested and name in FIXED, "Invalid fixed policy")
    steps = []
    maps = []
    for view in FIXED[name]:
        obs = stream.request(view)
        image = obs.image
        if name == "smooth":
            ratio = stream.available[HIGH] / stream.available[LOW]
            image = gaussian_filter(
                image.astype(np.float32),
                math.sqrt(ratio) / (2 * math.sqrt(math.pi)),
                mode="reflect",
            )
        pred = predictor(image)
        steps.append(stage(view, pred, stream))
        maps.append(pred.probability)
    mixed = name.startswith("fuse")
    chosen = name if mixed or name == "smooth" else FIXED[name][-1]
    result = np.mean(maps, axis=0, dtype=np.float64) if mixed else maps[-1]
    for i, step in enumerate(steps):
        step.update(
            reason="fixed schedule",
            action="accept" if i + 1 == len(steps) else steps[i + 1]["view"],
        )
    return Report(
        result >= 0.5,
        chosen,
        accepted=True,
        risk_pp=None,
        requested=tuple(stream.requested),
        cost_proxy=float(stream.cost),
        steps=steps,
    )
