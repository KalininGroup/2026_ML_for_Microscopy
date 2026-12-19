"""Sequential mask selection and one-step acquisition from paired training errors."""

from __future__ import annotations

from itertools import combinations
from math import isfinite
from typing import TYPE_CHECKING, NamedTuple, TypedDict

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = ["TrainingRow", "fit_policy"]

_VIEWS = ("bse_low", "se_low", "bse_high", "se_high")
_PRICE_PP_PER_US = 0.05


class TrainingRow(TypedDict):
    """Reference fraction and predictions from a model trained on the other specimen."""

    truth: float
    views: Mapping[str, Mapping[str, float]]


class _State(NamedTuple):
    names: tuple[str, ...]
    profiles: np.ndarray
    errors: np.ndarray
    report_errors: np.ndarray


class Policy:
    """Compare affordable single-view purchases with reporting the current mask."""

    def __init__(self, states: dict[frozenset[str], _State], tolerance_pp: float) -> None:
        """Store only the fold's training summaries and the acceptance threshold."""
        self._states = states
        self._tolerance_pp = tolerance_pp

    def decide(
        self,
        seen: Mapping[str, Mapping[str, float]],
        costs: Mapping[str, float],
        budget: float,
        allow_abstain: bool = True,  # noqa: FBT001, FBT002 - positional replay interface
    ) -> dict[str, str | float]:
        """Choose one action without observing candidates or charging replay.

        Args:
            seen: Features of acquired views, including low BSE.
            costs: Dwell in microseconds per pixel for each view.
            budget: Remaining incremental dwell in the same units.
            allow_abstain: If false, force a report when no purchase qualifies.

        Returns:
            Action and reason, current selected mask name, its hard fraction and
            estimated absolute error in pp. On abstention the mask is diagnostic.

        Raises:
            ValueError: For invalid dwell, budget, state or observed features.
        """
        key = frozenset(seen)
        if key not in self._states:
            raise ValueError("Expected a subset of the four views including bse_low")
        if not isfinite(budget) or budget < 0:
            raise ValueError("Remaining budget must be finite and nonnegative")
        state = self._states[key]
        risk, nearby = _estimate(state.profiles, state.errors, _profile(seen, state.names))
        index = int(risk.argmin())
        selected = state.names[index]
        risk_pp = float(risk[index])

        purchase = None
        best_net = 0.0
        stop = "no affordable view"
        for name in _VIEWS:
            if name in seen:
                continue
            cost = costs[name]
            if not isfinite(cost) or cost <= 0:
                raise ValueError("Dwell must be positive and finite")
            if cost > budget + 5e-15:  # Allow roundoff after subtracting previous charges.
                continue
            stop = "no positive net gain"
            after = self._states[key | {name}].report_errors
            gains = (state.report_errors - after)[nearby]
            # With equal local weights, dropping the largest gain is the worst deletion.
            worst = float((gains.sum() - gains.max()) / (len(gains) - 1))
            net = worst - _PRICE_PP_PER_US * cost
            if net > best_net + 1e-12:
                best_net = net
                purchase = name

        if purchase:
            action, reason = purchase, f"minimum net gain {best_net:.3g} pp"
        elif risk_pp <= self._tolerance_pp + 1e-12:
            action, reason = "accept", f"within tolerance, {stop}"
        elif allow_abstain:
            action, reason = "abstain", f"above tolerance, {stop}"
        else:
            action, reason = "accept", f"forced report, {stop}"
        return {
            "action": action,
            "selected": selected,
            "fraction": float(seen[selected]["fraction"]),
            "risk_pp": risk_pp,
            "reason": reason,
        }


def fit_policy(rows: Sequence[TrainingRow], tolerance_pp: float = 5.0) -> Policy:
    """Tabulate the eight possible acquired sets from one outer fold.

    Args:
        rows: Eight inner specimen-cross-fitted regions with truth and all four views.
        tolerance_pp: Threshold on estimated absolute error at a terminal decision.

    Returns:
        A policy using the same reporting rule at every budget.

    Raises:
        ValueError: For an invalid row count, tolerance, truth or view features.
    """
    if len(rows) != 8:
        raise ValueError("Expected eight cross-fitted training regions")
    if not isfinite(tolerance_pp) or tolerance_pp < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    if any(not 0 <= row["truth"] <= 1 for row in rows):
        raise ValueError("Truth must be a fraction in [0, 1]")

    states = {}
    for count in range(len(_VIEWS)):
        for extra in combinations(_VIEWS[1:], count):
            names = (_VIEWS[0], *extra)
            profiles = np.stack([_profile(row["views"], names) for row in rows])
            errors = np.array(
                [
                    [100 * abs(row["views"][v]["fraction"] - row["truth"]) for v in names]
                    for row in rows
                ]
            )
            # Leave each region out of its own mask choice, including feature scaling.
            report_errors = np.empty(len(rows))
            for i, profile in enumerate(profiles):
                other = np.arange(len(rows)) != i
                risk, _ = _estimate(profiles[other], errors[other], profile)
                report_errors[i] = errors[i, risk.argmin()]
            states[frozenset(names)] = _State(names, profiles, errors, report_errors)
    return Policy(states, tolerance_pp)


def _profile(views: Mapping[str, Mapping[str, float]], names: tuple[str, ...]) -> np.ndarray:
    """Summarize area, instability and contrast.

    Args:
        views: One region's view features.
        names: Acquired subset in fixed order, beginning with low BSE.

    Returns:
        A vector with the first area, later signed differences and two cues per view.

    Raises:
        ValueError: For an invalid mask fraction or nonfinite feature.
    """
    low = views["bse_low"]["fraction"]
    values: list[float] = []
    for name in names:
        view = views[name]
        fraction = view["fraction"]
        if not 0 <= fraction <= 1:
            raise ValueError("Mask fraction must lie in [0, 1]")
        area = fraction if name == "bse_low" else fraction - low
        instability = (
            view["sd_pp"] + view["sensitivity_pp"] / 2 + 100 * abs(fraction - view["soft"])
        )
        values.extend((area, instability, view["contrast"]))
    if not np.isfinite(values).all():
        raise ValueError("View features must be finite")
    return np.asarray(values)


def _estimate(
    profiles: np.ndarray, errors: np.ndarray, query: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Shrink local mask errors toward the fold mean.

    Args:
        profiles: Training profiles at this acquired set.
        errors: Absolute area errors for the corresponding regions and views.
        query: Current profile in the same view order.

    Returns:
        Estimated per-view errors and indices of local gain pairs, including ties.
    """
    low, high = profiles.min(axis=0), profiles.max(axis=0)
    difference = np.abs(profiles - np.clip(query, low, high))
    distances = (difference / np.maximum(high - low, 1e-12)).sum(axis=1)
    neighbours = distances <= np.partition(distances, 2)[2]
    risk = 0.75 * errors[neighbours].mean(axis=0) + 0.25 * errors.mean(axis=0)
    return risk, neighbours
