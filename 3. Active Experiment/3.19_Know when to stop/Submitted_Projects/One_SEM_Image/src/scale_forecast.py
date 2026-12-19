"""Price exposure schedules using only cross-fits on the two available specimens."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from statistics import fmean
from typing import Any

import numpy as np
from common import SAMPLES, require, samples
from controller import HIGH, LOW, SE

PRICE = 0.05
ROUTES = {"low": (LOW,), "both": (LOW, SE), "long": (LOW, HIGH)}
Schedule = dict[str, float]
Setting = tuple[str, int]
Row = dict[str, Any]


@dataclass(frozen=True)
class Donor:
    """A real calibration frame scored by a model trained on the opposite donor."""

    train: str
    episode: Row
    signal: Fraction | None
    loss: Schedule


def variation(image: np.ndarray) -> Fraction | None:
    """Return the exact variance fraction removed by replacing 512 values with 256 means.

    Use 2 by 2 sums rather than averages. A common intensity multiplier cancels.
    The integer accumulators are safe for the registered eight-bit crop.
    """
    require(image.shape == (1024, 1024) and image.dtype == np.uint8, "Unexpected input grid")
    fine = image.reshape(512, 2, 512, 2).sum((1, 3), dtype=np.int64)
    coarse = fine.reshape(256, 2, 256, 2).sum((1, 3))
    squares = int((fine * fine).sum())
    denominator = fine.size * squares - int(fine.sum()) ** 2
    numerator = coarse.size * (4 * squares - int((coarse * coarse).sum()))
    require(0 <= numerator <= denominator, "Invalid variance")
    return Fraction(numerator, denominator) if denominator else None


def setting(e: Row) -> Setting:
    """Get planned hardware and nominal voltage for the panel experiment only."""
    return e["sem"], int(e["voltage"])


def field_type(e: Row) -> str:
    """Describe a field by magnification band and etch, independently of specimen."""
    require(e["roi"].startswith(e["specimen"] + "_"), "Unrecognised field")
    return str(e["roi"])[len(e["specimen"]) + 1 :]


def supported(episodes: list[Row]) -> list[Row]:
    """Restrict the matched comparison by metadata availability, never by scores."""
    index: dict[tuple[Setting, str], set[str]] = {}
    for e in episodes:
        entry = index.setdefault((setting(e), field_type(e)), set())
        require(e["specimen"] in SAMPLES and e["specimen"] not in entry, "Repeated panel cell")
        entry.add(e["specimen"])
    return [e for e in episodes if len(index[setting(e), field_type(e)]) == len(SAMPLES)]


def invoice(e: Row) -> Schedule:
    """Charge every distinct requested exposure on the same registered footprint."""
    return {
        method: math.fsum(float(e["views"][v]["dwell_s"]) * 1e6 for v in recipe)
        for method, recipe in ROUTES.items()
    }


def average(values: list[Schedule]) -> Schedule:
    """Give every supplied row equal mass without treating frames as specimens."""
    require(len(values) > 0, "Empty reference set")
    return {option: fmean(r[option] for r in values) for option in ROUTES}


def choose(forecast: Schedule, costs: Schedule) -> str:
    """Use the declared price and favour low, then both, then long in exact ties."""
    require(
        forecast.keys() == costs.keys() == ROUTES.keys()
        and all(math.isfinite(x) and 0 <= x <= 100 for x in forecast.values())
        and all(math.isfinite(x) and x > 0 for x in costs.values()),
        "Invalid three-option forecast",
    )
    return min(ROUTES, key=lambda a: forecast[a] + PRICE * costs[a])


def training_fields(fold: str, rows: list[Donor]) -> dict[str, list[Donor]]:
    """Refuse pooled, in-sample, incomplete and target-contaminated libraries."""
    allowed = samples(fold)
    require(len(allowed) == 2, "Two source specimens required")
    indexed: dict[str, list[Donor]] = {}
    seen: set[str] = set()
    for r in rows:
        key = r.episode["identifier"]
        donor = r.episode["specimen"]
        require(
            len(r.train) == 1
            and donor in allowed
            and samples(r.train) == allowed - {donor}
            and key not in seen,
            "Inadmissible donor",
        )
        seen.add(key)
        indexed.setdefault(r.episode["roi"], []).append(r)
    require(
        len(indexed) == 8
        and all(sum(d.episode["standard"] for d in group) == 1 for group in indexed.values())
        and all(
            sum(group[0].episode["specimen"] == name for group in indexed.values()) == 4
            for name in allowed
        ),
        "Need eight training fields including the starter observations",
    )
    return indexed


def one_image(
    fields: dict[str, list[Donor]], signal: Fraction | None, rule: str
) -> tuple[Schedule, list[str]]:
    """Estimate a schedule's error without seeing any target metadata or label."""
    require(rule in {"nearest", "pooled", "starter"}, "Unknown single-field control")
    errors: list[Schedule] = []
    used: list[str] = []
    for group in fields.values():
        selected = group
        if rule == "starter":
            selected = [d for d in group if d.episode["standard"]]
        elif rule == "nearest" and signal is not None:
            distances = [
                (abs(d.signal - signal), d.episode["identifier"], d)
                for d in group
                if d.signal is not None
            ]
            if distances:
                selected = [min(distances, key=lambda x: (x[0], x[1]))[2]]
        errors.append(average([r.loss for r in selected]))
        used.extend(d.episode["identifier"] for d in selected)
    return average(errors), sorted(used)


def instrument(
    fields: dict[str, list[Donor]],
    hardware: Setting,
    types: set[str],
    shared: set[str],
    *,
    pooled: bool,
) -> tuple[Schedule, list[str]]:
    """Condition both donors on the same type mix and predict one whole panel."""
    estimates = []
    used: list[str] = []
    for group in fields.values():
        if field_type(group[0].episode) not in types:
            continue
        selected = [
            d
            for d in group
            if d.episode["identifier"] in shared
            and (not d.episode["standard"] if pooled else setting(d.episode) == hardware)
        ]
        require(pooled or len(selected) == 1, "Missing matching observation")
        estimates.append(average([r.loss for r in selected]))
        used.extend(d.episode["identifier"] for d in selected)
    require(len(estimates) == 2 * len(types), "Different donor panel")
    return average(estimates), sorted(used)
