"""Enumerate the two purchase controls independently from the original reports."""

from __future__ import annotations

import csv
import itertools
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

PAPER = Path(__file__).resolve().parents[3]
EPISODES = "study/data/episodes.json"
SCORES = "study/scale-v1/stress/fields.csv"
WARNINGS = "study/scale-v1/stop-stress/fields.csv"
ACTIONS = "runs/scale-v1/actions-stress/decisions.csv"
PIXELS = 1024**2


class Reading(NamedTuple):
    """One labelled acquisition with its exact extra dwell and initial status."""

    field: str
    dwell: Fraction
    selected: bool
    missed: bool


def tally(panels: list[list[Reading]]) -> dict[str, int]:
    """Count assignments separately on each specimen, retaining labelled multiplicity.

    Args:
        panels: Available fields for each microscope and voltage on this specimen.

    Returns:
        All schedules and those that only buy on initial misses, before and after
        matching the number of purchases per physical field.
    """
    choices = []
    target: Counter[str] = Counter()
    for panel in panels:
        selected = [x for x in panel if x.selected]
        target.update(x.field for x in selected)
        bill = sum(x.dwell for x in selected)
        choices.append(
            [
                subset
                for subset in itertools.combinations(panel, len(selected))
                if sum(x.dwell for x in subset) == bill
            ]
        )
    schedules = hits = matched = matched_hits = 0
    for selection in itertools.product(*choices):
        requests = list(itertools.chain.from_iterable(selection))
        perfect = all(x.missed for x in requests)
        schedules += 1
        hits += perfect
        if Counter(x.field for x in requests) == target:
            matched += 1
            matched_hits += perfect
    return {
        "purchases": target.total(),
        "selected_misses": sum(x.selected and x.missed for panel in panels for x in panel),
        "assignments": schedules,
        "all_on_misses": hits,
        "field_matched": matched,
        "field_matched_all_on_misses": matched_hits,
    }


def _read(name: str) -> str:
    """Read one of the recorded tables used in the conditional placement calculation."""
    return (PAPER / name).read_text(encoding="utf-8-sig")


def _index(name: str, policy: str, expected: set[str]) -> dict[str, dict[str, str]]:
    """Require exactly one record of the requested policy for each condition."""
    rows = [r for r in csv.DictReader(_read(name).splitlines()) if r["policy"] == policy]
    index = {r["case"]: r for r in rows}
    if len(rows) != len(expected) or index.keys() != expected:
        raise ValueError(f"Repeated or missing {policy} decision")
    return index


def _count(value: str, side: int) -> int:
    """Recover the registered pixel count from a binary grid fraction."""
    fraction = Fraction(float(value))
    if not 0 <= fraction <= 1 or (fraction * side**2).denominator != 1:
        raise ValueError(f"Fraction incompatible with grid {side}")
    return int(fraction * PIXELS)


def _groups() -> dict[str, list[list[Reading]]]:
    """Rebuild the initial midpoint and validate its recorded purchase and bill.

    Returns:
        Panels grouped by specimen so that field totals can be fixed independently.

    Raises:
        ValueError: If the observed schedules, prices or outcomes disagree.
    """
    episodes = [e for e in json.loads(_read(EPISODES), parse_float=Fraction) if not e["standard"]]
    cases = {e["identifier"] for e in episodes}
    low = _index(SCORES, "low_256", cases)
    high = _index(SCORES, "low_512", cases)
    gate = _index(WARNINGS, "conflict_forced", cases)
    sealed = _index(ACTIONS, "conflict", cases) if (PAPER / ACTIONS).exists() else {}
    panels: dict[tuple[str, str, int], list[Reading]] = defaultdict(list)
    owners: dict[str, str] = {}
    for episode in episodes:
        case, field, sample = episode["identifier"], episode["roi"], episode["specimen"]
        row = gate[case]
        a = _count(low[case]["prediction_fraction"], 256)
        b = _count(high[case]["prediction_fraction"], 512)
        truth = _count(row["reference_fraction"], 1024)
        purchase = 10 * abs(a - b) > PIXELS
        miss = 10 * abs(a + b - 2 * truth) > PIXELS
        bse, se = (episode["views"][v] for v in ("bse_low", "se_low"))
        extra = se["dwell_s"] * 10**6
        price = (bse["dwell_s"] * 10**6 + purchase * extra) * PIXELS
        request = "bse_low+se_low" if purchase else "bse_low"
        if (
            owners.setdefault(field, sample) != sample
            or any(_count(r[case]["reference_fraction"], 1024) != truth for r in (low, high))
            or row["purchase"] != str(purchase)
            or row["initial_bad"] != str(miss)
            or row["requested"] != request
            or not math.isclose(float(row["cost_proxy"]), float(price), rel_tol=1e-14)
        ):
            raise ValueError(f"Observed decision mismatch on {case}")
        if sealed:
            action = sealed[case]
            if (
                _count(action["first_a"], 256) != a
                or _count(action["first_b"], 512) != b
                or action["views"] != request
                or action["cost_proxy"] != row["cost_proxy"]
            ):
                raise ValueError(f"Sealed action mismatch on {case}")
        panel = panels[sample, episode["sem"], episode["voltage"]]
        panel.append(Reading(field, extra, purchase, miss))
    if (len(cases), len(episodes), len(panels), len(owners)) != (121, 121, 33, 12):
        raise ValueError("Unexpected panel inventory")
    groups: dict[str, list[list[Reading]]] = defaultdict(list)
    for (sample, _, _), readings in panels.items():
        if not 2 <= len(readings) == len({x.field for x in readings}) <= 4:
            raise ValueError("Incomplete or duplicated panel")
        groups[sample].append(readings)
    return groups


def main() -> None:
    """Print the exact within-specimen factors and their joint counts."""
    counts = {sample: tally(panels) for sample, panels in _groups().items()}
    joint = {}
    for key in next(iter(counts.values())):
        values = [r[key] for r in counts.values()]
        joint[key] = sum(values) if key in {"purchases", "selected_misses"} else math.prod(values)
    print(json.dumps({**counts, "joint": joint}, indent=2))


if __name__ == "__main__":
    main()
