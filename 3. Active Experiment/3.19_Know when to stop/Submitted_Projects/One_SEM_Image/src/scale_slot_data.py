"""Define replay sets and exact membership for one-slot training contrasts."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from itertools import product
from typing import TYPE_CHECKING, Any

import scale_slots as sl
from common import DATA, SAMPLES, read_csv, read_json, require
from scale_forecast import ROUTES

if TYPE_CHECKING:
    from pathlib import Path

Row = dict[str, Any]

LIBRARIES = {"compact": 10000, **sl.POOLS}
VIEWS = ("bse_low", "se_low", "bse_high")
READERS = (0, *sl.SEEDS)
MASKS = 402 * len(READERS) * len(LIBRARIES) * len(sl.SIDES)


def more_episodes(rows: list[sl.Record], cases: list[Row]) -> list[Row]:
    """Append only short BSE frames outside complete four-view groups.

    The auxiliary observations can support a direct short-BSE report only.
    All acquisition choices and voltage pair tests use complete episodes.
    """
    extra = []
    base = {(e["roi"], e["sem"], e["voltage"]) for e in cases}
    for r in rows:
        signature = r["roi"], r["sem"], int(r["voltage"])
        if (r["detector"], r["dwell"]) != ("BSE", "low") or signature in base:
            continue
        extra.append(
            {
                "identifier": "single_" + r["image_id"],
                "roi": r["roi"],
                "sem": r["sem"],
                "voltage": int(r["voltage"]),
                "specimen": r["sample"],
                "standard": False,
                "stack": int(r["stack"]),
                "crop_yxhw": [int(r["crop_y"]), int(r["crop_x"]), 1024, 1024],
                "views": {
                    "bse_low": {
                        "file_id": int(r["image_id"]),
                        "row": int(r["row"]),
                        "dwell_s": float(r["dwell_s"]),
                    }
                },
            }
        )
    return extra


def price(e: Row, name: str) -> Decimal:
    """Invoice in microseconds per registered pixel for the named schedule."""
    return sum(
        (Decimal(str(e["views"][v]["dwell_s"])) * 1000000 for v in ROUTES[name]), Decimal(0)
    )


def population(data: Path = DATA) -> list[Row]:
    """Validate the complete four-view population and the three coverage-only frames."""
    series = read_json(data / "episodes.json")
    rows = read_csv(data / "inventory.csv")
    require(
        len(series) == 133
        and len({e["identifier"] for e in series}) == 133
        and sum(e["standard"] for e in series) == 12
        and all(len(e["views"]) == 4 for e in series),
        "Wrong replay panel",
    )
    out = series + more_episodes(rows, series)
    ids = [e["views"]["bse_low"]["file_id"] for e in out]
    require(
        len(out) == len(set(ids)) == 136
        and len({e["identifier"] for e in out}) == 136
        and Counter(e["voltage"] for e in out if e["sem"] != sl.SOURCE)
        == Counter(
            int(r["voltage"])
            for r in rows
            if r["sem"] != sl.SOURCE and r["detector"] == "BSE" and r["dwell"] == "low"
        ),
        "Missing initial image",
    )
    for e in out:
        for role, meta in e["views"].items():
            r = rows[meta["row"]]
            require(
                (
                    e["roi"],
                    e["specimen"],
                    e["stack"],
                    e["sem"],
                    e["voltage"],
                    meta["file_id"],
                    role,
                )
                == (
                    r["roi"],
                    r["sample"],
                    int(r["stack"]),
                    r["sem"],
                    int(r["voltage"]),
                    int(r["image_id"]),
                    r["detector"].lower() + "_" + r["dwell"],
                )
                and abs(Decimal(str(meta["dwell_s"])) - Decimal(r["dwell_s"])) < Decimal("1e-18"),
                "Acquisition mapping drift",
            )
    return list(out)


def fold(e: Row) -> str:
    """Both fitted specimens exclude all views of the target."""
    require(e["specimen"] in SAMPLES, "Unknown specimen")
    return "".join(str(i) for i, name in enumerate(SAMPLES) if name != e["specimen"])


def routes(e: Row) -> tuple[str, ...]:
    """Extra frames only answer the initial measurement question."""
    return tuple(ROUTES) if len(e["views"]) == 4 else ("low",)


def pairs(series: list[Row]) -> list[tuple[Row, Row]]:
    """Pair settings outside the training instrument at precisely matched short dwell."""
    lookup = {
        (e["roi"], e["sem"], e["voltage"]): e
        for e in series
        if len(e["views"]) == 4 and e["sem"] != sl.SOURCE
    }
    matched = [
        (e, lookup[e["roi"], e["sem"], 20000])
        for e in lookup.values()
        if e["voltage"] == 5000 and (e["roi"], e["sem"], 20000) in lookup
    ]
    require(
        len(lookup) == 97
        and len(matched) == 29
        and len({x["roi"] for x, _ in matched}) == 12
        and all(price(a, r) == price(b, r) for a, b in matched for r in ("low", "both"))
        and sum(price(a, "long") == price(b, "long") for a, b in matched) == 28,
        "Unexpected support or exposure prices",
    )
    return matched


def cohorts(series: list[Row]) -> dict[str, list[Row]]:
    """Declare the matched grid, coverage checks and common-field influence analyses."""
    paired = pairs(series)
    complete = [e for e in series if len(e["views"]) == 4]
    outside = [e for e in complete if e["sem"] != sl.SOURCE]
    coverage = [e for e in series if e["sem"] != sl.SOURCE]
    out = {
        "starter": [e for e in complete if e["standard"]],
        "stress": [e for e in complete if not e["standard"]],
        "outside": outside,
        "outside5": [e for e in outside if e["voltage"] == 5000],
        "all_short": coverage,
        "all_short5": [e for e in coverage if e["voltage"] == 5000],
    }
    require(list(map(len, out.values())) == [12, 121, 97, 31, 100, 32], "Cohort drift")
    for ix, v in enumerate((5, 20)):
        out[f"pair{v}"] = [pair[ix] for pair in paired]
        out[f"longmatch{v}"] = [
            pair[ix] for pair in paired if price(pair[0], "long") == price(pair[1], "long")
        ]
        out[f"source{v}"] = [
            e for e in complete if e["sem"] == sl.SOURCE and e["voltage"] == 1000 * v
        ]
    outside_instruments = sorted({e["sem"] for e in outside})
    for i, sem in enumerate(outside_instruments):
        missing = [(a, b) for a, b in paired if a["sem"] != sem]
        labels = {a["roi"] for a, _ in missing}
        for ix, v in enumerate((5, 20)):
            out[f"minus{i}_{v}"] = [pair[ix] for pair in missing]
            out[f"common{i}_{v}"] = [pair[ix] for pair in paired if pair[0]["roi"] in labels]
            out[f"only{i}_{v}"] = [pair[ix] for pair in paired if pair[0]["sem"] == sem]
    return out


def expected_keys(series: list[Row]) -> set[tuple[str, int, str, str, int]]:
    """The full ledger must have one observation per recipe, readout and case."""
    out = {
        (lib, side, e["identifier"], option, seed)
        for e in series
        for lib, side, option, seed in product(LIBRARIES, sl.SIDES, routes(e), READERS)
    }
    require(len(out) == MASKS, "Observation count drift")
    return out
