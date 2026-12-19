"""Separate changes in the warning from changes in the readers that it evaluates."""

from __future__ import annotations

from itertools import product
from statistics import fmean
from typing import Any, NamedTuple

from common import require

Row = dict[str, Any]
Pair = tuple[int, int]


class Observation(NamedTuple):
    """Warning and the two exact errors of one globally assigned reader pair."""

    warn: int
    start_pp: float
    paid_pp: float

    @property
    def miss(self) -> int:
        """Indicate an initial miss at the fixed tolerance."""
        return int(self.start_pp > 5)

    @property
    def benefit(self) -> int:
        """Net removal of a tolerance miss by changing the readout."""
        return self.miss - int(self.paid_pp > 5)


def contrast(values: dict[Pair, Observation]) -> Row:
    """Compare actual pairings to a regular bipartite graph of disjoint readers.

    The two sides of the graph index possible warning sources and possible reports.
    Both assignments use each fitted pair equally often in each role.
    """
    pairs = sorted(values)
    require(
        len(pairs) in (3, 9)
        and all(
            v.warn in (0, 1) and 0 <= v.start_pp <= 100 and 0 <= v.paid_pp <= 100
            for v in values.values()
        ),
        "Invalid coupling",
    )
    edges = [(i, j) for i, j in product(pairs, repeat=2) if i[0] != j[0] and i[1] != j[1]]
    degree = 2 if len(pairs) == 3 else 4
    require(
        all(sum(edge[k] == a for edge in edges) == degree for a, k in product(pairs, (0, 1))),
        "Each assignment needs the same weight in both roles",
    )
    request = sum(v.warn for v in values.values())
    miss = sum(v.miss for v in values.values())
    self_links = [(i, i) for i in pairs for _ in range(degree)]
    result: Row = {
        "n_pairs": len(pairs),
        "n_links": len(edges),
        "requests": request,
        "initial_misses": miss,
        "moving_request": int(0 < request < len(pairs)),
        "moving_miss": int(0 < miss < len(pairs)),
    }
    for option, links in (("own", self_links), ("other", edges)):
        require(
            sum(values[i].warn for i, j in links) == degree * request
            and sum(values[j].miss for i, j in links) == degree * miss,
            "Unequal marginals",
        )
        result[option + "_hits"] = sum(values[i].warn * values[j].miss for i, j in links)
        result[option + "_net"] = sum(values[i].warn * values[j].benefit for i, j in links)
        result[option + "_gain_pp"] = fmean(
            values[i].warn * (values[j].start_pp - values[j].paid_pp) for i, j in links
        )
    for k in ("hits", "net", "gain_pp"):
        result["delta_" + k] = result["own_" + k] - result["other_" + k]
    return result


def summarize(rows: list[Row]) -> Row:
    """Return expected event counts and field-balanced changes in error."""
    k = rows[0]["n_pairs"]
    n = rows[0]["n_links"]
    names = {x["roi"] for x in rows}
    require(
        len(rows) == len({r["case"] for r in rows})
        and all(r["n_pairs"] == k and r["n_links"] == n for r in rows),
        "Mixed or repeated subject rows",
    )
    output: Row = {
        "n": len(rows),
        "fields": len(names),
        "denom": n,
        "buys": sum(r["requests"] for r in rows) / k,
        "misses": sum(r["initial_misses"] for r in rows) / k,
        "extra_us_per_pixel_total": sum(r["requests"] * r["price"] for r in rows) / k,
    }
    for a, b, key in (
        (0, 0, "neither"),
        (1, 0, "request_only"),
        (0, 1, "miss_only"),
        (1, 1, "both"),
    ):
        output[key] = sum((x["moving_request"], x["moving_miss"]) == (a, b) for x in rows)
    for col in ("own", "other", "delta"):
        for field in ("hits", "net"):
            key = col + "_" + field
            output[key] = sum(r[key] for r in rows) / n
        key = col + "_gain_pp"
        output[key] = fmean(fmean(r[key] for r in rows if r["roi"] == f) for f in names)
    for field in ("hits", "net"):
        output[field + "_positive"] = sum(r["delta_" + field] > 0 for r in rows)
        output[field + "_negative"] = sum(r["delta_" + field] < 0 for r in rows)
        abs_max = max(abs(r["delta_" + field]) for r in rows)
        output[field + "_max_case"] = abs_max / n
    return output
