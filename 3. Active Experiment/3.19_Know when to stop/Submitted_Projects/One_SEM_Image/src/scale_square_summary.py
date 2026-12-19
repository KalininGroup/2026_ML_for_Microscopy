"""Exact acquisition placement and the accounting of two choices of measurement pair."""

from __future__ import annotations

import itertools
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from math import prod
from statistics import fmean
from typing import Any

import scale_square as sq
from common import require
from scale_map import CELLS

PRICE = 0.05
Row = dict[str, Any]
MEANS = (
    "error",
    "dwell",
    "loss",
    "passes256",
    "passes512",
    "extra256",
    "extra512",
    "base_error",
    "common",
    "excess",
    "net",
    "gross",
    "se_common",
    "se_excess",
    "uniform_loss",
    "uniform_mae",
    "uniform_us",
)
TOTALS = (
    "bought",
    "hits",
    "rescued",
    "induced",
    "miss",
    "issued",
    "wrong",
    "uniform_miss",
    "issued_error_sum",
)


def geometry(x: tuple[int, int], y: tuple[int, int], truth: int) -> Row:
    """Decompose expected absolute error across two equiprobable pairs in integer units."""
    total = sum(x) + sum(y)
    common = abs(total - 4 * truth)
    half = abs(sum(x) - sum(y))
    actual = abs(sum(x) - 2 * truth) + abs(sum(y) - 2 * truth)
    require(actual == max(common, half), "Pair decomposition mismatch")
    unit = 100 / (4 * CELLS)
    return {
        "centre": unit * total,
        "common": unit * common,
        "spread": unit * half,
        "excess": unit * max(0, half - common),
        "error": unit * actual,
    }


def allocation(rows: list[Row]) -> tuple[int, list[Fraction]]:
    """Exact marginal purchases with the observed count and added dwell inside a panel."""
    original = tuple(i for i, r in enumerate(rows) if r["bought"])
    prices = [Decimal(r["extra"]) for r in rows]

    def cost(group: tuple[int, ...]) -> Decimal:
        """Sum the prices at the positions assigned an additional exposure."""
        return sum((prices[i] for i in group), Decimal(0))

    limit = cost(original)
    groups = [
        e for e in itertools.combinations(range(len(rows)), len(original)) if cost(e) == limit
    ]
    require(original in groups and len(groups) > 0, "Infeasible charged allocation")
    probs = [Fraction(sum(i in group for group in groups), len(groups)) for i in range(len(rows))]
    require(
        sum(probs) == len(original)
        and sum(p * Fraction(u) for p, u in zip(probs, prices, strict=True)) == Fraction(limit),
        "Billing conservation failed",
    )
    return len(groups), probs


def uniform(rows: list[Row]) -> tuple[int, int, list[Row]]:
    """Calculate expected forced scores for equal-probability placements, one edge only."""
    groups: dict[tuple[str, str, int], list[Row]] = defaultdict(list)
    for r in rows:
        groups[r["specimen"], r["sem"], r["kv"]].append(r)
    counts, result = [], []
    for group in groups.values():
        ways, probs = allocation(group)
        counts.append(ways)
        for r, q in zip(group, probs, strict=True):
            fee = float(r["initial"]) + float(q) * float(r["extra"])
            error = (1 - float(q)) * r["base_error"] + float(q) * r["se_error"]
            misses = (1 - q) * int(r["base_error"] > 5) + q * int(r["se_error"] > 5)
            result.append(
                {
                    **r,
                    "uniform_p": float(q),
                    "uniform_mae": error,
                    "uniform_loss": error + PRICE * fee,
                    "uniform_miss": float(misses),
                    "uniform_us": fee,
                }
            )
    return prod(counts), sum(n > 1 for n in counts), result


def group_score(source: list[Row]) -> Row:
    """Keep cost and error field-balanced, and use raw counts for failure denominators."""
    ways, varying, rows = uniform(source)
    by_field: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        by_field[r["roi"]].append(r)
    require(len({r["case"] for r in rows}) == len(rows) > 0, "Repeated case")

    def mean(k: str) -> float:
        """Average the score over settings within each field, then across fields."""
        return fmean(fmean(v[k] for v in group) for group in by_field.values())

    n = len(rows)
    out = {
        "n": n,
        "fields": len(by_field),
        "placements": ways,
        "movable_panels": varying,
        **{k: mean(k) for k in MEANS},
        **{k: sum(r[k] for r in rows) for k in TOTALS},
        "total_us": sum(r["dwell"] for r in rows),
        "worst": max(r["error"] for r in rows),
    }
    require(
        abs(out["total_us"] - sum(r["uniform_us"] for r in rows)) < 1e-10,
        "Spending mismatch",
    )
    out.update(
        {
            "coverage": out["issued"] / n,
            "wrong_all": out["wrong"] / n,
            "wrong_issued": out["wrong"] / out["issued"] if out["issued"] else None,
            "issued_case_mae": out["issued_error_sum"] / out["issued"] if out["issued"] else None,
        }
    )
    return out


def mixture(a: Row, b: Row) -> Row:
    """Expected loss when choosing between two policies uniformly before a case."""
    require(a["n"] == b["n"] and a["fields"] == b["fields"], "Different supports")
    out: Row = {
        "n": a["n"],
        "fields": a["fields"],
        **{k: (a[k] + b[k]) / 2 for k in (*MEANS, *TOTALS, "total_us", "coverage", "wrong_all")},
        "edges_with_choices": int(a["placements"] > 1) + int(b["placements"] > 1),
    }
    out["wrong_issued"] = out["wrong"] / out["issued"] if out["issued"] else None
    out["issued_case_mae"] = out["issued_error_sum"] / out["issued"] if out["issued"] else None
    for side in (256, 512):
        require(
            abs(out[f"passes{side}"] - out[f"extra{side}"] - 3) < 1e-10,
            "Initial compute imbalance",
        )
    require(
        abs(out["base_error"] - out["common"] - out["excess"]) < 1e-10,
        "Wrong mixture geometry",
    )
    return out


def contrasts(values: dict[tuple[str, str], Row]) -> Row:
    """Attribute priced loss changes and test the pre-specified decision criteria."""
    g = values["grid", "conflict"]
    lib = values["library", "conflict"]
    initial = g["base_error"] - lib["base_error"]
    net = g["net"] - lib["net"]
    change = g["loss"] - lib["loss"]
    require(
        abs(change - initial + net) < 1e-10
        and abs(initial - g["excess"] + lib["excess"]) < 1e-10
        and abs(g["common"] - lib["common"]) < 1e-10
        and abs(g["se_common"] - lib["se_common"]) < 1e-10,
        "Failed error and price decomposition",
    )
    output: Row = {
        "n": g["n"],
        "fields": g["fields"],
        "initial_difference": initial,
        "gain_difference": net,
        "loss_difference": change,
        "dwell_difference": g["dwell"] - lib["dwell"],
        "miss_difference": g["miss"] - lib["miss"],
    }
    for axis, candidate, other in (("grid", g, lib), ("library", lib, g)):
        fixed = [values[axis, r] for r in ("always", "first")]
        preferred = (
            candidate["loss"] < other["loss"] - 1e-12
            and candidate["dwell"] <= other["dwell"] + 1e-12
            and candidate["miss"] <= other["miss"]
        )
        beats_fixed = all(
            candidate["loss"] < r["loss"] - 1e-12 and candidate["miss"] <= r["miss"] for r in fixed
        )
        targeted = (
            candidate["edges_with_choices"] > 0
            and candidate["loss"] < candidate["uniform_loss"] - 1e-12
            and candidate["miss"] <= candidate["uniform_miss"] + 1e-12
        )
        output.update(
            {
                f"{axis}_preferred": preferred,
                f"{axis}_better_gain": preferred and candidate["net"] > other["net"] + 1e-12,
                f"{axis}_beats_fixed": beats_fixed,
                f"{axis}_beats_uniform": targeted,
                f"{axis}_justified": beats_fixed and targeted,
            }
        )
    return output


def aggregate(rows: list[Row]) -> tuple[list[Row], list[Row], Row]:
    """Summarise the four edges and both strategies on one matched population."""
    edges, axes = {}, {}
    for mode in sq.ACTIONS:
        for name in sq.EDGES:
            cohort = [r for r in rows if r["edge"] == name and r["rule"] == mode]
            edges[name, mode] = group_score(cohort)
        for name, (a, b) in sq.AXES.items():
            axes[name, mode] = mixture(edges[a, mode], edges[b, mode])
            m = axes[name, mode]
            if mode == "always":
                require(abs(m["error"] - m["se_common"] - m["se_excess"]) < 1e-10, "SE mismatch")
    return (
        [{"edge": key, "rule": mode, **v} for (key, mode), v in edges.items()],
        [{"axis": key, "rule": mode, **v} for (key, mode), v in axes.items()],
        contrasts(axes),
    )
