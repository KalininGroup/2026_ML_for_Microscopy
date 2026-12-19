"""Score immutable transfer choices against the paid 512 reports and matched placements."""

from __future__ import annotations

import argparse
import itertools
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import fmean
from typing import Any

from common import DATA, PAPER, SAMPLES, dump, read_csv, read_json, require, sha, table
from scale_forecast import PRICE, ROUTES
from scale_map import CELLS
from scale_transfer import RUN

Row = dict[str, Any]
Lookup = dict[tuple[str, str], Row]
STUDY = PAPER / "study/scale-v1"
REPORTS = {"low_512": "low", "both_512": "both", "long_512": "long"}
METRICS = ("loss", "miss", "error", "invoice", "iou")
INDEX = ("design", "population", "rule")


def exact_dwell(e: Row, option: str) -> Fraction:
    """Add exact individual prices before any binary floating-point operations."""
    return sum((Fraction(str(e["views"][v]["dwell_s"])) for v in ROUTES[option]), Fraction())


def reports() -> Lookup:
    """Load only pre-existing 512 hard-mask options, verified against sealed exports."""
    episode = {e["identifier"]: e for e in read_json(DATA / "episodes.json")}
    lookup = {}
    for cohort, size in (("starter", 12), ("stress", 121)):
        folder = STUDY / cohort

        records = [
            r
            for r in read_csv(folder / "fields.csv")
            if r["policy"] in REPORTS and r["seed"] == "0"
        ]
        require(
            len({(r["case"], r["policy"]) for r in records}) == len(records) == size * 3
            and len({r["case"] for r in records}) == size,
            "Missing options",
        )
        for r in records:
            option = REPORTS[r["policy"]]
            require(
                r["accepted"] == "True"
                and r["requested"] == ";".join(ROUTES[option])
                and (r["miss"] == "True") == (float(r["error_pp"]) > 5),
                "Invalid issued mask",
            )
            charge = exact_dwell(episode[r["case"]], option)
            require(
                abs(float(charge) * 1e6 * CELLS - float(r["cost_proxy"])) < 1e-7, "Changed price"
            )
            lookup[r["case"], option] = {**r, "exact": charge}
    return lookup


def readings(actual: Row) -> Row:
    """Distinguish percentage-point error from its dwell-priced loss."""
    expense = float(actual["cost_proxy"]) / CELLS
    err = float(actual["error_pp"])
    return {
        "loss": err + PRICE * expense,
        "miss": int(err > 5),
        "error": err,
        "invoice": expense,
        "iou": float(actual["iou"]),
    }


def priced_placements(rows: list[Row], lookup: Lookup) -> list[tuple[str, ...]]:
    """Preserve purchase counts and the exact sum of registered bills in each panel."""
    options = tuple(r["option"] for r in rows)
    costs = {(i, k): lookup[r["case"], k]["exact"] for i, r in enumerate(rows) for k in ROUTES}

    def bill(p: tuple[str, ...]) -> Fraction:
        """Compute the exact charge for an assignment of acquisition schedules."""
        return sum((costs[i, k] for i, k in enumerate(p)), Fraction())

    target = bill(options)
    matches = [p for p in sorted(set(itertools.permutations(options))) if bill(p) == target]
    require(options in matches, "Missing actual placement")
    return matches


def attach(group: list[Row], lookup: Lookup) -> list[Row]:
    """Compute each case's expected error over all equal-bill reassignments."""
    placements = priced_placements(group, lookup)
    fields = []
    for i, r in enumerate(group):
        actual = lookup[r["case"], r["option"]]
        base = readings(actual)
        random = [readings(lookup[r["case"], p[i]]) for p in placements]
        require(
            actual["specimen"] == r["specimen"]
            and actual["roi"] == r["roi"]
            and actual["sem"] == r["sem"]
            and actual["voltage"] == r["voltage"]
            and r["specimen"] not in {SAMPLES[int(x)] for x in r["fold"]}
            and r["requested"] == actual["requested"]
            and abs(float(r["invoice_us"]) - base["invoice"]) < 1e-10,
            "Foreign reading or invoice",
        )
        fields.append(
            {
                **{
                    k: r[k]
                    for k in (
                        *INDEX,
                        "fold",
                        "specimen",
                        "sem",
                        "voltage",
                        "case",
                        "roi",
                        "option",
                    )
                },
                "placement_count": len(placements),
                "image_ids": actual["image_ids"],
                "mask": actual["mask"],
                **base,
                **{f"uniform_{k}": fmean(v[k] for v in random) for k in METRICS},
            }
        )
    return fields


def partition(rows: list[Row], keys: tuple[str, ...]) -> list[list[Row]]:
    """Return each observed unit once in a stable order."""
    groups: dict[tuple[str, ...], list[Row]] = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return [groups[g] for g in sorted(groups)]


def compare(orders: list[Row], lookup: Lookup) -> list[Row]:
    """Compete on identical fields against every fixed policy, including all paid options."""
    scheduled = []
    for r in orders:
        populations = [r["set"]]
        if r["set"] == "stress" and r["design"] == "panel" and r["panel_size"] == "4":
            populations.append("complete")
        for cohort in populations:
            scheduled.append({**r, "population": cohort})
            if r["rule"] != "pooled":
                continue
            for option in ROUTES:
                v = lookup[r["case"], option]
                scheduled.append(
                    {
                        **r,
                        "population": cohort,
                        "rule": option,
                        "option": option,
                        "requested": v["requested"],
                        "invoice_us": float(v["cost_proxy"]) / CELLS,
                    }
                )
    result = []
    for members in partition(scheduled, (*INDEX, "specimen", "sem", "voltage")):
        require(
            1 <= len(members) <= 4 and len({x["case"] for x in members}) == len(members),
            "Panel membership",
        )
        result.extend(attach(members, lookup))
    return result


def summarise(rows: list[Row], specimen: str) -> Row:
    """Weight settings equally for the panel test and fields equally for one-image decisions."""
    axes = ("specimen", "sem", "voltage") if rows[0]["design"] == "panel" else ("specimen", "roi")
    blocks = partition(rows, axes)
    panels = partition(rows, ("specimen", "sem", "voltage"))
    buys = Counter(r["option"] for r in rows)

    def score(key: str) -> float:
        """Average the score over repeated observations before combining fields."""
        return fmean(fmean(a[key] for a in g) for g in blocks)

    return {
        **{k: rows[0][k] for k in INDEX},
        "specimen": specimen,
        "n": len(rows),
        "panels": len(panels),
        "units": len(blocks),
        "variable": sum(g[0]["placement_count"] > 1 for g in panels),
        **{act: buys[act] for act in ROUTES},
        "wrong": sum(r["miss"] for r in rows),
        "uniform_wrong": math.fsum(r["uniform_miss"] for r in rows),
        **{key: score(key) for k in METRICS for key in (k, "uniform_" + k)},
    }


def score(orders: Path, out: Path) -> None:
    """Seal the declared primary comparison, the restricted subset and all exceptions."""
    raw = read_csv(orders / "orders.csv")
    require(
        len(raw) == 627 and len({(r["design"], r["rule"], r["case"]) for r in raw}) == 627,
        "Missing decisions",
    )
    rows = compare(raw, reports())
    summaries = []
    panels: list[Row] = []
    sizes = {
        ("individual", "stress"): 121,
        ("individual", "starter"): 12,
        ("panel", "starter"): 12,
        ("panel", "stress"): 102,
        ("panel", "complete"): 36,
    }
    for group in partition(rows, INDEX):
        require(
            len(group) == sizes[group[0]["design"], group[0]["population"]], "Incorrect support"
        )
        summaries.append(summarise(group, "macro"))
        summaries.extend(summarise(g, g[0]["specimen"]) for g in partition(group, ("specimen",)))
        panels.extend(
            {**summarise(g, g[0]["specimen"]), "sem": g[0]["sem"], "voltage": g[0]["voltage"]}
            for g in partition(group, ("specimen", "sem", "voltage"))
        )
    require(len(summaries) == 108, "Missing control")
    contrasts = []
    for group in partition(summaries, ("design", "population", "specimen")):
        by = {r["rule"]: r for r in group}
        for rule in ["setting"] if group[0]["design"] == "panel" else ["nearest", "starter"]:
            a = by[rule]
            for control in ("pooled", "low", "both", "long"):
                b = by[control]
                contrasts.append(
                    {
                        **{k: a[k] for k in (*INDEX, "specimen")},
                        "versus": control,
                        "loss_gain": b["loss"] - a["loss"],
                        "error_gain": b["error"] - a["error"],
                        "net_rescues": b["wrong"] - a["wrong"],
                        "extra_us": a["invoice"] - b["invoice"],
                        "criterion": a["loss"] < b["loss"] and a["wrong"] <= b["wrong"],
                    }
                )
    primary = next(
        row
        for row in contrasts
        if row["rule"] == "setting"
        and row["versus"] == "pooled"
        and row["specimen"] == "macro"
        and row["population"] == "stress"
    )
    out.mkdir(parents=True)
    for name, data in (
        ("fields", rows),
        ("summary", summaries),
        ("panels", panels),
        ("contrasts", contrasts),
    ):
        table(out / f"{name}.csv", data)
    dump(
        out / "result.json",
        {
            "primary": primary,
            "input": sha(orders / "sealed.json"),
            "outputs": {f.name: sha(f) for f in out.iterdir()},
        },
    )
    print("Setting versus pooled", primary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--orders", type=Path, default=RUN / "transfer")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    score(args.orders, args.out)
