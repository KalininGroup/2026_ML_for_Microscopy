"""Separate acquisition from averaging, with two exact panel-matched alarm controls."""

from __future__ import annotations

import argparse
import itertools
from collections import defaultdict
from decimal import Decimal
from math import prod
from pathlib import Path
from statistics import fmean
from typing import Any

import scale_guard as sg
import scale_guard_score as score
import scale_sentinel as policy
from common import DATA, PAPER, SAMPLES, dump, read_csv, read_json, require, sha, table
from field_replay import Dataset
from integrity import references
from scale_single_score import average
from scale_slot_data import fold, price
from scale_slots import SOURCE

Row = dict[str, Any]

ROOT = PAPER / "study/scale-v1"
DEFAULT = ROOT / "sentinel"
RATE = 0.05


def sources(*, compact: bool) -> dict[tuple[str, str], Row]:
    """Take only the compulsory two-exposure rows from the presealed action logs."""
    paths = [sg.CONTROL] if compact else [sg.CONTROL, ROOT / "se-repeat"]
    rows = {}
    for folder in paths:
        csv = folder / "actions.csv"

        for r in read_csv(csv):
            if r["terminal"] == "se" and r["rule"] == "always":
                key = r["library"], r["case"]
                require(key not in rows, "Duplicate compulsory exposure")
                rows[key] = r
    return rows


def replay(e: Row, lib: str, inputs: Row, rule: str) -> Row:
    """Expose the initial and additional reading to the policy only on demand."""
    ordered = [policy.BSE, policy.SE]
    require(
        inputs["case"] == e["identifier"]
        and inputs["library"] == lib
        and inputs["fold"] == fold(e)
        and inputs["views"] == ";".join(ordered)
        and inputs["ids"] == ";".join(str(e["views"][v]["file_id"]) for v in ordered)
        and Decimal(inputs["paid_us"]) == price(e, "both")
        and inputs["purchased"] == "1",
        "Different view pair or price",
    )
    views: list[str] = []

    def visit(name: str, grid: int) -> int:
        """Replay one grid visit from the detector counts recorded for this observation."""
        if name not in views:
            require(name == ordered[len(views)] and grid == 512, "Unpaid observation")
            views.append(name)
        require(views[-1] == name, "Inconsistent detector")
        return int(inputs[("initial" if name == policy.BSE else "final") + str(grid)])

    response = policy.decide(rule, visit)
    require(len(views) == 1 + response["purchased"] and not response["blocked"], "Invoice drift")
    return {
        "library": lib,
        "case": e["identifier"],
        "fold": fold(e),
        "views": ";".join(views),
        "ids": ";".join(str(e["views"][v]["file_id"]) for v in views),
        "paid_us": str(price(e, "both" if len(views) == 2 else "low")),
        **response,
    }


def scored(r: Row, e: Row, t: int, b: int) -> Row:
    """Use the coarse prediction in a diagnostic stratum only after decisions are sealed."""

    def error(n: int) -> float:
        """Measure absolute area error in percentage points on the reference grid."""
        return 100 * abs(n - t) / policy.PIXELS

    before = error(r["initial512"])
    after = error(r["final512"])
    coarse = error(b)
    require(r["reason"] != "conflict" or max(before, coarse) > 5, "Impossible conflict")
    return {
        **r,
        "roi": e["roi"],
        "sem": e["sem"],
        "specimen": e["specimen"],
        "voltage": e["voltage"],
        "traced": t,
        "first_error": before,
        "error": after,
        "coarse_error": coarse,
        "miss": int(after > 5),
        "first_miss": int(before > 5),
        "fixed": int(before > 5 >= after),
        "induced": int(before <= 5 < after),
        "wrong": r["issued"] * int(after > 5),
        "silent": int(before > 5 and not r["purchased"]),
        "extra": price(e, "both") - price(e, "low"),
        "objective": after + RATE * float(r["paid_us"]),
    }


def options(rows: list[Row]) -> tuple[list[set[str]], list[set[str]]]:
    """Enumerate equal marginal bills and minimise total distance to an endpoint."""
    optional = [r for r in rows if r["reason"] in ("interior", "conflict")]
    selected = [r for r in optional if r["purchased"]]
    bill = sum(r["extra"] for r in selected)
    designs = [
        (
            {r["case"] for r in group},
            sum(min(r["initial512"], policy.PIXELS - r["initial512"]) for r in group),
        )
        for group in itertools.combinations(optional, len(selected))
        if sum(r["extra"] for r in group) == bill
    ]
    best = min(d for _, d in designs)
    return [s for s, _ in designs], [s for s, d in designs if d == best]


def controls(rows: list[Row], paid: dict[str, Row], base: dict[str, Row]) -> Row:
    """Average eligible placements over panels without treating them as independent samples."""
    panels: dict[tuple[str, str, int], list[Row]] = defaultdict(list)
    for r in rows:
        panels[r["specimen"], r["sem"], r["voltage"]].append(r)
    units: list[Row] = []
    sizes = []
    tied = []
    added = [r for r in rows if r["reason"] == "conflict"]
    for group in panels.values():
        uniform, extreme = options(group)
        sizes.append(len(uniform))
        tied.append(len(extreme))
        for r in group:
            case = r["case"]
            unit: Row = {"roi": r["roi"]}
            for name, choices in (("uniform", uniform), ("extreme", extreme)):
                rate = fmean(case in x for x in choices)
                unit[name + "_found"] = rate * r["first_miss"]
                for key in ("fixed", "induced"):
                    unit[name + "_" + key] = rate * paid[case][key]
                for key in ("error", "miss"):
                    unit[name + "_" + key] = rate * paid[case][key] + (1 - rate) * base[case][key]
            units.append(unit)
    return {
        "panels": len(sizes),
        "movable": sum(n > 1 for n in sizes),
        "placements": prod(sizes),
        "tied_closest": prod(tied),
        "added": len(added),
        "only_coarse": sum(r["coarse_error"] > 5 >= r["first_error"] for r in added),
        "only_fine": sum(r["first_error"] > 5 >= r["coarse_error"] for r in added),
        "both_miss": sum(min(r["first_error"], r["coarse_error"]) > 5 for r in added),
        "found": sum(r["first_miss"] for r in added),
        "fixed": sum(r["fixed"] for r in added),
        "induced": sum(r["induced"] for r in added),
        **{
            k: average(units, k) if k.endswith("_error") else sum(u[k] for u in units)
            for k in units[0]
            if k != "roi"
        },
    }


def summaries(data: list[Row], eps: list[Row]) -> tuple[list[Row], list[Row]]:
    """Compare equal-weight fields with identical support across both voltages."""
    cohorts = score.populations()
    combos = ("starter", "stress", "outside", "match5", "match20", "pairs")
    cohorts["outside"] = {e["identifier"] for e in eps if e["sem"] != SOURCE}
    cohorts["pairs"] = cohorts["match5"] | cohorts["match20"]
    require(
        [len(cohorts[k]) for k in combos] == [12, 121, 97, 29, 29, 58],
        "Different evaluation support",
    )
    records = []
    effects = []
    for lib in sorted({r["library"] for r in data}):
        choices = {
            rule: {r["case"]: r for r in data if r["library"] == lib and r["rule"] == rule}
            for rule in policy.RULES
        }
        for cohort, sample in itertools.product(combos, ("all", *SAMPLES)):
            ids = sorted(
                k
                for k in cohorts[cohort]
                if sample == "all" or choices["first"][k]["specimen"] == sample
            )
            head = {"library": lib, "cohort": cohort, "specimen": sample}
            stats = {}
            for rule, branch in choices.items():
                part = [branch[k] for k in ids]
                stats[rule] = {
                    **score.metrics(part),
                    "passes": average(part, "passes"),
                    "loss": average(part, "objective"),
                }
                records.append({**head, "rule": rule, **stats[rule]})
            a, b = stats["endpoint"], stats["sentinel"]
            effects.append(
                {
                    **head,
                    **{
                        "delta_" + k: b[k] - a[k]
                        for k in (
                            "requests",
                            "misses",
                            "mae",
                            "dwell",
                            "passes",
                            "loss",
                            "issued",
                            "wrong",
                        )
                    },
                    **controls(
                        [choices["sentinel"][k] for k in ids],
                        choices["always"],
                        choices["endpoint"],
                    ),
                }
            )
    return records, effects


def criterion(rows: list[Row]) -> dict[str, bool]:
    """A win must survive the price and make neither voltage's raw miss count worse."""
    base = {(r["library"], r["cohort"]): r for r in rows if r["specimen"] == "all"}
    return {
        lib: r["delta_loss"] < 0
        and r["delta_misses"] < 0
        and all(base[lib, k]["delta_misses"] <= 0 for k in ("match5", "match20"))
        for (lib, cohort), r in base.items()
        if cohort == "pairs"
    }


def run(out: Path, *, compact: bool = False) -> None:
    """Seal the exposure ledger before reading references or constructing the two controls."""
    require(not out.exists(), "Input drift or reused output")

    eps = read_json(DATA / "episodes.json")
    inputs = sources(compact=compact)
    libs = sg.LIBRARIES[:1] if compact else sg.LIBRARIES
    events = {e["identifier"]: e for e in eps}
    require(set(inputs) == set(itertools.product(libs, events)), "Missing episode or library")
    actions = [
        replay(events[k], lib, r, rule) for (lib, k), r in inputs.items() for rule in policy.RULES
    ]
    out.mkdir(parents=True)
    table(out / "actions.csv", actions)
    dump(
        out / "sealed.json",
        {
            "inputs": [sha(sg.CONTROL / "actions.csv")]
            + ([] if compact else [sha(ROOT / "se-repeat/actions.csv")]),
            "actions": sha(out / "actions.csv"),
        },
    )
    refs = references(DATA, Dataset(DATA / "starter"))
    truth = {k: int(a.sum()) for k, a in refs.items()}
    cases = [
        scored(
            r,
            events[r["case"]],
            truth[events[r["case"]]["roi"]],
            int(inputs[r["library"], r["case"]]["initial256"]),
        )
        for r in actions
    ]
    original = {
        (r["case"], r["rule"]): r
        for r in read_csv(ROOT / "single/cases.csv")
        if r["grid"] == "512"
    }
    for r in cases:
        if r["library"] == "compact" and r["rule"] != "sentinel":
            old = original[r["case"], "extended" if r["rule"] == "endpoint" else r["rule"]]
            require(
                all(
                    str(r[k]) == old[k]
                    for k in ("final512", "paid_us", "purchased", "error", "miss", "passes")
                ),
                "Fixed reader changed",
            )
            require(
                r["rule"] != "endpoint" or int(old["issued"]) == r["issued"], "Changed abstention"
            )
    summary, effects = summaries(cases, eps)
    for r in effects:
        require(
            r["added"] == r["delta_requests"] == r["only_coarse"] + r["only_fine"] + r["both_miss"]
            and r["induced"] - r["fixed"] == r["delta_misses"],
            "Incremental accounting failed",
        )
    test = criterion(effects)
    for k, data in (("cases", cases), ("summary", summary), ("effects", effects)):
        table(out / (k + ".csv"), data)
    dump(
        out / "result.json",
        {
            "criterion": test,
            "portable": None if compact else test["swap5"] and test["swap20"],
            "files": {f.name: sha(f) for f in out.iterdir()},
        },
    )
    print(len(actions), "replays", len(summary), "summaries", test)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=DEFAULT)
    cli.add_argument("--compact", action="store_true")
    args = cli.parse_args()
    require(not args.compact or args.out != DEFAULT, "Use a separate destination for compact only")
    run(args.out, compact=args.compact)
