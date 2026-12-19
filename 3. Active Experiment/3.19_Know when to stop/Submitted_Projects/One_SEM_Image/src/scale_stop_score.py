"""Audit one-field escalation against both fixed exposures and exact price-matched placements."""

from __future__ import annotations

import argparse
import itertools
import math
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import fmean
from typing import Any

from common import DATA, check_files, dump, read_json, require, sha, table
from controller import LOW, SE
from field_replay import Dataset
from integrity import references
from scale_map import CELLS, TOLERANCE
from scale_replay import panels
from scale_score import allocations
from scale_stop import ACTIONS, reading
from score import flatten, stress_table, summarize

Row = dict[str, Any]


def _verify_reports(folder: Path, ledger: Path) -> tuple[list[Row], bool, list[list[Row]]]:
    """Reconstruct every choice from the sealed fixed-grid reports before assigning scores."""
    certificate = read_json(folder / "sealed.json")
    original = read_json(ledger / "sealed.json")
    require(
        certificate["bank"] == original["maps"]
        and certificate["cohort"] == original["cohort"]
        and set(certificate["outputs"]) == {"decisions.csv", "reports.json"},
        "Unsealed inputs",
    )
    check_files(folder, certificate["outputs"], {"decisions.csv", "reports.json"})
    check_files(ledger, original["outputs"], {"reports.json"})
    fixed = {
        (r["case"], r["policy"]): r for r in read_json(ledger / "reports.json") if r["seed"] == 0
    }
    standard = certificate["cohort"] == "starter"
    groups = panels(read_json(DATA / "episodes.json"), standard=standard)
    entries = {e["identifier"]: e for g in groups for e in g}
    rows = read_json(folder / "reports.json")
    require(
        len(rows) == len(entries) * len(ACTIONS)
        and {(r["case"], r["policy"]) for r in rows} == set(itertools.product(entries, ACTIONS)),
        "Incomplete policy set",
    )
    for r in rows:
        case = r["case"]
        e = entries[case]
        claim = r["policy"]
        require(all(e[k] == r[k] for k in ("specimen", "sem", "voltage", "roi")), "Case changed")
        radius = r["before"]["radius_pp"]
        buy = claim == "both" or (claim == "conflict" and radius > TOLERANCE)
        for tag, key in (("before", "low"), ("after", "both" if buy else "low")):
            a, b = (fixed[case, key + "_" + v]["prediction_fraction"] for v in ("256", "512"))
            mid, d = reading(a, b)
            require(r[tag] == {"a": a, "b": b, "midpoint": mid, "radius_pp": d}, "Wrong input")
        marker = fixed[case, ("both" if buy else "low") + "_256"]
        require(
            r["purchase"] == buy
            and r["requested"] == ([LOW, SE] if buy else [LOW])
            and all(r[k] == marker[k] for k in ("requested", "image_ids", "cost_proxy"))
            and r["prediction_fraction"] == r["after"]["midpoint"]
            and r["accepted"] == (r["after"]["radius_pp"] <= TOLERANCE),
            "Wrong purchase or decision",
        )
        r["simultaneous_us"] = max(float(e["views"][v]["dwell_s"]) * 1e6 for v in r["requested"])
    return rows, standard, groups


def score_fields(rows: list[Row], truth: dict[str, float]) -> list[Row]:
    """Score the forced report and the same purchase with selective reporting."""
    result = []
    for row in rows:
        value = truth[row["roi"]]
        start = row["before"]
        final = row["after"]
        err = 100 * abs(value - final["midpoint"])
        first = 100 * abs(value - start["midpoint"])
        ea, eb = 100 * abs(start["a"] - value), 100 * abs(start["b"] - value)
        require(abs(max(ea, eb) - (first + start["radius_pp"])) < 1e-10, "Inconsistent area bound")
        for mode in ("forced", "selective"):
            issued = mode == "forced" or row["accepted"]
            result.append(
                {
                    **{
                        k: row[k]
                        for k in (
                            "case",
                            "roi",
                            "specimen",
                            "sem",
                            "voltage",
                            "fold",
                            "purchase",
                            "cost_proxy",
                            "prediction_fraction",
                        )
                    },
                    "policy": row["policy"] + "_" + mode,
                    "requested": "+".join(row["requested"]),
                    "simultaneous_us": row["simultaneous_us"],
                    "accepted": issued,
                    "reference_fraction": value,
                    "initial_error_pp": first,
                    "error_pp": err,
                    "iou": None,
                    "initial_bad": first > TOLERANCE,
                    "bad": err > TOLERANCE,
                    "wrong": issued and err > TOLERANCE,
                    "disagreement_pp": start["radius_pp"],
                    "final_disagreement_pp": final["radius_pp"],
                    "either_initial_bad": max(ea, eb) > TOLERANCE,
                    "both_initial_bad": min(ea, eb) > TOLERANCE,
                    "conflict": start["radius_pp"] > TOLERANCE,
                }
            )
    return result


def detail(rows: list[Row]) -> Row:
    """Retain every attempted field and cost even when the policy withholds all reports."""
    issued = [r for r in rows if r["accepted"]]
    return {
        "attempts": len(rows),
        "purchases": sum(r["purchase"] for r in rows),
        "issued": len(issued),
        "withheld": len(rows) - len(issued),
        "misses_if_forced": sum(r["bad"] for r in rows),
        "misses_issued": sum(r["bad"] for r in issued),
        "worst_forced_pp": max(r["error_pp"] for r in rows),
        "worst_issued_pp": max((r["error_pp"] for r in issued), default=None),
        "misses_initial": sum(r["initial_bad"] for r in rows),
        "misses_flagged": sum(r["initial_bad"] and r["conflict"] for r in rows),
        "misses_unflagged": sum(r["initial_bad"] and not r["conflict"] for r in rows),
        "rescued": sum(r["initial_bad"] and not r["bad"] for r in rows),
        "induced": sum(not r["initial_bad"] and r["bad"] for r in rows),
        "conflicts": sum(r["conflict"] for r in rows),
        "both_wrong_unflagged": sum(r["both_initial_bad"] and not r["conflict"] for r in rows),
    }


def tabulate(rows: list[Row], *, standard: bool) -> list[Row]:
    """Give field-balanced means and trial counts explicitly."""
    values = flatten(rows, summarize(rows, TOLERANCE)) if standard else stress_table(rows)
    out = []
    for val in values:
        roi = val.get("roi", "aggregate")
        chosen = [
            r
            for r in rows
            if r["policy"] == val["policy"] and val["specimen"] in ("macro", r["specimen"])
        ]
        if roi != "aggregate":
            chosen = [r for r in chosen if r["roi"] == roi]
        out.append({**val, "dwell_us": val["cost_proxy"] / CELLS, **detail(chosen)})
    return out


def _decisions(
    book: dict[tuple[str, str], Row], panel: list[Row], choice: tuple[int, ...], mode: str
) -> list[Row]:
    """Use the precise same fallback and terminal check on each allowed placement."""
    return [
        book[e["identifier"], ("both" if i in choice else "first") + "_" + mode]
        for i, e in enumerate(panel)
    ]


def rates_for(selected: list[Row]) -> Row:
    """Average across presented specimens with the official scorer."""
    outcome = summarize([{**r, "policy": "allocation"} for r in selected], TOLERANCE)["allocation"]
    return {
        **{
            k: outcome[k]
            for k in (
                "coverage",
                "mae_pp",
                "wrong_stop_fraction_of_all",
                "wrong_stop_fraction_of_accepted",
            )
        },
        "empty_groups": sum(x["coverage"] == 0 for x in outcome["per_specimen"]),
        "wrong": sum(r["wrong"] for r in selected),
        "dwell_us": outcome["cost_proxy"] / CELLS,
        "issued": sum(r["accepted"] for r in selected),
    }


def placement_summary(actual: Row, distribution: list[Row]) -> Row:
    """Keep conditionally defined and fully defined placement averages distinct."""
    require(
        all(math.isclose(x["dwell_us"], actual["dwell_us"], abs_tol=1e-12) for x in distribution),
        "Mismatched dwell",
    )
    observed = [x["mae_pp"] for x in distribution if x["mae_pp"] is not None]
    equivalent = (
        sum(v <= actual["mae_pp"] + 1e-12 for v in observed)
        if actual["mae_pp"] is not None
        else None
    )
    return {
        "placements": len(distribution),
        "defined": len(observed),
        "as_good": equivalent,
        "empty_some": sum(r["empty_groups"] > 0 for r in distribution),
        **actual,
        **{
            "uniform_" + k: mean_if_defined([x[k] for x in distribution])
            for k in (
                "mae_pp",
                "coverage",
                "issued",
                "wrong",
                "wrong_stop_fraction_of_all",
                "wrong_stop_fraction_of_accepted",
            )
        },
    }


def mean_if_defined(values: list[float | None]) -> float | None:
    """A missing conditional risk stays undefined instead of becoming a free success."""
    return (
        fmean(v for v in values if v is not None) if all(v is not None for v in values) else None
    )


def assignments(
    rows: list[Row], groups: list[list[Row]], *, standard: bool
) -> tuple[list[Row], list[Row], list[Row]]:
    """Compare exact matching by count and decimal dwell price in each specimen panel."""
    book = {(r["case"], r["policy"]): r for r in rows}
    exposure = Counter(r["roi"] for r in rows if r["policy"] == "first_forced")
    panel_results: list[Row] = []
    overall: list[Row] = []
    outcomes: list[Row] = []
    for mode in ("forced", "selective"):
        per_field = defaultdict(list)
        alternatives = []
        for panel in groups:
            trace = [book[e["identifier"], "conflict_" + mode] for e in panel]
            buy = {i for i, r in enumerate(trace) if r["purchase"]}
            options = allocations(
                [Decimal(str(e["views"][SE]["dwell_s"])) for e in panel],
                ["schedule"] * len(panel),
                buy,
                same_kind=False,
            )
            choices = [_decisions(book, panel, choice, mode) for choice in options]
            require(
                any(
                    all(
                        all(a[k] == b[k] for k in ("case", "accepted", "cost_proxy", "error_pp"))
                        for a, b in zip(trace, plan, strict=True)
                    )
                    for plan in choices
                ),
                "Policy absent from conditional reference",
            )
            alternatives.append(choices)
            actual = rates_for(trace)
            distribution = [rates_for(opt) for opt in choices]
            for i, e in enumerate(panel):
                expectation = fmean(opt[i]["error_pp"] for opt in choices)
                per_field[e["roi"]].append((trace[i]["error_pp"], expectation))
            panel_results.append(
                {
                    "mode": mode,
                    **{k: panel[0][k] for k in ("specimen", "sem", "voltage")},
                    "purchased": "|".join(trace[i]["roi"] for i in sorted(buy)),
                    "attempts": len(panel),
                    "purchases": len(buy),
                    **placement_summary(actual, distribution),
                }
            )
        tests = [r for r in panel_results if r["mode"] == mode]
        common = {
            "mode": mode,
            "panels": len(tests),
            "variable_panels": sum(r["placements"] > 1 for r in tests),
            "purchases": sum(r["purchases"] for r in tests),
        }
        if standard:
            actual = rates_for([x for x in rows if x["policy"] == "conflict_" + mode])
            distribution = []
            for idx, plan in enumerate(itertools.product(*alternatives)):
                projected = [r for group in plan for r in group]
                rates = rates_for(projected)
                distribution.append(rates)
                outcomes.append(
                    {
                        "mode": mode,
                        "id": idx,
                        "purchased": "|".join(
                            sorted(x["case"] for x in projected if x["purchase"])
                        ),
                        **rates,
                    }
                )
            overall.append({**common, **placement_summary(actual, distribution)})
        else:
            require(
                all(len(per_field[roi]) == count for roi, count in exposure.items()),
                "Missing condition",
            )
            overall.append(
                {
                    **common,
                    **{
                        k: mean_if_defined([r[k] for r in tests])
                        for k in (
                            "coverage",
                            "mae_pp",
                            "uniform_mae_pp",
                            "uniform_coverage",
                            "dwell_us",
                            "wrong_stop_fraction_of_all",
                            "uniform_wrong_stop_fraction_of_all",
                            "wrong_stop_fraction_of_accepted",
                            "uniform_wrong_stop_fraction_of_accepted",
                        )
                    },
                    **{
                        k: sum(r[k] for r in tests)
                        for k in ("wrong", "uniform_wrong", "issued", "uniform_issued")
                    },
                    "undefined_panels": sum(r["mae_pp"] is None for r in tests),
                    "undefined_uniform_panels": sum(r["uniform_mae_pp"] is None for r in tests),
                    "forced_field_mae_pp": fmean(
                        fmean(a for a, _ in q) for q in per_field.values()
                    ),
                    "forced_field_uniform_pp": fmean(
                        fmean(b for _, b in q) for q in per_field.values()
                    ),
                }
            )
    return panel_results, overall, outcomes


def run(folder: Path, ledger: Path, out: Path) -> None:
    """Only now open target labels and calculate primary versus descriptive claims."""
    inputs, standard, groups = _verify_reports(folder, ledger)
    refs = references(DATA, Dataset(DATA / "starter"))
    rows = score_fields(inputs, {k: float(v.mean()) for k, v in refs.items()})
    stats = tabulate(rows, standard=standard)
    panels_out, matches, scenarios = assignments(rows, groups, standard=standard)
    outcome: Row = {}
    if standard:
        focus = next(r for r in matches if r["mode"] == "forced")
        first = next(
            r for r in stats if r["policy"] == "first_forced" and r["specimen"] == "macro"
        )
        passed = (
            focus["purchases"] >= 2
            and focus["placements"] > 1
            and focus["mae_pp"] < min(focus["uniform_mae_pp"], first["mae_pp"]) - 1e-12
            and focus["wrong"] <= min(focus["uniform_wrong"], first["wrong"])
        )
        outcome = {
            "purchase_test": passed,
            "informative": focus["purchases"] >= 2 and focus["placements"] > 1,
        }
    out.mkdir(exist_ok=False, parents=True)
    table(out / "fields.csv", rows)
    table(out / "metrics.csv", stats)
    table(out / "panels.csv", panels_out)
    table(out / "controls.csv", matches)
    if standard:
        table(out / "distribution.csv", scenarios)
    dump(
        out / "result.json",
        {
            "inputs": sha(folder / "sealed.json"),
            "ledger": sha(ledger / "sealed.json"),
            "outputs": {f.name: sha(f) for f in out.glob("*.csv")},
            "status": outcome,
        },
    )
    print(len(rows), "evaluated midpoint reports", outcome, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--actions", type=Path, required=True)
    cli.add_argument("--ledger", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    opts = cli.parse_args()
    run(opts.actions, opts.ledger, opts.out)
