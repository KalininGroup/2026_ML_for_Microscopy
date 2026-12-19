"""Separate acquisition changes from measurement changes in the single-grid test."""

from __future__ import annotations

import argparse
import itertools
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

import scale_guard as sg
import scale_guard_score as score
import scale_single as single
from common import DATA, PAPER, SAMPLES, dump, read_csv, read_json, require, sha, table
from field_replay import Dataset
from integrity import references
from scale_guard_score import _score

Row = dict[str, Any]
Lookup = dict[tuple[str, int, str], Row]
DEFAULT = PAPER / "study/scale-v1/single"


def read(source: Path) -> Lookup:
    """Match the two-grid branch to the original policy and both endpoints to their input masks."""
    eps = {e["identifier"]: e for e in read_json(DATA / "episodes.json")}
    obs = sg.Observations()
    issued = read_csv(source / "actions.csv")
    require(
        issued
        == [
            {k: str(v) for k, v in r.items()} for e in eps.values() for r in single.deploy(e, obs)
        ],
        "Reader or actions changed",
    )
    target = references(DATA, Dataset(DATA / "starter"))
    truth = {k: int(a.sum()) for k, a in target.items()}
    old = {
        (r["case"], r["rule"]): r
        for r in read_csv(sg.CONTROL / "actions.csv")
        if r["terminal"] == "se" and r["rule"] in single.RULES
    }
    require(len(old) == 399, "Different reference")

    out = {}
    for r in issued:
        e = eps[r["case"]]
        side = int(r["grid"])
        if side == 0:
            previous = old.pop((r["case"], r["rule"]))
            require(all(r[k] == v for k, v in previous.items()), "Two-grid record changed")
        out[r["case"], side, r["rule"]] = {
            **_score(e, r, truth[e["roi"]]),
            "grid": side,
            "passes": int(r["passes"]),
        }
    require(not old and len(out) == 1197, "Missing scored trajectory")
    return out


def split(a: float, b: float, c: float, d: float) -> tuple[float, float]:
    """Average two change orders, with a gain defined from the single grid to both.

    Inputs hold single-single, two-single, single-two, two-two errors.
    A positive first component favours the two-grid purchases.
    """
    choice = 0.5 * ((a - b) + (c - d))
    amount = 0.5 * ((a - c) + (b - d))
    require(abs(choice + amount - (a - d)) < 1e-10, "Change did not reconcile")
    return choice, amount


def pair(data: Lookup, k: str, side: int) -> Row:
    """Change either request or actual amount, using the corresponding paid alternative."""
    one = data[k, side, "extended"]
    two = data[k, 0, "extended"]
    x = one["purchased"]
    y = two["purchased"]
    group = ("neither", "two_only", "one_only", "shared")[2 * x + y]
    if group == "two_only":
        require(two["reason"] == "conflict", "Joint extreme missing on one grid")
    b = data[k, side, "always" if y else "first"]
    c = data[k, 0, "always" if x else "first"]
    row: Row = {
        "case": k,
        "roi": one["roi"],
        "side": side,
        "scope": group,
        "single_flag": one["reason"],
        "two_flag": two["reason"],
        "single_rescue": one["fixed"],
        "single_induced": one["induced"],
        "two_rescue": two["fixed"],
        "two_induced": two["induced"],
        "extra_us": float(two["paid_us"]) - float(one["paid_us"]),
    }
    for field in ("error", "miss"):
        values = [r[field] for r in (one, b, c, two)]
        order, amount = split(*values)
        row.update(
            {field + "_" + key: v for key, v in zip(("ss", "ts", "st", "tt"), values, strict=True)}
        )
        row[field + "_purchase"] = order
        row[field + "_readout"] = amount
    return row


def average(rows: list[Row], key: str) -> float:
    """Weight fields equally, retaining the actual within-field mix of settings."""
    values: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        values[r["roi"]].append(float(r[key]))
    return fmean(fmean(group) for group in values.values())


def record(rows: list[Row]) -> Row:
    """Keep denominators unweighted and report both alternative paths."""
    return {
        "n": len(rows),
        "fields": len({r["roi"] for r in rows}),
        **{
            k: sum(r[k] for r in rows)
            for k in ("single_rescue", "single_induced", "two_rescue", "two_induced")
        },
        "added_charge": average(rows, "extra_us"),
        **{k: average(rows, k) for k in rows[0] if k.startswith("error_")},
        **{k: sum(r[k] for r in rows) for k in rows[0] if k.startswith("miss_")},
    }


def panels(data: Lookup) -> tuple[list[Row], list[Row], list[Row]]:
    """Compare the predeclared support and keep unequal subsets separate."""
    cases = [
        pair(data, k, g) for k, side, r in data if not side and r == "first" for g in (256, 512)
    ]
    require(len(cases) == 266, "Wrong paired coverage")
    summary = []
    accounting = []
    groups = score.populations()
    for cohort in ("starter", "stress", "match5", "match20"):
        ids = groups[cohort]
        for sample in ("all", *SAMPLES):
            keys = sorted(
                k for k in ids if sample == "all" or data[k, 0, "first"]["specimen"] == sample
            )
            for g, r in itertools.product(single.METHODS, single.RULES):
                rows = [data[k, g, r] for k in keys]
                summary.append(
                    {
                        "cohort": cohort,
                        "specimen": sample,
                        "side": g,
                        "rule": r,
                        "mean_passes": average(rows, "passes"),
                        **score.metrics(rows),
                    }
                )
            for side in (256, 512):
                choices = [x for x in cases if x["side"] == side and x["case"] in keys]
                require(len(choices) == len(keys), "Missing pair")
                for group in ("all", "neither", "two_only", "one_only", "shared"):
                    selected = [x for x in choices if group == "all" or x["scope"] == group]
                    if selected:
                        accounting.append(
                            {
                                "cohort": cohort,
                                "specimen": sample,
                                "side": side,
                                "scope": group,
                                **record(selected),
                            }
                        )
    return summary, accounting, cases


def criterion(rows: list[Row]) -> dict[str, dict[str, bool]]:
    """Require the same initial reader to pass all four checks on both cohorts."""
    target = {
        (r["cohort"], r["side"]): r
        for r in rows
        if r["specimen"] == "all" and r["rule"] == "extended"
    }
    return {
        str(g): {
            e: all(
                target[e, g][key] <= target[e, 0][key]
                for key in ("mae", "worst", "misses", "dwell")
            )
            for e in ("starter", "stress")
        }
        for g in (256, 512)
    }


def run(source: Path, out: Path) -> None:
    """Write all exposures and crossed checks before invoking the decision rule."""
    require(not out.exists(), "Expected new destination")
    results = read(source)
    summary, effects, pairs = panels(results)
    tables = {
        "cases": list(results.values()),
        "summary": summary,
        "effects": effects,
        "pairing": pairs,
    }
    out.mkdir(parents=True)
    for name, payload in tables.items():
        table(out / (name + ".csv"), payload)
    dump(
        out / "result.json",
        {
            "inputs": sha(source / "sealed.json"),
            "criterion": criterion(summary),
            "outputs": {f.name: sha(f) for f in out.glob("*.csv")},
        },
    )
    print(len(results), "actions", len(pairs), "paired changes", criterion(summary))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=single.OUTPUT)
    cli.add_argument("--out", type=Path, default=DEFAULT)
    args = cli.parse_args()
    run(args.source, args.out)
