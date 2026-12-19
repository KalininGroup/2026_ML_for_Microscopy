"""Test the prescribed SE-only readout under both replacements of the long BSE training view."""

from __future__ import annotations

import argparse
import itertools
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

import scale_guard as guard
import scale_guard_score as score
import scale_se_bank as bank
import scale_slot_data as sd
import scale_slots as sl
from common import DATA, PAPER, SAMPLES, dump, read_json, require, sha, table
from field_replay import Dataset
from integrity import references
from scale_guard_score import _score
from scale_map import CELLS
from scale_square import Ledger

Row = dict[str, Any]
TARGET = PAPER / "study/scale-v1/se-repeat"
TERMS = ("bse", "se", "both")


def dispatch(
    e: Row, first: guard.Pair, lib: str, rule: str, acquired: dict[tuple[str, int, str], int]
) -> Row:
    """Allow a new donor readout only after committing to and paying for both views."""
    views = ["bse_low"]

    def buy() -> guard.Pair:
        """Return the additional SE counts only after requesting the image."""
        require(len(views) == 1, "Repeated short SE request")
        views.append("se_low")
        return (acquired[lib, 256, e["identifier"]], acquired[lib, 512, e["identifier"]])

    decision = guard.decide(first, buy, rule)
    return {
        "library": lib,
        "case": e["identifier"],
        "terminal": "se",
        "fold": sd.fold(e),
        "views": ";".join(views),
        "ids": ";".join(str(e["views"][v]["file_id"]) for v in views),
        "paid_us": str(sd.price(e, "both" if len(views) == 2 else "low")),
        **{k: str(v) for k, v in decision.items()},
    }


def play(events: list[Row], root: Path) -> list[Row]:
    """Visit all complete episodes with an identical first observation for each rule."""
    values = bank.counts(root, events)
    first = Ledger(bank.PRED)
    actions: list[Row] = []
    for e, lib in itertools.product(events, sl.POOLS):
        pair = first.count(e, (lib, 256), "low"), first.count(e, (lib, 512), "low")
        actions.extend(dispatch(e, pair, lib, rule, values) for rule in guard.POLICIES)
    require(len(actions) == 1064, "Missing library report")
    return actions


def _mean(part: list[Row], key: str) -> float:
    """Take the mean over tracings after averaging repeat acquisitions."""
    by_field: dict[str, list[float]] = defaultdict(list)
    for r in part:
        by_field[r["roi"]].append(r[key])
    return fmean(fmean(v) for v in by_field.values())


def percentage(observation: Row, stage: str, grid: int) -> float:
    """A two-grid midpoint retains the same native area denominator."""
    if grid == 0:
        return 50 * (observation[stage + "256"] + observation[stage + "512"]) / CELLS
    return 100 * observation[stage + str(grid)] / CELLS


def compare(first: Row, second: Row, grid: int) -> Row:
    """Separate estimation from purchasing by comparing all three terminal measurements."""
    require(
        first["terminal"] == "both"
        and second["terminal"] == "se"
        and all(
            first[k] == second[k]
            for k in (
                "case",
                "library",
                "initial256",
                "initial512",
                "paid_us",
                "ids",
                "rule",
                "traced",
            )
        )
        and first["rule"] == "always",
        "Incomparable measurements",
    )
    meta = {
        k: first[k] for k in ("case", "library", "roi", "specimen", "sem", "voltage", "paid_us")
    }
    t = 100 * first["traced"] / CELLS
    row = {
        **meta,
        "grid": grid,
        "truth": t,
        "initial_flag": first["reason"],
        "se_final_flag": second["final_reason"],
        "both_final_flag": first["final_reason"],
    }
    for name, value, stage in (
        ("bse", first, "initial"),
        ("se", second, "final"),
        ("both", first, "final"),
    ):
        amount = percentage(value, stage, grid)
        err = abs(amount - t)
        row[name + "_pp"] = amount
        row[name + "_err"] = err
        row[name + "_bad"] = int(err > 5)
    for k in ("se", "both"):
        row[k + "_rescues"] = int(row["bse_bad"] and not row[k + "_bad"])
        row[k + "_harms"] = int(not row["bse_bad"] and row[k + "_bad"])
    row["unique_se"] = row["se_rescues"] * row["both_bad"]
    row["unique_both"] = row["both_rescues"] * row["se_bad"]
    return row


def joined(rows: list[Row]) -> list[Row]:
    """Pair always-purchased controls before consulting any warning flags."""
    all_paid = {(r["library"], r["case"], r["terminal"]): r for r in rows if r["rule"] == "always"}
    require(len(all_paid) == 798, "Incomplete paid reports")
    out = [
        compare(first, all_paid[lib, case, "se"], g)
        for (lib, case, k), first in all_paid.items()
        if k == "both"
        for g in (0, 256, 512)
    ]
    require(len(out) == 1197, "Missing comparison")
    return out


def subsets(rows: list[Row], events: list[Row]) -> dict[str, set[str]]:
    """Keep the original four, fifteen and nineteen acquisition IDs immutable."""
    group = score.populations()
    base = [r for r in rows if r["library"] == "compact" and r["grid"] == 0]
    group["four"] = {r["case"] for r in base if r["initial_flag"] in ("empty", "full")}
    group["fifteen"] = {r["case"] for r in base if r["initial_flag"] == "conflict"}
    group["nineteen"] = group["four"] | group["fifteen"]
    group["outside"] = {e["identifier"] for e in events if e["sem"] != sl.SOURCE}
    require(
        [len(group[k]) for k in ("four", "fifteen", "nineteen", "outside")] == [4, 15, 19, 97],
        "Unexpected target membership",
    )
    keep = ("starter", "stress", "four", "fifteen", "nineteen", "outside", "match5", "match20")
    return {k: group[k] for k in keep}


def aggregate(rows: list[Row], groups: dict[str, set[str]]) -> list[Row]:
    """Average available conditions inside fields and count misses without weighting."""
    out = []
    for (name, subset), lib, g in itertools.product(
        groups.items(), guard.LIBRARIES, (0, 256, 512)
    ):
        selected = [
            r for r in rows if r["case"] in subset and r["library"] == lib and r["grid"] == g
        ]
        require(len(selected) == len(subset), "Field pairing lost")
        for sample in ("all", *SAMPLES):
            part = [r for r in selected if sample == "all" or r["specimen"] == sample]
            if not part:
                continue
            row: Row = {
                "group": name,
                "library": lib,
                "grid": g,
                "specimen": sample,
                "n": len(part),
                "fields": len({r["roi"] for r in part}),
                "conflicts": sum(r["initial_flag"] == "conflict" for r in part),
                "guarded": sum(r["initial_flag"] != "interior" for r in part),
            }
            for k in TERMS:
                row[k + "_mae"] = _mean(part, k + "_err")
            for key in (
                "bse_bad",
                "se_bad",
                "both_bad",
                "se_rescues",
                "se_harms",
                "both_rescues",
                "both_harms",
                "unique_se",
                "unique_both",
            ):
                row[key] = sum(r[key] for r in part)
            out.append(row)
    return out


def run(root: Path, out: Path) -> None:
    """Reconstruct the numerical control, observed guard and fixed-witness comparisons."""
    require(not out.exists(), "Manifest drift")
    episodes = read_json(DATA / "episodes.json")
    actions = play(episodes, root)
    out.mkdir(parents=True)
    table(out / "actions.csv", actions)
    refs = references(DATA, Dataset(DATA / "starter"))
    cases = {e["identifier"]: e for e in episodes}
    truths = {k: int(a.sum()) for k, a in refs.items()}
    new = [_score(cases[a["case"]], a, truths[cases[a["case"]]["roi"]]) for a in actions]
    original = score.load(guard.CONTROL)
    altered = score.load(guard.EXTRA)
    summaries, changes = score.summarize(new)
    reports = joined(original + altered + new)
    groups = subsets(reports, episodes)
    output = {
        "cases": new,
        "summary": summaries,
        "effects": changes,
        "readings": reports,
        "comparisons": aggregate(reports, groups),
        "four": [r for r in reports if r["grid"] == 0 and r["case"] in groups["four"]],
    }
    for name, data in output.items():
        table(out / (name + ".csv"), data)
    dump(
        out / "manifest.json",
        {
            "inputs": [sha(p / "sealed.json") for p in (root, guard.EXTRA, guard.CONTROL)],
            "tables": {name: sha(out / (name + ".csv")) for name in ("actions", *output)},
        },
    )
    print("Verified", len(reports), "terminal comparisons and", len(new), "exposure schedules")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=TARGET)
    cli.add_argument("--source", type=Path, default=bank.OUTPUT)
    args = cli.parse_args()
    run(args.source, args.out)
