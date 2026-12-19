"""Score nested endpoint warnings, conditioning random marginal requests on their exact bills."""

from __future__ import annotations

import argparse
import itertools
from collections import defaultdict
from decimal import Decimal
from math import prod
from pathlib import Path
from statistics import fmean
from typing import Any

import scale_guard as guard
from common import DATA, PAPER, SAMPLES, dump, read_csv, read_json, require, sha, table
from field_replay import Dataset
from integrity import references
from scale_map import CELLS
from scale_slot_data import fold, pairs, price

Row = dict[str, Any]
STUDY = PAPER / "study/scale-v1"
WITNESS = "Q980_9h_AC_Overview_Vilella__Zeiss_Gemini__5000"


def _score(e: Row, r: Row, t: int) -> Row:
    """Reconstruct one decision and its cost before scoring against the tracing.

    Args:
        e: Acquisition menu with image prices.
        r: Recorded reading, request and reporting rule.
        t: Traced foreground area in reference pixels.

    Returns:
        Initial and final errors, acquisition charges and reporting outcomes.

    Raises:
        ValueError: The decision differs from the rule applied to the stored counts.
    """

    def pair(prefix: str) -> guard.Pair:
        """Read the two grid counts at the requested stage."""
        return int(r[prefix + "256"]), int(r[prefix + "512"])

    initial = pair("initial")
    final = pair("final")
    checked = guard.decide(initial, lambda: final, r["rule"])
    require(all(str(v) == r[k] for k, v in checked.items()), "Endpoint action changed")
    bought = checked["purchased"]
    views = ["bse_low", "se_low"] if bought else ["bse_low"]
    require(
        r["views"] == ";".join(views)
        and r["ids"] == ";".join(str(e["views"][v]["file_id"]) for v in views)
        and r["fold"] == fold(e)
        and Decimal(r["paid_us"]) == price(e, "both" if bought else "low"),
        "Incorrect exposure charge",
    )
    before = 50 * abs(sum(initial) - 2 * t) / CELLS
    after = 50 * abs(sum(final) - 2 * t) / CELLS
    return {
        **r,
        **checked,
        "roi": e["roi"],
        "sem": e["sem"],
        "specimen": e["specimen"],
        "voltage": e["voltage"],
        "starter": e["standard"],
        "traced": t,
        "first_error": before,
        "error": after,
        "miss": int(after > 5),
        "fixed": int(before > 5 >= after),
        "induced": int(before <= 5 < after),
        "wrong": checked["issued"] * int(after > 5),
        "first_miss": int(before > 5),
        "silent": int(before > 5 and not bought),
        "extra": price(e, "both") - price(e, "low"),
    }


def _verify(rows: list[Row]) -> None:
    """Compare shared policies with the previously scored forced and selective readings.

    Args:
        rows: Scored outputs from one training library comparison.

    Raises:
        ValueError: A common reading differs from the original or is missing.
    """
    old = {
        (r["case"], r["policy"]): r
        for phase in ("starter", "stress")
        for r in read_csv(STUDY / ("stop-" + phase) / "fields.csv")
    }
    tests = 0
    for r in rows:
        if r["library"] != "compact" or r["terminal"] != "both" or r["rule"] == "extended":
            continue
        name = "both" if r["rule"] == "always" else r["rule"]
        for tag in ("forced", "selective"):
            q = old[r["case"], name + "_" + tag]
            require(
                (q["accepted"] == "True") == bool(r["issued"] or tag == "forced")
                and (q["purchase"] == "True") == bool(r["purchased"])
                and float(q["prediction_fraction"]) * 2 * CELLS == r["final256"] + r["final512"]
                and float(q["error_pp"]) == r["error"]
                and abs(float(q["cost_proxy"]) / CELLS - float(r["paid_us"])) < 1e-12,
                "Original policy drift",
            )
            tests += 1
    require(tests in (0, 798), "Missing original reports")


def load(source: Path) -> list[Row]:
    """Verify every action, including those withheld from the selective score."""
    seal = read_json(source / "sealed.json")
    extra = seal["extra"]

    eps = {e["identifier"]: e for e in read_json(DATA / "episodes.json")}
    records = read_csv(source / "actions.csv")
    arms = (
        [("swap5", "both"), ("swap20", "both")]
        if extra
        else [("compact", "both"), ("compact", "se")]
    )
    expected = {
        (lib, terminal, case, r) for lib, terminal in arms for case in eps for r in guard.POLICIES
    }
    require(
        len(records) == len(expected)
        and {(r["library"], r["terminal"], r["case"], r["rule"]) for r in records} == expected,
        "Incomplete schedule",
    )
    refs = references(DATA, Dataset(DATA / "starter"))
    areas = {k: int(v.sum()) for k, v in refs.items()}
    out = [_score(eps[r["case"]], r, areas[eps[r["case"]]["roi"]]) for r in records]
    _verify(out)
    return out


def _mean(rows: list[Row], k: str) -> float:
    """Average the statistic within fields first, then across fields."""
    by_roi: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_roi[r["roi"]].append(float(r[k]))
    return fmean(fmean(v) for v in by_roi.values())


def metrics(rows: list[Row]) -> Row:
    """Retain the full bill and both wrong-stop denominators even if every report is held."""
    paid = [r for r in rows if r["purchased"]]
    shown = [r for r in rows if r["issued"]]
    wrong = sum(r["wrong"] for r in rows)
    return {
        "n": len(rows),
        "fields": len({r["roi"] for r in rows}),
        "requests": len(paid),
        "hits": sum(r["first_miss"] for r in paid),
        "silent": sum(r["silent"] for r in rows),
        "rescues": sum(r["fixed"] for r in rows),
        "induced": sum(r["induced"] for r in rows),
        "misses": sum(r["miss"] for r in rows),
        "mae": _mean(rows, "error"),
        "worst": max(r["error"] for r in rows),
        "dwell": _mean(rows, "paid_us"),
        "issued": len(shown),
        "wrong": wrong,
        "coverage": len(shown) / len(rows),
        "wrong_all": wrong / len(rows),
        "wrong_issued": wrong / len(shown) if shown else None,
        "issued_mae": _mean(shown, "error") if shown else None,
    }


def uniform(rows: list[Row], always: dict[str, Row]) -> Row:
    """Fix conflict requests and enumerate equal-price additional sets inside each panel."""
    panels: dict[tuple[str, str, int], list[Row]] = defaultdict(list)
    for r in rows:
        panels[r["specimen"], r["sem"], r["voltage"]].append(r)
    counts = []
    units = []
    marginal = 0
    for group in panels.values():
        optional = [r for r in group if r["reason"] != "conflict"]
        chosen = [r for r in optional if r["purchased"]]
        bill = sum(r["extra"] for r in chosen)
        choices = [
            {r["case"] for r in comb}
            for comb in itertools.combinations(optional, len(chosen))
            if sum(r["extra"] for r in comb) == bill
        ]
        require(choices and {r["case"] for r in chosen} in choices, "Lost actual allocation")
        counts.append(len(choices))
        marginal += len(chosen)
        for r in group:
            y = always[r["case"]]
            prob = 1 if r["reason"] == "conflict" else fmean(r["case"] in c for c in choices)
            initial = r["first_error"]
            units.append(
                {
                    **r,
                    "miss": prob * y["miss"] + (1 - prob) * int(initial > 5),
                    "error": prob * y["error"] + (1 - prob) * initial,
                    "invoice": float(y["paid_us"]) - (1 - prob) * float(r["extra"]),
                }
            )
    return {
        "added": marginal,
        "ways": prod(counts),
        "panels": len(counts),
        "fixed_panels": counts.count(1),
        "uniform_misses": sum(r["miss"] for r in units),
        "uniform_error": _mean(units, "error"),
        "uniform_dwell": _mean(units, "invoice"),
    }


def populations() -> dict[str, set[str]]:
    """Remove the motivating observation, its field or all low-voltage acquisitions."""
    eps = read_json(DATA / "episodes.json")
    study = [e for e in eps if not e["standard"]]
    match = pairs(eps)
    stress = {e["identifier"] for e in study}
    require(WITNESS in stress and len(stress) == 121, "Expected motivating observation")
    return {
        "starter": {e["identifier"] for e in eps if e["standard"]},
        "stress": stress,
        "exclude_case": stress - {WITNESS},
        "exclude_roi": {
            e["identifier"] for e in study if e["roi"] != WITNESS.split("__", maxsplit=1)[0]
        },
        "exclude_5": {e["identifier"] for e in study if e["voltage"] != 5000},
        **{name: {e["identifier"] for e in study if e["specimen"] == name} for name in SAMPLES},
        "match5": {a["identifier"] for a, _ in match},
        "match20": {b["identifier"] for _, b in match},
    }


def summarize(rows: list[Row]) -> tuple[list[Row], list[Row]]:
    """Evaluate every schedule against the unchanged and exactly matched acquisition rules."""
    summaries: list[Row] = []
    effects = []
    groups = populations()
    for lib, report in sorted({(r["library"], r["terminal"]) for r in rows}):
        scoped = [r for r in rows if (r["library"], r["terminal"]) == (lib, report)]
        always = {r["case"]: r for r in scoped if r["rule"] == "always"}
        for r in scoped:
            if r["purchased"]:
                a = always[r["case"]]
                require(
                    (r["final256"], r["final512"]) == (a["final256"], a["final512"]),
                    "Inconsistent second readout",
                )
        for group, cases in groups.items():
            label = {"library": lib, "terminal": report, "panel": group}
            policies = {
                k: [r for r in scoped if r["case"] in cases and r["rule"] == k]
                for k in guard.POLICIES
            }
            results = {k: metrics(part) for k, part in policies.items()}
            summaries.extend({**label, "rule": k, **v} for k, v in results.items())
            old, new = results["conflict"], results["extended"]
            match = uniform(policies["extended"], always)
            effects.append(
                {
                    **label,
                    **match,
                    "gain": old["mae"] - new["mae"],
                    "fewer_misses": old["misses"] - new["misses"],
                    "silent_removed": old["silent"] - new["silent"],
                    "fewer_wrong": old["wrong"] - new["wrong"],
                    "versus_random": match["uniform_error"] - new["mae"],
                    "fewer_than_random": match["uniform_misses"] - new["misses"],
                }
            )
    return summaries, effects


def run(*, extra: bool, out: Path) -> None:
    """Save forced and selective comparisons together with the complete case list."""
    require(not out.exists(), "Expected new endpoint comparison directory")
    folder = guard.EXTRA if extra else guard.CONTROL
    rows = load(folder)
    summaries, changes = summarize(rows)
    out.mkdir(parents=True)
    data = {"cases": rows, "summary": summaries, "effects": changes}
    for name, part in data.items():
        table(out / (name + ".csv"), part)
    dump(
        out / "manifest.json",
        {
            "input": sha(folder / "sealed.json"),
            "tables": {k: sha(out / (k + ".csv")) for k in data},
        },
    )
    print("Verified", len(rows), "replay schedules and", len(changes), "marginal contrasts")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--extra", action="store_true")
    args = cli.parse_args()
    run(extra=args.extra, out=args.out or STUDY / ("guard-extra" if args.extra else "guard"))
