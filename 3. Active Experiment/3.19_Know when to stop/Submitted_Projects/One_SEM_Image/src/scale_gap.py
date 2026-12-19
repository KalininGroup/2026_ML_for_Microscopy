"""Relate undetected midpoint errors to the attainable range of two fixed measurements."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from common import PAPER, dump, read_csv, require, sha, table

TOLERANCES = (1, 2, 3, 4, 5, 6, 7.5, 10)
N = 1024**2
Row = dict[str, Any]


def intervals(q: float, a: float, b: float) -> dict[str, float]:
    """Compute widths in percentage points, including a half-integral midpoint."""
    require(all(0 <= x <= 100 for x in (q, a, b)), "Invalid percentage")
    e = abs((a + b) / 2 - q)
    r = abs(a - b) / 2
    distance = max(0.0, min(a, b) - q, q - max(a, b))
    require(abs(max(e - r, 0) - distance) < 1e-10, "Inconsistent interval")
    return {
        "error": e,
        "radius": r,
        "silent": distance,
        "warn_pass": max(r - e, 0.0),
        "warn_miss": min(e, r),
    }


def act(v: Row, t: float) -> Row:
    """Reprice a hypothetical tolerance using the two unconditional action records."""
    require(0 <= t <= 100, "Invalid tolerance")
    buy = v["first_radius"] > t
    issued = (v["both_radius"] if buy else v["first_radius"]) <= t
    before = v["first_error"] > t
    err = v["both_error"] if buy else v["first_error"]
    bad = err > t
    return {
        "triggers": buy,
        "initial": before,
        "targeted": before and buy,
        "silent_misses": before and not buy,
        "silent_unmixable": v["first_silent"] > t and not buy,
        "outside": buy and v["first_silent"] > 0,
        "rescued": before and not bad,
        "induced": bad and not before,
        "final": bad,
        "issued": issued,
        "wrong": bad and issued,
        "forced_error": err,
        "dwell": v["both_us"] if buy else v["first_us"],
    }


def _rows(cohort: str) -> tuple[list[Row], dict[str, str]]:
    """Join paid decisions to the tracing and recover the original five-point result.

    Args:
        cohort: Starter fields or the additional acquisition settings.

    Returns:
        One set of counts per observation and the input table identifiers.

    Raises:
        ValueError: An action, cost or score differs from the five-point replay.
    """
    path = PAPER / "runs/scale-v1" / ("actions-" + cohort)
    scoring = PAPER / "study/scale-v1" / ("stop-" + cohort)
    names = [path / "decisions.csv", scoring / "fields.csv"]
    decisions = read_csv(path / "decisions.csv")
    sealed = read_csv(scoring / "fields.csv")
    truth = {r["case"]: r for r in sealed if r["policy"] == "conflict_selective"}
    orders = {(r["case"], r["policy"]): r for r in decisions}
    require(
        len(orders) == len(decisions) == 3 * len(truth)
        and len(truth) == (12 if cohort == "starter" else 121),
        "Incomplete cases",
    )
    result = []
    for case, r in sorted(truth.items()):
        q = float(r["reference_fraction"]) * 100
        out: Row = {"cohort": cohort, "case": case, "roi": r["roi"], "reference_pp": q}
        values: list[float] = []
        for pol in ("first", "both"):
            data = orders[case, pol]
            require(
                data["roi"] == r["roi"]
                and data["views"] == ("bse_low" if pol == "first" else "bse_low+se_low"),
                "Mismatched policy",
            )
            a = float(data["final_a"]) * 100
            b = float(data["final_b"]) * 100
            values.extend((a, b))
            metrics = intervals(q, a, b)
            require(metrics["radius"] == float(data["final_radius_pp"]), "Incorrect radius")
            out.update({pol + "_" + k: x for k, x in metrics.items()})
            out[pol + "_us"] = float(data["cost_proxy"]) / N
        out["all_distance"] = max(0.0, min(values) - q, q - max(values))
        check = act(out, 5)
        for actual, recorded in [
            ("triggers", "purchase"),
            ("issued", "accepted"),
            ("wrong", "wrong"),
            ("initial", "initial_bad"),
            ("final", "bad"),
        ]:
            require(str(check[actual]) == r[recorded], "Five-point action drift")
        require(
            check["forced_error"] == float(r["error_pp"])
            and check["dwell"] * N == float(r["cost_proxy"]),
            "Five-point score drift",
        )
        result.append(out)
    return result, {f.relative_to(PAPER).as_posix(): sha(f) for f in names}


def average(rows: list[Row], metric: str) -> float:
    """Weight each tracing equally and settings equally within the tracing."""
    counts = Counter(r["roi"] for r in rows)
    return sum(r[metric] / counts[r["roi"]] for r in rows) / len(counts)


def summary(rows: list[Row], cohort: str, t: float) -> Row:
    """Count events by observation and compute field-balanced price and forced error."""
    reports = [{"roi": r["roi"], **act(r, t)} for r in rows]
    metrics = {k: sum(r[k] for r in reports) for k, v in reports[0].items() if isinstance(v, bool)}
    require(
        metrics["initial"] == metrics["silent_misses"] + metrics["targeted"]
        and metrics["final"] == metrics["initial"] - metrics["rescued"] + metrics["induced"],
        "Inconsistent events",
    )
    return {
        "cohort": cohort,
        "tolerance": t,
        "cases": len(rows),
        **metrics,
        "dwell_us": average(reports, "dwell"),
        "forced_mae_pp": average(reports, "forced_error"),
    }


def account(rows: list[Row], cohort: str) -> list[Row]:
    """Give field-equal contributions and the raw number beyond each attainable interval."""
    results = []
    for label in ("all", *sorted({v["roi"] for v in rows})):
        selected = rows if label == "all" else [r for r in rows if r["roi"] == label]
        for pol in ("first", "both"):
            widths = {
                k: average(selected, pol + "_" + k)
                for k in ("error", "radius", "silent", "warn_pass", "warn_miss")
            }
            require(
                abs(widths["error"] - widths["silent"] - widths["warn_miss"]) < 1e-10
                and abs(widths["radius"] - widths["warn_pass"] - widths["warn_miss"]) < 1e-10,
                "Accounting error",
            )
            results.append(
                {
                    "cohort": cohort,
                    "roi": label,
                    "policy": pol,
                    "n": len(selected),
                    **widths,
                    "outside_interval": sum(r[pol + "_silent"] > 0 for r in selected),
                    "beyond_five": sum(r[pol + "_silent"] > 5 for r in selected),
                    "all_four_lower_pp": average(selected, "all_distance"),
                    "all_four_beyond_five": sum(r["all_distance"] > 5 for r in selected),
                }
            )
    return results


def run(out: Path) -> None:
    """Archive deterministic comparisons and the evidence required to reproduce them."""
    pins: dict[str, str] = {}
    cases = []
    totals = []
    sweep: list[Row] = []
    for cohort in ("starter", "stress"):
        rows, inputs = _rows(cohort)
        pins.update(inputs)
        cases.extend(rows)
        totals.extend(account(rows, cohort))
        sweep.extend(summary(rows, cohort, t) for t in TOLERANCES)
    out.mkdir(parents=True, exist_ok=False)
    table(out / "observations.csv", cases)
    table(out / "widths.csv", totals)
    table(out / "tolerances.csv", sweep)
    dump(
        out / "manifest.json",
        {"inputs": pins, "outputs": {f.name: sha(f) for f in out.glob("*.csv")}},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    run(cli.parse_args().out)
