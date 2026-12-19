"""Audit uncertainty, refusal, and the placement of second exposures on recorded fields."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from common import PAPER, SAMPLES, read_csv, read_json, require, samples, table
from scale_calibration import CFG, ROOT, error_summary
from scale_map import restore
from scale_prices import compare, summaries
from scale_slot_data import fold
from stop import reason

TUTORIAL = PAPER / "study/tutorial"
MAIN = float(CFG["tolerance_pp"])
Row = dict[str, Any]


def alarm(fine: float, coarse: float, policy: str, tolerance: float) -> str:
    """Apply the original extreme-area and disagreement tests together or separately."""
    if policy != "gap" and min(fine, 100 - fine) <= tolerance:
        return "extreme"
    if policy != "endpoint" and abs(fine - coarse) > 2 * tolerance:
        return "disagreement"
    return "no alarm"


def select(
    policy: str, first: float, coarse: float, calibration: Row, voltage: str, tolerance: float
) -> tuple[str, str, bool]:
    """Choose whether to pay using only the first image, settings and fitted rules.

    Args:
        policy: Fixed schedule, grid check, or reciprocal training rule.
        first: Percentage from short BSE at 512.
        coarse: Percentage from the same observation at 256.
        calibration: Training-only rules at the requested setting.
        voltage: Selected reader under the original voltage-only calibration.
        tolerance: Error tolerance applied to the two grid checks.

    Returns:
        Reason, potential second reader, and purchase indicator.
    """
    if policy in ("trained", "setting", "trained-gap", "setting-gap"):
        rule = calibration["gap" if policy.endswith("-gap") else "range"]
        why = reason(first, coarse, rule)
        return why, rule["paid"], why != "no alarm"
    if policy in ("alert", "frozen", "endpoint", "gap"):
        why = alarm(first, coarse, policy, MAIN if policy == "frozen" else tolerance)
        return why, "se", why != "no alarm"
    if policy == "voltage":
        return "voltage", voltage if voltage != "low" else "se", voltage != "low"
    require(policy in ("low", "se", "both", "long"), "Unknown reader")
    return "fixed", policy if policy != "low" else "se", policy != "low"


def decisions(episodes: list[Row], fitted: Row) -> list[Row]:
    """Record initial decisions before reading the other views or target masks.

    Args:
        episodes: Observation identifiers, training folds and available views.
        fitted: Per-fold thresholds and detector choices from reciprocal predictions.

    Returns:
        One request and reader choice per observation, policy and tolerance.
    """
    lookups = read_csv(PAPER / "study/scale-v1/weight-lookup/lookup.csv")
    weights = {int(v): k for k, v in CFG["readers"].items()}
    reader = {
        (r["fold"], r["sem"], int(r["voltage"])): weights[int(r["se_weight"])]
        for r in lookups
        if r["requested"] == "voltage" and r["family"] == "three"
    }
    out = []
    with np.load(TUTORIAL / "fields.npz") as masks:
        for e in episodes:
            key = e["identifier"]
            x, y = (100 * float(masks[f"{key}__low_{s}"].mean()) for s in (512, 256))
            f = fold(e)
            setting = f"{e['sem']}/{e['voltage']}"
            voltage = reader[f, e["sem"], e["voltage"]]
            for t in [MAIN, *CFG["tighter_pp"]] if e["standard"] else [MAIN]:
                names = ["low", "long", "se", "both", "alert", "endpoint", "gap"]
                if t == MAIN:
                    names += ["trained", "trained-gap", "setting", "setting-gap", "voltage"]
                else:
                    names.append("frozen")
                for name in names:
                    data = fitted[f]
                    model = (
                        data["settings"][setting]
                        if name.startswith("setting")
                        else data["starter"]
                    )
                    why, extra, buy = select(name, x, y, model, voltage, t)
                    view = "bse_high" if extra == "long" else "se_low"
                    start = e["views"]["bse_low"]
                    second = e["views"][view]
                    out.append(
                        {
                            "case": key,
                            "roi": e["roi"],
                            "specimen": e["specimen"],
                            "sem": e["sem"],
                            "voltage": e["voltage"],
                            "fold": f,
                            "cohort": "starter" if e["standard"] else "additional",
                            "policy": name,
                            "tolerance": t,
                            "fine_pct": x,
                            "coarse_pct": y,
                            "reason": why,
                            "buy": buy,
                            "second": extra,
                            "reader": extra if buy else "low",
                            "first_id": start["file_id"],
                            "paid_id": second["file_id"] if buy else None,
                            "initial_us": float(start["dwell_s"]) * 1e6,
                            "extra_us": float(second["dwell_s"]) * 1e6,
                        }
                    )
    return out


def measure(episodes: list[Row]) -> dict[str, Row]:
    """Score the fixed masks separately for the purchase and randomisation comparisons."""
    result = {}
    with np.load(TUTORIAL / "fields.npz") as masks:
        for e in episodes:
            key = e["identifier"]
            target = masks["tracing__" + e["roi"]]
            values: Row = {"truth": 100 * float(target.mean())}
            for name in ("low", "se", "long", "both"):
                mask = restore(masks[f"{key}__{name}_512"])
                values[name] = 100 * float(mask.mean())
                values[name + "_iou"] = float((mask & target).sum() / (mask | target).sum())
            values["coarse_se"] = 100 * float(masks[key + "__se_256"].mean())
            result[key] = values
    return result


def outcomes(actions: list[Row], readings: dict[str, Row], rules: Row) -> list[Row]:
    """Record both alternatives for inference-free comparisons at matched cost.

    Args:
        actions: Purchase decisions made before opening reference masks.
        readings: Fixed scores for all acquisition schedules.
        rules: Training-only error summaries.

    Returns:
        Scores under each policy and each alternative rejection rule.
    """
    records = []
    for r in actions:
        m = readings[r["case"]]
        name = r["policy"]
        paid = r["second"]
        actual = r["reader"]
        tolerance = r["tolerance"]
        threshold = MAIN if name == "frozen" else tolerance
        data = rules[r["fold"]]
        match = data["settings"][f"{r['sem']}/{r['voltage']}"]
        base = match if name.startswith("setting") else data["starter"]
        require(r["fine_pct"] == m["low"], "Unmatched initial mask")
        if name in ("alert", "frozen", "gap", "endpoint"):
            flags = [
                alarm(m["low"], r["coarse_pct"], name, threshold),
                alarm(m["se"], m["coarse_se"], name, threshold),
            ]
            issue = [f == "no alarm" for f in flags]
        elif name.startswith(("trained", "setting")):
            issue = [base["errors"][k]["max_pp"] <= tolerance for k in ("low", paid)]
        else:
            issue = [True, True]
        error = [abs(m[k] - m["truth"]) for k in ("low", paid)]
        use = int(r["buy"])
        records.append(
            {
                **r,
                "reported_pct": m[actual],
                "truth_pct": m["truth"],
                "error_pp": error[use],
                "initial_error_pp": error[0],
                "miss": error[use] > tolerance,
                "issued": issue[use],
                "iou_actual": m[actual + "_iou"],
                "dwell_us": r["initial_us"] + r["extra_us"] * use,
                "error": error,
                "iou": [m[k + "_iou"] for k in ("low", paid)],
                "issue": issue,
            }
        )
    return records


def precheck(actions: list[Row], models: Row) -> list[Row]:
    """Compare the same refusal check before and after paying for SE.

    The chosen reader and its maximum training error are fixed at the first
    observation. A rule using the actual SE contrast or second grid gap could
    not make this decision early.

    Args:
        actions: Initial decisions made from BSE alone.
        models: Error summaries from the two training specimens in each fold.

    Returns:
        One invoice per field and setting for both calibration sources.
    """
    rows = []
    for r in actions:
        if r["policy"] not in ("trained", "setting"):
            continue
        data = models[r["fold"]]
        if r["policy"] == "setting":
            model = data["settings"][f"{r['sem']}/{r['voltage']}"]
        else:
            model = data["starter"]
        radius = model["errors"][r["reader"]]["max_pp"]
        issue = radius <= r["tolerance"]
        pay = r["buy"] and issue
        rows.append(
            {
                **{k: r[k] for k in ("case", "cohort", "specimen", "policy", "reader", "reason")},
                "radius_pp": radius,
                "issued": issue,
                "first_id": r["first_id"],
                "requested_id": r["paid_id"],
                "early_id": r["paid_id"] if pay else None,
                "original_us": r["initial_us"] + r["extra_us"] * r["buy"],
                "early_us": r["initial_us"] + r["extra_us"] * pay,
            }
        )
    return rows


def scaled_error(r: Row, donors: list[dict[str, str]]) -> Row:
    """Scale training errors by the initial BSE disagreement, before any second scan.

    Args:
        r: The two initial area readings, training fold and proposed reader.
        donors: Reciprocal predictions on that fold's eight starter fields.

    Returns:
        The reader's empirical error ranks in percentage points on this image.
    """
    allowed = samples(r["fold"])
    require(
        r["specimen"] not in allowed
        and len(donors) == len({d["roi"] for d in donors}) == 8
        and all(sum(d["specimen"] == name for d in donors) == 4 for name in allowed)
        and all(
            d["starter"] == "True"
            and d["fold"] == r["fold"]
            and samples(d["train"]) == allowed - {d["specimen"]}
            for d in donors
        ),
        "Expected eight reciprocal fields from the two training specimens",
    )
    scale = MAIN + abs(r["fine_pct"] - r["coarse_pct"]) / 2
    errors = []
    for d in donors:
        donor_scale = MAIN + abs(float(d["low"]) - float(d["coarse"])) / 2
        residual = abs(float(d[r["reader"]]) - float(d["truth"]))
        errors.append(residual * scale / donor_scale)
    return error_summary(errors)


def uncertainty(
    rows: list[Row], models: Row, members: list[dict[str, str]] | None = None
) -> list[Row]:
    """Evaluate absolute-error ranks and a maximum-error refusal on held-out fields.

    Args:
        rows: Decisions scored after all purchases were fixed.
        models: Error summaries for the training pair and each available setting.
        members: Individual reciprocal measurements for the optional gap adjustment.

    Returns:
        Per-observation interval limits, containment and decisions under the cutoff.
    """
    donors = defaultdict(list)
    for d in members or []:
        if d["starter"] == "True":
            donors[d["fold"]].append(d)
    out = []
    for r in rows:
        if r["tolerance"] != MAIN or r["reader"] == "long":
            continue
        model = models[r["fold"]]
        setting = model["settings"][f"{r['sem']}/{r['voltage']}"]
        starter = model["starter"]
        reader = r["reader"]
        estimates = [
            ("starter", starter["n"], starter["errors"][reader]),
            ("setting", setting["n"], setting["errors"][reader]),
        ]
        if members is not None and r["policy"] in ("low", "trained"):
            group = donors[r["fold"]]
            estimates.append(("scaled", len(group), scaled_error(r, group)))
        for source, support, error in estimates:
            radius = error["max_pp"]
            pct = r["reported_pct"]
            out.append(
                {
                    **{
                        k: r[k]
                        for k in (
                            "case",
                            "specimen",
                            "voltage",
                            "sem",
                            "cohort",
                            "policy",
                            "reader",
                            "issued",
                            "error_pp",
                            "miss",
                            "buy",
                        )
                    },
                    "source": source,
                    "support": support,
                    "median_pp": error["median_pp"],
                    "radius_pp": radius,
                    "lower_pct": max(0, pct - radius),
                    "upper_pct": min(100, pct + radius),
                    "issue_by_radius": radius <= MAIN,
                    "initial_check": alarm(r["fine_pct"], r["coarse_pct"], "alert", MAIN),
                    **{
                        f"covered_{i}": r["error_pp"] <= q for i, q in enumerate(error["radii_pp"])
                    },
                }
            )
    return out


def intervals(residuals: list[Row]) -> list[Row]:
    """Count containment and reports under the maximum-error refusal by observed setting.

    All fractions here count attempted measurements directly. In particular, a group that
    withholds everything retains zero coverage and an undefined conditional error.

    Args:
        residuals: Per-observation intervals evaluated against held-out masks.

    Returns:
        Counts by policy, calibration source, specimen, setting and initial warning.
    """
    groups = defaultdict(list)
    for r in residuals:
        identity = (r["policy"], r["cohort"], r["source"])
        for by, label in [
            ("all", "all"),
            ("specimen", r["specimen"]),
            ("voltage", str(r["voltage"])),
            ("setting", f"{r['sem']}/{r['voltage']}"),
            ("first image", r["initial_check"]),
        ]:
            groups[*identity, by, label].append(r)
    rows = []
    for (policy, cohort, source, by, label), group in groups.items():
        accepted = [r for r in group if r["issue_by_radius"]]
        wrong = sum(r["miss"] for r in accepted)
        # Keep the scans and number issued per specimen and setting. If a panel
        # releases k of n estimates at random, each miss survives with chance k/n.
        panels = defaultdict(list)
        for r in group:
            panels[r["specimen"], r["sem"], r["voltage"]].append(r)
        expected = sum(
            sum(v["miss"] for v in panel) * sum(v["issue_by_radius"] for v in panel) / len(panel)
            for panel in panels.values()
        )
        rows.append(
            {
                "cohort": cohort,
                "policy": policy,
                "source": source,
                "by": by,
                "label": label,
                "attempts": len(group),
                "min_donors": min(r["support"] for r in group),
                "max_donors": max(r["support"] for r in group),
                "median_radius_pp": median(r["radius_pp"] for r in group),
                "median_width_pp": median(r["upper_pct"] - r["lower_pct"] for r in group),
                **{
                    f"covered_{i}": sum(r[f"covered_{i}"] for r in group)
                    for i in range(len(CFG["reference_levels"]))
                },
                "issued": len(accepted),
                "coverage": len(accepted) / len(group),
                "wrong": wrong,
                "wrong_all": wrong / len(group),
                "wrong_issued": wrong / len(accepted) if accepted else None,
                "random_wrong": expected,
            }
        )
    return rows


def summarize(rows: list[Row]) -> tuple[list[Row], list[Row]]:
    """Compare every forced result, then evaluate refusals at the original invoices.

    Args:
        rows: Paired errors for each available report, with the original purchases.

    Returns:
        Observed and cost-matched metrics, then the exact placement summaries.
    """
    totals = []
    exact = []
    groups = defaultdict(list)
    for r in rows:
        groups[r["cohort"], r["policy"], r["tolerance"]].append(r)
    for (cohort, name, t), group in groups.items():
        starter = cohort == "starter"
        modes = ["forced"]
        if name in ("alert", "frozen", "gap", "endpoint") or name.startswith(
            ("trained", "setting")
        ):
            modes.append("terminal")
        if name == "alert" and t == MAIN:
            modes.append("paid")
        for specimen in ("all", *SAMPLES):
            panel = [r for r in group if specimen == "all" or r["specimen"] == specimen]
            for mode in modes:
                ref = {
                    "cohort": cohort,
                    "policy": name,
                    "tolerance": t,
                    "specimen": specimen,
                    "acceptance": mode,
                    "attempts": len(panel),
                }
                joint = starter or name == "alert"
                if mode == "forced" or joint:
                    obs, uniform, checks = compare(
                        panel, t, starter=starter, selective=mode, joint=joint
                    )
                    exact.append({**ref, **checks})
                    records = [("observed", obs), ("random", uniform)]
                else:
                    w = np.array([r["buy"] for r in panel])
                    vals = summaries(panel, w, tolerance=t, selective=mode, starter=starter)
                    records = [("observed", {k: float(v[0]) for k, v in vals.items()})]
                for assignment, values in records:
                    measures = {
                        k: v if v is not None and math.isfinite(v) else None
                        for k, v in values.items()
                    }
                    totals.append({**ref, "allocation": assignment, **measures})
    return totals, exact


def run(rules: Path, out: Path) -> None:
    """Recreate the comparison tables from reciprocal calibration and saved masks.

    Args:
        rules: Fitted rule file beside the calibration members CSV.
        out: New directory for actions, errors, intervals and placement comparisons.

    Raises:
        ValueError: A required observation is missing or cannot be paired.
    """
    models = read_json(rules)
    episodes = list(read_json(TUTORIAL / "observations.json")["cases"].values())
    require(len(episodes) == 133, "Missing acquisitions")
    out.mkdir(exist_ok=False, parents=True)
    actions = decisions(episodes, models)
    table(out / "actions.csv", actions)
    table(out / "precheck.csv", precheck(actions, models))
    scored = outcomes(actions, measure(episodes), models)
    table(
        out / "fields.csv",
        [{k: v for k, v in r.items() if k not in ("error", "iou", "issue")} for r in scored],
    )
    ranges = uncertainty(scored, models, read_csv(rules.with_name("members.csv")))
    table(out / "uncertainty.csv", ranges)
    table(out / "intervals.csv", intervals(ranges))
    totals, placements = summarize(scored)
    table(out / "metrics.csv", totals)
    table(out / "placements.csv", placements)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rules", type=Path, default=ROOT / "calibration/rules.json")
    cli.add_argument("--out", type=Path, default=ROOT / "decisions")
    args = cli.parse_args()
    run(args.rules, args.out)
