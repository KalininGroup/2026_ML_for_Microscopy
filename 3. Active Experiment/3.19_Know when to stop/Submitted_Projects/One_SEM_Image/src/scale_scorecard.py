"""Starter decisions and benchmark scores for the notebook, reports and offline reader."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from common import PAPER, SAMPLES, read_csv, require, table
from scale_map import CELLS, TOLERANCE
from score import summarize

STUDY = PAPER / "study"
FOLLOW = STUDY / "follow-up"
Row = dict[str, Any]


def starter_trace(records: list[Row]) -> list[Row]:
    """Put the fitted rule's actions before the revealed scores.

    Args:
        records: Scored replays including the initial and final decision steps.

    Returns:
        One row per starter field. The cutoff column shows which issued measurements
        would be withheld if the empirical error radius had to meet the tolerance.
    """
    rows: list[Row] = []
    for case in records:
        if case["rule"] != "trained" or not case["starter"]:
            continue
        first, last = case["steps"][0], case["steps"][-1]
        lower, upper = last["donor_errors"]["range_pct"]
        rows.append(
            {
                "field": case["field"],
                "image_ids": case["ids"],
                "bse_512_pct": first["fine_pct"],
                "bse_256_pct": first["coarse_pct"],
                "gap_pp": first["gap_pp"],
                "first_action": first["action"],
                "reason": first["reason"],
                "estimate_from": {"low": "BSE", "se": "SE", "both": "BSE + SE"}[last["reader"]],
                "dwell_us_per_pixel": last["cumulative_us_per_pixel"],
                "reported_pct": 100 * case["fraction"],
                "lower_pct": lower,
                "upper_pct": upper,
                "if_cutoff": "withhold"
                if last["donor_errors"]["max_error_pp"] > TOLERANCE
                else "issue",
                "reference_pct": 100 * case["reference"],
                "first_error_pp": abs(first["fine_pct"] - 100 * case["reference"]),
                "final_error_pp": case["forced_error"],
                "iou": case["iou"],
                "wrong": case["wrong"],
            }
        )
    return rows


def standard(method: str, rows: list[dict[str, str]]) -> list[Row]:
    """Apply the unmodified starter scorer to one observation per field.

    Args:
        method: Reading shown to the user.
        rows: The twelve held-out measurements, including withheld decisions.

    Returns:
        One row for each of the three specimens and one macro average with raw counts.
    """
    require(len({r["roi"] for r in rows}) == len(rows) == 12, "Invalid starter cases")
    for sample in SAMPLES:
        require(sum(r["specimen"] == sample for r in rows) == 4, "Expected four fields per fold")
    require(all(r["accepted"] in {"True", "False"} for r in rows), "Invalid reporting flag")
    records: list[Row] = [
        {
            "policy": method,
            "specimen": r["specimen"],
            "accepted": r["accepted"] == "True",
            "error_pp": float(r["error_pp"]) if r["error_pp"] else None,
            "iou": float(r["iou"]) if r["iou"] else None,
            "cost_proxy": float(r["cost_proxy"]),
        }
        for r in rows
    ]
    scores = []
    overall = summarize(records, TOLERANCE)[method]
    for r in [*overall["per_specimen"], overall]:
        sample = r.get("specimen", "all")
        subset = [v for v in records if sample == "all" or v["specimen"] == sample]
        accepted = [v for v in subset if v["accepted"]]
        wrong = sum(v["error_pp"] > TOLERANCE for v in accepted)
        scores.append(
            {
                "method": method,
                "specimen": sample,
                "attempts": len(subset),
                "issued": len(accepted),
                "wrong": wrong,
                "coverage": r["coverage"],
                "wrong_all": r["wrong_stop_fraction_of_all"],
                "wrong_issued": wrong / len(accepted) if accepted else None,
                "macro_wrong_issued": r["wrong_stop_fraction_of_accepted"],
                "mae_pp": r["mae_pp"],
                "iou": r["iou"],
                "mean_us": r["cost_proxy"] / CELLS,
                "sum_us": r["cost_proxy"] * len(subset) / CELLS,
            }
        )
    return scores


def official(*, include_native: bool, study: Path = STUDY) -> list[Row]:
    """Collect fixed controls, sequential decisions and random replacements at equal cost.

    Args:
        include_native: Include both grids from the matched full-resolution comparison.
        study: Directory containing the starter and follow-up score tables.

    Returns:
        Per-specimen and aggregate results, with both wrong-stop denominators.
    """
    result = []
    for source in ("otsu", "fitted"):
        controls = read_csv(study / f"starter-{source}/roi_results.csv")
        if source == "otsu":
            result.extend(
                standard("Training mean", [r for r in controls if r["policy"] == "training_mean"])
            )
        for kind, label in [
            ("always_low", "short"),
            ("always_high", "long"),
            ("random_upgrade", "random 17"),
            ("quality_gate", "gate"),
            ("quality_gate_abstain", "gate with refusal"),
        ]:
            key = "Otsu" if source == "otsu" else "Threshold"
            result.extend(standard(f"{key} {label}", [r for r in controls if r["policy"] == kind]))

    sequential = read_csv(study / "results-v2/aloe_pair-compact/roi_results.csv")
    for mode in ("forced", "select"):
        label = "256 initial policy" + (" with refusal" if mode == "select" else "")
        result.extend(standard(label, [r for r in sequential if r["policy"] == f"{mode}_10.5"]))

    main = read_csv(study / "scale-v1/starter/fields.csv")
    for name in ("low_128", "both_128", "low_256", "both_256", "long_256"):
        result.extend(
            standard(name, [r for r in main if r["seed"] == "0" and r["policy"] == name])
        )

    if include_native:
        native = read_csv(study / "native-v1/fields.csv")
        starter = [r for r in native if r["seed"] == "0" and r["cohort"] == "starter"]
        for reading in ("low", "both", "se_only", "long"):
            for side in (512, 1024):
                name = f"{reading}_{side}"
                group = [r for r in starter if r["policy"] == name]
                result.extend(standard("Matched " + name, group))
    result.extend(follow_up(study / "follow-up"))
    for row in result:
        # Keep the original cost unit alongside dwell per registered pixel.
        row["cost_proxy"] = CELLS * float(row["mean_us"])
        row["total_cost_proxy"] = CELLS * float(row["sum_us"])
    return result


def follow_up(folder: Path = FOLLOW) -> list[Row]:
    """Keep terminal checks separate from forced estimates and random means.

    Args:
        folder: Directory containing the decision and long-exposure comparisons.

    Returns:
        Scorecard rows for the starter tolerance, including exact placement averages.
    """
    rows: list[Row] = []
    sources = {
        "low": "low_512",
        "se": "se_512",
        "both": "both_512",
        "long": "long_512",
        "alert": "512 alert",
        "trained": "Training range",
        "trained-gap": "Fitted gap",
    }
    # Use the same public scorer for each observed policy. The exhaustive random
    # comparisons below are expectations over assignments, not extra observations.
    fields = [
        r
        for r in read_csv(folder / "decisions/fields.csv")
        if r["cohort"] == "starter" and float(r["tolerance"]) == TOLERANCE
    ]
    for key, name in sources.items():
        for selective in [False, True] if key in {"alert", "trained", "trained-gap"} else [False]:
            recorded = [
                {
                    "roi": r["roi"],
                    "specimen": r["specimen"],
                    "accepted": r["issued"] if selective else "True",
                    "error_pp": r["error_pp"],
                    "iou": r["iou_actual"],
                    "cost_proxy": str(float(r["dwell_us"]) * CELLS),
                }
                for r in fields
                if r["policy"] == key
            ]
            rows.extend(standard(name + (" with refusal" if selective else ""), recorded))
    for r in read_csv(folder / "decisions/metrics.csv"):
        key = r["policy"]
        if r["cohort"] != "starter" or float(r["tolerance"]) != TOLERANCE or key not in sources:
            continue
        random = r["allocation"] == "random"
        selective = r["acceptance"] == "terminal"
        if r["acceptance"] == "paid" or not random or key != "trained":
            continue
        name = "Uniform SE allocation"
        rows.append(
            {
                "method": name + (" with refusal" if selective else ""),
                "specimen": r["specimen"],
                "attempts": r["attempts"],
                "issued": r["issued"],
                "wrong": r["wrong"],
                "coverage": r["coverage"],
                "wrong_all": r["wrong_all"],
                "wrong_issued": r["wrong_issued"],
                "macro_wrong_issued": r["conditional_balanced"],
                "mae_pp": r["mae"],
                "iou": r["iou"],
                "mean_us": r["dwell_mean"],
                "sum_us": r["dwell_sum"],
            }
        )
    long = [
        r
        for r in read_csv(folder / "long/fields.csv")
        if r["policy"] == "net" and r["seed"] == "0"
    ]
    for side in ("256", "512"):
        for count in ("1", "2", "3"):
            scored = [
                {
                    "roi": r["roi"],
                    "specimen": r["specimen"],
                    "accepted": "True",
                    "error_pp": r["final_error_pp"],
                    "iou": r["final_iou"],
                    "cost_proxy": str(float(r["dwell_us"]) * CELLS),
                }
                for r in long
                if r["side"] == side and r["budget"] == count
            ]
            rows.extend(standard(f"Gap {count} long, {side}", scored))
    for r in read_csv(folder / "long/metrics.csv"):
        if (r["cohort"], r["seed"], r["cue"], r["match_kind"]) != (
            "starter",
            "0",
            "net",
            "False",
        ) or r["long_per_panel"] in ("0", "4"):
            continue
        n = 12 if r["specimen"] == "all" else 4
        miss = float(r["uniform_wrong"]) / n
        rows.append(
            {
                "method": f"Uniform {r['long_per_panel']} long, {r['side']}",
                "specimen": r["specimen"],
                "attempts": n,
                "issued": n,
                "wrong": r["uniform_wrong"],
                "coverage": 1,
                "wrong_all": miss,
                "wrong_issued": miss,
                "macro_wrong_issued": miss,
                "mae_pp": r["uniform"],
                "iou": r["uniform_iou"],
                "mean_us": r["dwell_mean"],
                "sum_us": r["dwell_sum"],
            }
        )
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=FOLLOW / "official.csv")
    cli.add_argument("--original-grids", action="store_true", help="Omit the native follow-up.")
    args = cli.parse_args()
    scores = official(include_native=not args.original_grids)
    keys = {(r["method"], r["specimen"]) for r in scores}
    expected = {(r["method"], s) for r in scores for s in ("all", *SAMPLES)}
    require(len(keys) == len(scores) and keys == expected, "Incomplete scorecard")
    require(not args.out.exists(), "Use a fresh output file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table(args.out, scores)
