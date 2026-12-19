"""Replay the organisers' controls and give the network readers the same random draws."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import baseline_exact
import starter_controls
from common import DATA, PAPER, read_csv, read_json, require, table
from reliable_sem.benchmark import budget_matched_random, run, summarize
from scale_map import CELLS, TOLERANCE

Row = dict[str, Any]
STUDY = PAPER / "study"
DEFAULT_SEED = 17
SEEDS = range(20)


def refit(out: Path) -> None:
    """Refit both starter methods and reproduce the five long-exposure budgets.

    Args:
        out: A new folder for the official per-region reports and budget sweeps.
    """
    for method in ("fitted", "otsu"):
        result = run(DATA / "starter", out / f"starter-{method}", method=method, abstain=True)
        reference = read_json(STUDY / f"starter-{method}/summary.json")
        for key in ("seed", "tolerance_pp", "upgrade_fraction", "pilot_diagnostics", "policies"):
            require(result[key] == reference[key], f"{method} starter mismatch in {key}")
    starter_controls.evaluate(out, out / "starter-budgets")
    baseline_exact.run(out, out / "starter-exact")


def draw(fields: list[Row], seed: int, selected: set[str]) -> tuple[list[Row], list[str]]:
    """Apply the starter's draw in its original field order within each specimen.

    Args:
        fields: The two eligible readings, in the order of the public benchmark.
        seed: The starter restarts this seed in each fold.
        selected: Purchases whose incremental bill must be matched.

    Returns:
        The scored endpoint rows and names of the fields that received an upgrade.
    """
    bought = []
    observed = []
    for specimen in sorted({r["specimen"] for r in fields}):
        fold = [r for r in fields if r["specimen"] == specimen]
        target = {i for i, r in enumerate(fold) if r["roi"] in selected}
        costs = [r["extra"] for r in fold]
        indices = budget_matched_random(costs, target, seed)
        for i, r in enumerate(fold):
            if i in indices:
                bought.append(r["roi"])
            observed.append(
                {
                    "specimen": specimen,
                    "accepted": True,
                    "policy": "random_upgrade",
                    "error_pp": r["errors"][int(i in indices)],
                    "iou": r["overlaps"][int(i in indices)],
                    "cost_proxy": r["first"] + (costs[i] if i in indices else 0),
                }
            )
    return observed, bought


def random_scores(study: Path, controls: Path) -> list[Row]:
    """Repeat the long BSE and short SE controls without fitting another gate.

    Args:
        study: Per-field network results, including the separately fitted SE reader.
        controls: Official fitted-threshold rows defining field order and prices.

    Returns:
        Macro and specimen scores for twenty repeated seeds at each price.
    """
    original = read_csv(controls / "starter-fitted/roi_results.csv")
    order = [r["roi"] for r in original if r["policy"] == "always_low"]
    require(len(order) == len(set(order)) == 12, "Invalid starter inventory")
    fixed = {
        (r["roi"], r["policy"]): r
        for r in read_csv(study / "scale-v1/starter/fields.csv")
        if r["seed"] == "0"
    }
    decisions = {
        (r["roi"], r["policy"]): r
        for r in read_csv(study / "follow-up/decisions/fields.csv")
        if r["cohort"] == "starter" and float(r["tolerance"]) == TOLERANCE
    }
    result = []
    for method, side in (("long", 256), ("long", 512), ("se", 512)):
        fields = []
        for roi in order:
            low = fixed[roi, f"low_{side}"]
            price = float(low["cost_proxy"])
            if method == "long":
                high = fixed[roi, f"long_{side}"]
                extra = float(high["cost_proxy"]) - price
                overlap = float(high["iou"])
            else:
                reader = decisions[roi, "trained"]["second"]
                high = decisions[roi, reader]
                extra = float(high["extra_us"]) * CELLS
                overlap = float(high["iou_actual"])
            fields.append(
                {
                    "specimen": low["specimen"],
                    "roi": roi,
                    "first": price,
                    "extra": extra,
                    "errors": (float(low["error_pp"]), float(high["error_pp"])),
                    "overlaps": (float(low["iou"]), overlap),
                }
            )
        for budget in range(5) if method == "long" else (None,):
            if budget is None:
                selected = {roi for roi in order if decisions[roi, "trained"]["buy"] == "True"}
            else:
                selected = {
                    roi
                    for roi in order
                    if "bse_high" in fixed[roi, f"buy{budget}_net"]["requested"]
                }
            for seed in SEEDS:
                rows, bought = draw(fields, seed, selected)
                if seed == DEFAULT_SEED and budget == 2:
                    official = [
                        r["roi"]
                        for r in original
                        if r["policy"] == "random_upgrade" and "bse_high" in r["requested"]
                    ]
                    require(
                        bought == official, "The default random fields differ from the starter"
                    )
                scores = summarize(rows, TOLERANCE)["random_upgrade"]
                for stats in [*scores["per_specimen"], scores]:
                    specimen = stats.get("specimen", "all")
                    purchased = [
                        i
                        for i in bought
                        if specimen == "all" or fixed[i, "low_512"]["specimen"] == specimen
                    ]
                    result.append(
                        {
                            "detector": "bse_high" if method == "long" else "se_low",
                            "grid": side,
                            "long_per_specimen": budget,
                            "seed": seed,
                            "specimen": specimen,
                            "bought": ";".join(purchased),
                            **{k: stats[k] for k in starter_controls.METRICS},
                            "mean_us": stats["cost_proxy"] / CELLS,
                        }
                    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True, help="New folder for the benchmark")
    root = cli.parse_args().out
    root.mkdir(exist_ok=False, parents=True)
    refit(root)
    table(root / "network-draws.csv", random_scores(STUDY, root))
