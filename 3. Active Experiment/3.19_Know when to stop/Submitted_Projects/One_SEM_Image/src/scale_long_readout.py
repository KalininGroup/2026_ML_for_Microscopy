"""Keep the long BSE purchases fixed and ask whether the reporting grid changes their value."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

from common import PAPER, SAMPLES, require, table
from scale_calibration import CFG, ROOT
from scale_map import BASE, CELLS, CONFIG, FINE, SEEDS, order
from scale_prices import choices, compare, uniform_probabilities
from scale_score import evaluate

Row = dict[str, Any]


def readout(
    group: list[Row],
    book: dict[tuple[str, str, int], Row],
    priorities: dict[str, Row],
    cue: str,
    budget: int,
    side: int,
    seed: int,
) -> list[Row]:
    """Choose from first images alone and attach the two possible outcomes for scoring.

    Args:
        group: One specimen, microscope and voltage.
        book: Independently checked predictions and invoices for each available observation.
        priorities: The four original ranks from initial views.
        cue: Ranking variable to reuse.
        budget: Long images per group, or minus one for the original half-panel allocation.
        side: Grid at which both possible final masks are read.
        seed: Zero for the ensemble. Each individual fit ranks by its own disagreement.

    Returns:
        The first-image and replacement errors, costs and selected image IDs.
    """
    votes = []
    for e in group:
        k = e["identifier"]
        if seed:
            a = book[k, f"low_{BASE}", seed]["prediction_fraction"]
            b = book[k, f"low_{FINE}", seed]["prediction_fraction"]
            votes.append({"roi": e["roi"], "net": 100 * abs(a - b)})
        else:
            votes.append(priorities[k])
    count = round(len(group) / 2) if budget == -1 else budget
    selected, tied = order(votes, cue, count)
    panel = []
    for e, vote in zip(group, votes, strict=True):
        k = e["identifier"]
        buy = e["roi"] in selected
        if not seed:
            original = book[k, f"half_{cue}" if budget == -1 else f"buy{budget}_{cue}", 0]
            require(buy == (len(original["requested"]) == 2), "Changed purchase")
        a = book[k, f"low_{side}", seed]
        b = book[k, f"long_{side}", seed]
        require(a["image_ids"] == b["image_ids"][:1], "Different first image")
        panel.append(
            {
                "case": k,
                "roi": e["roi"],
                "sem": e["sem"],
                "voltage": e["voltage"],
                "specimen": e["specimen"],
                "policy": cue,
                "side": side,
                "seed": seed,
                "budget": budget,
                "priority": vote[cue],
                "tied": tied,
                "buy": buy,
                "image_ids": ";".join(map(str, (b if buy else a)["image_ids"])),
                "initial_us": a["cost_proxy"] / CELLS,
                "extra_us": float(e["views"]["bse_high"]["dwell_s"]) * 1e6,
                "error": (a["error_pp"], b["error_pp"]),
                "iou": (a["iou"], b["iou"]),
                "initial_error_pp": a["error_pp"],
                "final_error_pp": (b if buy else a)["error_pp"],
                "final_iou": (b if buy else a)["iou"],
                "dwell_us": (b if buy else a)["cost_proxy"] / CELLS,
            }
        )
    return panel


def panel_means(rows: list[Row]) -> tuple[float, float]:
    """Weight each microscope, specimen and voltage group once, regardless of field count."""
    marginal = uniform_probabilities(len(rows), choices(rows))
    by_panel = defaultdict(list)
    for r, prob in zip(rows, marginal, strict=True):
        expected = r["error"][0] * (1 - prob) + r["error"][1] * prob
        by_panel[r["sem"], r["voltage"], r["specimen"]].append((r["final_error_pp"], expected))
    return (
        fmean(fmean(x[0] for x in group) for group in by_panel.values()),
        fmean(fmean(x[1] for x in group) for group in by_panel.values()),
    )


def performance(rows: list[Row], *, starter: bool, match_kind: bool) -> Row:
    """Compare the purchased exposures with uniform placement at the same price.

    Args:
        rows: Paired short and long readings and the chosen action for each field.
        starter: Enumerate joint assignments across the three starter specimens.
        match_kind: Keep the number of upgrades per detail and overview group fixed.

    Returns:
        Area errors, cost, tolerance counts and the size of the comparison set.
    """
    t = CFG["tolerance_pp"]
    actual, mean, counts = compare(rows, t, starter=starter, joint=starter, match_kind=match_kind)
    primary, random = panel_means(rows)
    err = [r["final_error_pp"] for r in rows]
    low = [r["error"][0] for r in rows]
    return {
        "placements": counts["placements"],
        "as_good": counts["as_good_mae"],
        "no_misses": counts["zero_wrong"],
        "buys": actual["buys"],
        "dwell_sum": actual["dwell_sum"],
        "dwell_mean": actual["dwell_mean"],
        "mae": actual["mae"],
        "uniform": mean["mae"],
        "wrong": actual["wrong"],
        "uniform_wrong": mean["wrong"],
        "by_panel": primary,
        "uniform_by_panel": mean["mae"] if starter else random,
        "iou": actual["iou"],
        "uniform_iou": mean["iou"],
        "worst": max(err),
        "rescued": sum(x > t >= y for x, y in zip(low, err, strict=True)),
        "spoiled": sum(y > t >= x for x, y in zip(low, err, strict=True)),
        "better": sum(y < x for x, y in zip(low, err, strict=True)),
        "worse": sum(y > x for x, y in zip(low, err, strict=True)),
    }


def run(out: Path) -> None:
    """Replay five starter budgets and the half-panel purchases on the other settings.

    Args:
        out: New directory for individual decisions and equal-cost comparisons.
    """
    reports: list[Row] = []
    comparisons: list[Row] = []
    for cohort in ("starter", "stress"):
        rows, starter, ranks, groups = evaluate(PAPER / f"runs/scale-v1/ledger-{cohort}")
        book = {(r["case"], r["policy"], r["seed"]): r for r in rows}
        for seed in [0, *SEEDS] if starter else [0]:
            for budget in CFG["long_per_specimen"] if starter else [-1]:
                for cue in ["net"] if seed else CONFIG["ranking"]:
                    for side in (BASE, FINE):
                        cases = [
                            r
                            for g in groups
                            for r in readout(g, book, ranks, cue, budget, side, seed)
                        ]
                        reports.extend(
                            {k: v for k, v in r.items() if k not in ("error", "iou")}
                            for r in cases
                        )
                        conditional = starter and budget == CFG["primary_long"]
                        for specimen in ("all", *SAMPLES):
                            subset = [
                                r for r in cases if specimen == "all" or r["specimen"] == specimen
                            ]
                            comparisons.extend(
                                {
                                    "cohort": cohort,
                                    "specimen": specimen,
                                    "seed": seed,
                                    "cue": cue,
                                    "long_per_panel": budget,
                                    "side": side,
                                    "match_kind": match,
                                    **performance(subset, starter=starter, match_kind=match),
                                }
                                for match in ([False, True] if conditional else [False])
                            )
    out.mkdir(exist_ok=False, parents=True)
    table(out / "fields.csv", reports)
    table(out / "metrics.csv", comparisons)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "long")
    run(cli.parse_args().out)
