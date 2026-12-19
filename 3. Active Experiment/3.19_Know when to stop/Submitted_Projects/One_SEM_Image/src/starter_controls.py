"""Reproduce the exact starter batch policies over five budgets and 20 seeds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from common import PAPER, STARTER, dump, read_csv, read_json, require, sha, table

sys.path.insert(0, str(STARTER / "src"))
from reliable_sem.benchmark import budget_matched_random, summarize

METRICS = (
    "mae_pp",
    "iou",
    "coverage",
    "wrong_stop_fraction_of_all",
    "wrong_stop_fraction_of_accepted",
    "cost_proxy",
)


def cast(path: Path) -> list[dict[str, Any]]:
    """Parse the organiser's per-field estimates including undefined mask scores."""
    result: list[dict[str, Any]] = []
    for raw in read_csv(path):
        row: dict[str, Any] = dict(raw)
        for k in (
            "prediction_fraction",
            "reference_fraction",
            "error_pp",
            "iou",
            "cost_proxy",
            "low_risk_score_pp",
        ):
            row[k] = float(raw[k]) if raw[k] else None
        require(row["accepted"] in {"True", "False"}, "Unknown acceptance")
        row["accepted"] = raw["accepted"] == "True"
        result.append(row)
    return result


def gates(source: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    """Apply the upstream ranking and random subset to the saved endpoint rows.

    The low-risk score determines the upgrade and optional abstention. The scorer
    then copies the corresponding already-measured endpoint for that ROI.
    """
    out: list[dict[str, Any]] = []
    for specimen in sorted({r["specimen"] for r in source}):
        rows = [r for r in source if r["specimen"] == specimen]
        low = [r for r in rows if r["policy"] == "always_low"]
        high = [r for r in rows if r["policy"] == "always_high"]
        require(
            len(low) == len(high) == 4
            and all(lo["roi"] == h["roi"] for lo, h in zip(low, high, strict=True)),
            "Misaligned endpoint records",
        )
        risk = np.array([r["low_risk_score_pp"] for r in low])
        quality = set(np.argsort(-risk, kind="stable")[:count])
        prices = [h["cost_proxy"] - lo["cost_proxy"] for lo, h in zip(low, high, strict=True)]
        random = budget_matched_random(prices, quality, seed)
        for method, buy in (
            ("quality_gate", quality),
            ("quality_gate_abstain", quality),
            ("random_upgrade", random),
        ):
            out.extend(
                {
                    **(high if i in buy else low)[i],
                    "policy": method,
                    "accepted": not (method.endswith("abstain") and risk[i] > 5),
                }
                for i in range(4)
            )
    return out


def evaluate(study: Path, output: Path) -> None:
    """Verify default outputs and produce complete seed and acquisition-budget distributions."""
    output.mkdir(exist_ok=False, parents=True)
    records = []
    budgets = []
    details: list[dict[str, Any]] = []
    files = {}
    for method in ("fitted", "otsu"):
        base = study / f"starter-{method}"
        source = cast(base / "roi_results.csv")
        stats = read_json(base / "summary.json")
        require(
            stats["policies"] == summarize(source, 5.0) and not stats["synthetic_demo"],
            "Official summary mismatch",
        )
        for file in ("roi_results.csv", "summary.json"):
            files[f"{method}/{file}"] = sha(base / file)
        expected = [
            r
            for r in source
            if r["policy"] in {"quality_gate", "quality_gate_abstain", "random_upgrade"}
        ]

        def lookup(r: dict[str, Any]) -> tuple[str, str]:
            """Identify each starter result by its region and policy."""
            return r["roi"], r["policy"]

        require(
            sorted(expected, key=lookup) == sorted(gates(source, 2, 17), key=lookup),
            "Default replay mismatch",
        )
        for count in range(5):
            dist = []
            for seed in range(20):
                rows = gates(source, count, seed)
                summary = summarize(rows, 5.0)
                random = summary["random_upgrade"]
                dist.append(random["mae_pp"])
                records.append(
                    {
                        "method": method,
                        "upgrades": count,
                        "seed": seed,
                        **{k: random[k] for k in METRICS},
                    }
                )
                details.extend(
                    {"method": method, "upgrades": count, "seed": seed, **r}
                    for r in rows
                    if seed == 17 or r["policy"] == "random_upgrade"
                )
            for policy in ("quality_gate", "quality_gate_abstain", "random_upgrade"):
                record = summary[policy]
                metrics = {k: record[k] for k in METRICS}
                if policy == "random_upgrade":
                    metrics = {k: fmean(r[k] for r in records[-20:]) for k in METRICS}
                budgets.append(
                    {
                        "method": method,
                        "upgrades": count,
                        "policy": policy,
                        **metrics,
                        "seed_min_mae_pp": min(dist) if policy == "random_upgrade" else None,
                        "seed_max_mae_pp": max(dist) if policy == "random_upgrade" else None,
                    }
                )
    table(output / "random_seeds.csv", records)
    table(output / "budgets.csv", budgets)
    table(output / "assignments.csv", details)
    dump(
        output / "manifest.json",
        {
            "inputs": files,
            "seeds": list(range(20)),
            "outputs": {f.name: sha(f) for f in output.glob("*.csv")},
            "checked": "Seed 17 with two upgrades reproduces all 72 rows and six policies.",
        },
    )
    print("Both defaults matched. Wrote", len(records), "seed and budget rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=PAPER / "study")
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    evaluate(options.study, options.out)
