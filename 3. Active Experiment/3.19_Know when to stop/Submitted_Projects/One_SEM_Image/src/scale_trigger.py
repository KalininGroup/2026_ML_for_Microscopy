"""Hold the midpoint and rescue path fixed while changing the initial warning signal."""

from __future__ import annotations

import argparse
import itertools
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from math import fsum, prod
from pathlib import Path
from typing import Any

import numpy as np
from common import DATA, PAPER, SAMPLES, dump, read_csv, read_json, require, sha, table
from scale_slot_data import fold
from scale_trigger_inputs import OUTPUT

SCORES = PAPER / "study/scale-gap/scores"
Row = dict[str, Any]
Panel = tuple[str, str, int]
Options = list[tuple[int, ...]]
CUES = ("D", "S", "Q", "P", "uniform")


def choices(rows: list[Row], score: str, *, natural: bool = False) -> Options:
    """Return all maxima among affordable assignments before consulting reference scores."""
    require(score in CUES, "Unknown criterion")
    if natural:
        require(score in ("D", "S"), "No direct threshold")
        return [tuple(i for i, r in enumerate(rows) if r[score] > 10)]
    original = tuple(i for i, r in enumerate(rows) if r["D"] > 10)
    bill = sum(rows[i]["extra"] for i in original)
    eligible = [
        group
        for group in itertools.combinations(range(len(rows)), len(original))
        if sum(rows[i]["extra"] for i in group) == bill
    ]
    if score == "uniform":
        return eligible
    values = [sum(Fraction(rows[i][score]) for i in group) for group in eligible]
    winners = [a for a, v in zip(eligible, values, strict=True) if v == max(values)]
    require(score != "D" or winners == [original], "Observed D placement not unique")
    return winners


def signals(source: Path) -> dict[Panel, list[Row]]:
    """Bind the first observations to episode and raw exposure prices only."""
    saved = read_json(source / "sealed.json")
    require(saved["count"] == 133, "Signal drift")

    entries = read_csv(source / "signals.csv")
    lookup = {r["case"]: r for r in entries}
    require(len(lookup) == len(entries) == 133, "Coverage mismatch")
    panels: dict[Panel, list[Row]] = defaultdict(list)
    for e in read_json(DATA / "episodes.json"):
        uid = e["identifier"]
        r = lookup[uid]
        a, b = float(r["area256"]), float(r["area512"])
        ranges = []
        for side in (256, 512):
            values = [float(r[f"seed{side}_{ix}"]) for ix in range(3)]
            ranges.append(max(values) - min(values))
        cues = {
            "D": abs(a - b),
            "S": max(ranges),
            "Q": abs((a + b) / 2 - 50),
            "P": (float(r["ambiguity256"]) + float(r["ambiguity512"])) / 2,
        }
        require(
            all(cues[k] == float(r[k]) for k in cues) and r["fold"] == fold(e),
            "Signal or membership mismatch",
        )
        slot = e["specimen"], e["sem"], e["voltage"]
        panels[slot].append(
            {
                "case": uid,
                "roi": e["roi"],
                "standard": bool(e["standard"]),
                "initial_us": float(r["initial_us"]),
                "extra": Decimal(str(e["views"]["se_low"]["dwell_s"])) * 1000000,
                **cues,
            }
        )
    require(len(panels) == 36, "Incomplete panel set")
    return dict(panels)


def references() -> dict[str, dict[str, float]]:
    """Read both unconditional decision paths from the independently checked result."""
    f = SCORES / "observations.csv"

    return {
        r["case"]: {
            k: float(r[k])
            for k in (
                "first_error",
                "both_error",
                "first_radius",
                "both_radius",
                "first_us",
                "both_us",
            )
        }
        for r in read_csv(f)
    }


def selection(rows: list[Row], subsets: Options) -> list[Row]:
    """Record exact per-case inclusion probabilities, without assigning tie-breaks."""
    votes = Counter(i for choice in subsets for i in choice)
    return [
        {**r, "votes": votes[i], "choices": len(subsets), "prob": votes[i] / len(subsets)}
        for i, r in enumerate(rows)
    ]


def _recheck(r: Row, *, chosen: bool) -> tuple[int, int, float]:
    """Apply the same post-purchase test even to cases that bought nothing."""
    prefix = "both" if chosen else "first"
    err = float(r[prefix + "_error"])
    issued = int(r[prefix + "_radius"] <= 5)
    return issued, int(issued and err > 5), err * issued


def coverage(groups: list[tuple[list[Row], Options]]) -> Row:
    """Average per-allocation conditional and unconditional rates, including ties."""
    alternatives = prod(len(o) for _, o in groups)
    totals = np.zeros((1, 3))
    require(0 < alternatives <= 400000, "Unexpected number of allocations")
    for rows, opts in groups:
        partial = np.array(
            [
                np.sum([_recheck(r, chosen=i in group) for i, r in enumerate(rows)], axis=0)
                for group in opts
            ]
        )
        totals = (totals[:, None, :] + partial).reshape(-1, 3)
    attempts = sum(len(rows) for rows, _ in groups)
    issued, wrong, ae = totals.T
    valid = issued > 0
    return {
        "ways": alternatives,
        "empty": int((~valid).sum()),
        "issued": float(issued.mean()),
        "issued_min": int(issued.min()),
        "issued_max": int(issued.max()),
        "wrong": float(wrong.mean()),
        "coverage": float(issued.mean() / attempts),
        "wrong_all": float(wrong.mean() / attempts),
        "wrong_issued": float((wrong[valid] / issued[valid]).mean()) if valid.any() else None,
        "issued_case_mae": float((ae[valid] / issued[valid]).mean()) if valid.any() else None,
    }


def forced(rows: list[Row]) -> Row:
    """Score expected reports under the uniform distribution on the tied maximisers."""
    counts = Counter(r["roi"] for r in rows)

    def weighted(key: str) -> float:
        """Weight a repeated observation inversely by the number of views of its field."""
        return fsum(r[key] / counts[r["roi"]] for r in rows) / len(counts)

    for r in rows:
        prob = r["prob"]
        first = r["first_error"]
        after = r["both_error"]
        r["forced_error"] = first * (1 - prob) + after * prob
        r["bill"] = r["first_us"] + prob * float(r["extra"])
        r["rescues"] = prob * int(first > 5 and after <= 5)
        r["induced"] = prob * int(first <= 5 and after > 5)
    n_misses = sum(r["first_error"] > 5 for r in rows)
    saved = fsum(r["rescues"] for r in rows)
    new = fsum(r["induced"] for r in rows)
    return {
        "n": len(rows),
        "fields": len(counts),
        "buys": fsum(r["prob"] for r in rows),
        "hits": fsum(r["prob"] for r in rows if r["first_error"] > 5),
        "initial_misses": n_misses,
        "rescued": saved,
        "induced": new,
        "misses": n_misses - saved + new,
        "forced_mae": weighted("forced_error"),
        "first_mae": weighted("first_error"),
        "forced_max": max(r["forced_error"] for r in rows)
        if all(r["prob"] in (0, 1) for r in rows)
        else None,
        "sum_us": fsum(r["bill"] for r in rows),
        "weighted_us": weighted("bill"),
    }


def compare(
    panels: dict[Panel, list[Row]], outcomes: dict[str, dict[str, float]]
) -> tuple[list[Row], list[Row]]:
    """The three raw per-specimen scores accompany each aggregate."""
    entries = []
    comparison = []
    for standard in (True, False):
        subset = "starter" if standard else "stress"
        for natural in (True, False):
            if standard and not natural:
                continue
            for cue in ("D", "S") if natural else CUES:
                ident = {
                    "population": subset,
                    "placement": "raw" if natural else "matched",
                    "cue": cue,
                }
                tally = []
                for (specimen, sem, voltage), panel in panels.items():
                    if panel[0]["standard"] != standard:
                        continue
                    opts = choices(panel, cue, natural=natural)
                    rows = []
                    for x in selection(panel, opts):
                        y = outcomes[x["case"]]
                        require(
                            x["D"] == y["first_radius"] * 2
                            and abs(y["first_us"] - x["initial_us"]) < 1e-12
                            and abs(y["both_us"] - y["first_us"] - float(x["extra"])) < 1e-12,
                            "Initial gap or price changed",
                        )
                        rows.append(
                            {
                                **ident,
                                "specimen": specimen,
                                "sem": sem,
                                "voltage": voltage,
                                **x,
                                **y,
                            }
                        )
                    tally.append((rows, opts))
                for sample in ("macro", *SAMPLES):
                    groups = [
                        (rows, o) for rows, o in tally if sample in ("macro", rows[0]["specimen"])
                    ]
                    allrows = [r for rows, _ in groups for r in rows]
                    comparison.append(
                        {**ident, "specimen": sample, **forced(allrows), **coverage(groups)}
                    )
                    if sample == "macro":
                        entries.extend(allrows)
    return entries, comparison


def run(source: Path, out: Path) -> None:
    """Write all conditional decisions and the outcome of the frozen placement test."""
    panels = signals(source)
    entries, results = compare(panels, references())
    matched = {
        r["cue"]: r for r in results if r["placement"] == "matched" and r["specimen"] == "macro"
    }
    base = matched["D"]
    require(
        base["ways"] == 1
        and matched["uniform"]["ways"] == 331776
        and all(
            a["buys"] == base["buys"] and abs(a["sum_us"] - base["sum_us"]) < 1e-10
            for a in matched.values()
        ),
        "Unmatched placements",
    )
    passes = {
        k: bool(base["forced_mae"] < r["forced_mae"] and base["misses"] <= r["misses"])
        for k, r in matched.items()
        if k != "D"
    }
    out.mkdir(parents=True)
    table(out / "cases.csv", entries)
    table(out / "summary.csv", results)
    dump(
        out / "result.json",
        {
            "input": sha(source / "sealed.json"),
            "outcomes": sha(SCORES / "manifest.json"),
            "beats": passes,
            "joint": all(passes[k] for k in ("S", "Q", "P")),
            "outputs": {f: sha(out / f) for f in ("cases.csv", "summary.csv")},
        },
    )
    print(passes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--signals", type=Path, default=OUTPUT)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.signals, args.out)
