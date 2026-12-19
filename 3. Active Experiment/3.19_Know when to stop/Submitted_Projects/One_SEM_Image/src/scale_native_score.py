"""Score full-field and tiled predictions on CPU, without weights or a training environment."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from common import DATA, PAPER, read_csv, read_json, require, table
from field_replay import Dataset
from integrity import references
from scale_map import CONFIG, SEEDS
from scale_score import metrics, score_one

ROOT = PAPER / "runs/native-v1"
SIDES = (max(CONFIG["test_sides"]), CONFIG["challenge_side"])
OUTPUT = PAPER / "study/native-v1"
Row = dict[str, Any]


def other_grid(side: int) -> int:
    """Return the paired grid for a change at inference alone."""
    first, second = SIDES
    require(side in SIDES, "Unexpected training side")
    return second if side == first else first


def additional_grids(side: int) -> dict[str, tuple[int, int]]:
    """Complete the starter's full-field and nonoverlapping tile comparison."""
    native = max(SIDES)
    grids = [(s, 0) for s in CONFIG["test_sides"] if s not in SIDES]
    grids.extend((native, tile) for tile in CONFIG["tiles"])
    return {f"train_{side}_grid_{s}_tile_{t}": (s, t) for s, t in grids}


def policies(side: int) -> tuple[str, ...]:
    """The four fixed schedules and one alternative readout of the first frame."""
    return (
        f"low_{side}",
        f"both_{side}",
        f"se_only_{side}",
        f"long_{side}",
        f"train_{side}_grid_{other_grid(side)}_tile_0",
    )


def changes(rows: list[Row]) -> list[Row]:
    """Pair errors on each field before counting rescues and newly incorrect readings.

    Each seed is reported separately. Seed zero denotes the ensemble of probability
    maps. Totals count attempts, so fields with more voltage settings appear more often.

    Args:
        rows: Per-observation errors at both matched training grids.

    Returns:
        Paired counts of corrected, newly introduced and persistent errors.
    """
    lookup = {(r["case"], r["policy"], r["seed"]): r for r in rows}
    counts: Counter[tuple[str, int, str, str, str, str]] = Counter()
    for r in rows:
        for side in SIDES:
            low = f"low_{side}"
            if r["policy"] in policies(side)[1:]:
                baseline = low
            elif r["policy"] == low and side == max(SIDES):
                baseline = f"low_{min(SIDES)}"
            else:
                continue
            before = lookup[r["case"], baseline, r["seed"]]
            if before["miss"]:
                outcome = "persistent" if r["miss"] else "corrected"
            else:
                outcome = "introduced" if r["miss"] else "both_correct"
            for specimen in (r["specimen"], "all"):
                counts[r["cohort"], r["seed"], specimen, baseline, r["policy"], outcome] += 1
    totals = []
    for key in sorted({k[:-1] for k in counts}):
        cohort, seed, specimen, initial, final = key
        totals.append(
            {
                "cohort": cohort,
                "seed": seed,
                "specimen": specimen,
                "initial": initial,
                "final": final,
                **{
                    name: counts[*key, name]
                    for name in ("corrected", "introduced", "persistent", "both_correct")
                },
            }
        )
    return totals


def score(root: Path, out: Path, *, starter_only: bool = False) -> None:
    """Report each seed, field and specimen using the original scoring functions.

    Args:
        root: Study containing recorded actions and packed prediction masks.
        out: Fresh destination for the scores.
        starter_only: Score just the twelve official fields from a compact or full replay.

    Raises:
        ValueError: The log omits a combination of field, reader or training grid.
    """
    folder = root / "predictions"
    rows = read_json(folder / "decisions.json")
    events = {
        e["identifier"]: e
        for e in read_json(DATA / "episodes.json")
        if e["standard"] or not starter_only
    }
    require(len(events) == (12 if starter_only else 133), "Unexpected observation count")
    timings = read_csv(folder / "latency.csv")
    if starter_only:
        rows = [r for r in rows if r["case"] in events]
        timings = [r for r in timings if r["case"] in events]
    require(
        len(timings) == len(events) * len(SIDES)
        and {(t["case"], int(t["train_side"])) for t in timings}
        == {(case, side) for case in events for side in SIDES},
        "Missing or duplicate timing",
    )
    keys = {
        (case, name, seed)
        for side in SIDES
        for case, event in events.items()
        for name in (*policies(side), *(additional_grids(side) if event["standard"] else []))
        for seed in [0, *SEEDS]
    }
    require(
        len(rows) == len(keys) and {(r["case"], r["policy"], r["seed"]) for r in rows} == keys,
        "Expected all cases for both sides, the three seeds and their ensemble",
    )
    refs = references(DATA, Dataset(DATA / "starter"))
    for row in rows:
        event = events[row["case"]]
        score_one(folder, row, event, refs[row["roi"]])
        row["requested"] = ";".join(row["requested"])
        row["image_ids"] = ";".join(map(str, row["image_ids"]))
        row["cohort"] = "starter" if event["standard"] else "stress"
    out.mkdir(parents=True, exist_ok=False)
    table(out / "fields.csv", rows)
    table(out / "changes.csv", changes(rows))
    table(out / "fits.csv", read_csv(root / "fits.csv"))
    table(out / "latency.csv", timings)
    starter = [r for r in rows if r["cohort"] == "starter"]
    table(out / "starter.csv", metrics(starter, standard=True))
    if not starter_only:
        repeated = [r for r in rows if r["cohort"] == "stress"]
        table(out / "stress.csv", metrics(repeated, standard=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--starter-only", action="store_true", help="Score only the official fields.")
    cli.add_argument(
        "--out", type=Path, required=True, help="New folder for the recalculated scores."
    )
    args = cli.parse_args()
    score(args.root, args.out, starter_only=args.starter_only)
