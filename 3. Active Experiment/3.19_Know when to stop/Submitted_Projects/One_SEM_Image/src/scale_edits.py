"""Count exactly what changes when short SE is added to a 256-square BSE reading."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from common import DATA, PAPER, dump, read_csv, require, sha, table
from field_replay import Dataset
from integrity import references
from scale_score import load_mask

Row = dict[str, Any]
BASE = PAPER / "study/scale-v1"
RUN = PAPER / "runs/scale-v1"
REPEATS = ("aloe_pair", "repeat", "strict")
GROUPS = ("uniform_other", "mixed", "uniform_carbide", "all")


def edits(a: np.ndarray, b: np.ndarray, ref: np.ndarray, step: int = 4) -> list[Row]:
    """Partition changed cells by traced occupancy on the identical, aligned cell grid.

    Args:
        a: Boolean measurement from the short BSE frame before the extra purchase.
        b: Boolean measurement from both short views after the extra purchase.
        ref: Boolean tracing on the same registered crop.
        step: Aligned prediction cell width in delivered pixels.

    Returns:
        Counts, rates, denominators and net effects in area and pixel accuracy.
        Positive area denotes an increase in reported carbide. All percentage point
        contributions use the entire field as the denominator, even within strata.
    """
    require(
        a.dtype == b.dtype == ref.dtype == bool
        and a.shape == b.shape == ref.shape
        and ref.ndim == 2
        and step > 0
        and ref.size > 0
        and all(n % step == 0 for n in ref.shape),
        "Incompatible masks or grid",
    )
    shape = (ref.shape[0] // step, step, ref.shape[1] // step, step)
    width = step**2
    counts = [z.reshape(shape).sum(axis=(1, 3), dtype=np.int64) for z in (a, b, ref)]
    before, after, truth = counts
    for m in (before, after):
        require(bool(np.all((m == 0) | (m == width))), "Mask is not constant on the cell grid")
    up, down = after > before, after < before
    rows: list[Row] = []
    for group, where in zip(
        GROUPS,
        (
            truth == 0,
            (truth > 0) & (truth < width),
            truth == width,
            np.ones_like(truth, dtype=bool),
        ),
        strict=True,
    ):
        added = up & where
        removed = down & where
        cells = int(where.sum())
        entered = int(added.sum())
        left = int(removed.sum())
        recovered = int(truth[added].sum())
        lost = int(truth[removed].sum())
        gained_excess = entered * width - recovered
        lost_excess = left * width - lost
        corrected = recovered + lost_excess
        created = lost + gained_excess
        delta_area = (entered - left) * width
        delta_correct = corrected - created
        require(
            corrected + created == width * (entered + left)
            and delta_correct
            == int((((after - before) // width) * (2 * truth - width))[where].sum()),
            "Cell edits did not close",
        )
        rows.append(
            {
                "group": group,
                "eligible_cells": cells,
                "changed_cells": entered + left,
                "changed_pct": 100 * (entered + left) / cells if cells else None,
                "to_carbide_cells": entered,
                "from_carbide_cells": left,
                "changed_half_occupied": int(
                    np.count_nonzero((added | removed) & (2 * truth == width))
                ),
                "recovered_pixels": recovered,
                "new_excess_pixels": gained_excess,
                "removed_excess_pixels": lost_excess,
                "new_missed_pixels": lost,
                "corrected_pixels": corrected,
                "newly_wrong_pixels": created,
                "area_shift_pp": 100 * delta_area / ref.size,
                "accuracy_shift_pp": 100 * delta_correct / ref.size,
            }
        )
    last = rows[-1]
    require(
        last["area_shift_pp"] == 100 * (int(b.sum()) - int(a.sum())) / ref.size
        and last["corrected_pixels"] == int(((a != ref) & (b == ref)).sum())
        and last["newly_wrong_pixels"] == int(((a == ref) & (b != ref)).sum())
        and sum(r["changed_cells"] for r in rows[:-1]) == last["changed_cells"],
        "Count mismatch",
    )
    return rows


def recount(
    casebook: dict[tuple[str, str], dict[str, str]],
    folder: Path,
    trial: str,
    labels: dict[str, np.ndarray],
) -> list[Row]:
    """Verify every transition against the two original field measurements."""
    result: list[Row] = []
    require(len(labels) == 12, "Incomplete reference panel")
    for roi, truth in sorted(labels.items()):
        first = casebook[roi, "low_256"]
        second = casebook[roi, "both_256"]
        a, b = [load_mask(folder, r["mask"]) for r in (first, second)]
        for segment, record in ((a, first), (b, second)):
            require(
                segment.mean() == float(record["prediction_fraction"])
                and truth.mean() == float(record["reference_fraction"])
                and first["case"] == second["case"],
                "Inconsistent mask report",
            )
        rows = edits(a, b, truth)
        excess_delta = float(second["excess_pp"]) - float(first["excess_pp"])
        missed_delta = float(second["missed_pp"]) - float(first["missed_pp"])
        require(
            rows[-1]["area_shift_pp"] == excess_delta - missed_delta
            and rows[-1]["accuracy_shift_pp"] == -(excess_delta + missed_delta),
            "Edit signs do not match the recorded excess and misses",
        )
        result.extend(
            {
                "run": trial,
                "roi": roi,
                "specimen": first["specimen"],
                "initial_signed_pp": float(first["signed_pp"]),
                "final_signed_pp": float(second["signed_pp"]),
                "error_delta_pp": float(second["error_pp"]) - float(first["error_pp"]),
                "iou_delta": float(second["iou"]) - float(first["iou"]),
                **r,
            }
            for r in rows
        )
    return result


def run(out: Path, *, matched: bool = False) -> None:
    """Check all twelve compact fields across the original executions or the matched replay."""
    labels = references(DATA, Dataset(DATA / "starter"))
    inputs, records = {}, []
    if matched:
        raw = read_csv(BASE / "starter" / "fields.csv")
        book = {(r["roi"], r["policy"]): r for r in raw if r["seed"] == "0"}
        records.extend(recount(book, RUN / "ledger-starter", "matched", labels))
        inputs["starter"] = sha(BASE / "starter/result.json")
    else:
        raw = read_csv(BASE / "count" / "fields.csv")
        for run_id in REPEATS:
            book = {
                (r["roi"], r["policy"]): r
                for r in raw
                if r["run"] == run_id and r["pool"] == "compact" and r["stress"] == "False"
            }
            records.extend(
                recount(book, BASE / "count" / f"compact-{run_id}-starter", run_id, labels)
            )
        inputs["count"] = sha(BASE / "count/manifest.json")
    out.mkdir(exist_ok=False, parents=True)
    table(out / "edits.csv", records)
    dump(
        out / "manifest.json",
        {"sources": inputs, "outputs": {"edits.csv": sha(out / "edits.csv")}, "step": 4},
    )
    print(len(records), "edit rows verified against the two complete masks")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--matched", action="store_true")
    args = cli.parse_args()
    run(args.out, matched=args.matched)
