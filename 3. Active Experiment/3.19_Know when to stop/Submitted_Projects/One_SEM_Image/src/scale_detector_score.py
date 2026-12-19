"""Separate changes in measured amount from rearrangement at fixed detector quotas."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from common import DATA, PAPER, dump, read_csv, read_json, require, sha, table
from field_replay import Dataset
from integrity import references
from scale_detector import OUTPUT, SIDES
from scale_map import CELLS, digest_mask, restore
from scale_slot_data import fold, price

STUDY = PAPER / "study/scale-v1"
DEFAULT = STUDY / "detectors"
Row = dict[str, Any]
REPORTS = ("bse", "se", "average", "both")
TESTS = ("uniform", "rank_bse", "rank_se", "ceiling")


def limits(i: int, b: int, s: int, traced: int, step: int, total: int = CELLS) -> Row:
    """Find the exact feasibility distances for scalar interpolation and cell reassignment."""
    require(
        step > 0
        and total >= step
        and total % step == 0
        and min(i, b, s, traced) >= 0
        and traced <= total
        and (i + b + s) * step <= total,
        "Invalid grid or count",
    )
    width = total // 20
    lower = max(0, (traced - width + step - 1) // step)
    upper = min(total // step, (traced + width) // step)
    require(lower <= upper, "Even an unrestricted mask cannot meet the tolerance on this grid")
    left, right = i, i + b + s
    nearest = min(right, max(left, (traced + step // 2) // step))
    gap = abs(traced - step * nearest)
    unanimous = max(0, left - upper, lower - right)
    require((gap > width) == (unanimous > 0), "Feasibility mismatch")
    scalar = max(0, step * (i + min(b, s)) - traced, traced - step * (i + max(b, s)))
    return {
        "agreed": i,
        "bse_only": b,
        "se_only": s,
        "min_cells": left,
        "max_cells": right,
        "scalar_min_pp": 100 * scalar / total,
        "scalar_fails": int(scalar > width),
        "dispute_min_pp": 100 * gap / total,
        "dispute_fails": int(gap > width),
        "unanimous_flips": unanimous,
    }


def _expected(occ: np.ndarray, code: np.ndarray, k: int) -> float:
    """Compute expected overlap if the remaining area is allocated uniformly among ties."""
    strict, tied = code == 1, code == 2
    need = k - int(strict.sum())
    pool = int(tied.sum())
    require(not np.any(code > 2) and 0 <= need <= pool, "Invalid ranking boundary")
    return float(occ[strict].sum()) + (need * int(occ[tied].sum()) / pool if need else 0)


def stratum(bits: np.ndarray, occ: np.ndarray) -> Row:
    """Value each placement at its own fixed quota in native true-positive pixels."""
    require(occ.shape == bits.shape and bits.ndim == 1, "Mismatched disputed cells")
    selected = (bits & 4) != 0
    k, n = int(selected.sum()), len(bits)
    true = int(occ.sum())
    actual = int(occ[selected].sum())
    ceiling = int(np.partition(occ, n - k)[n - k :].sum()) if k else 0
    scores = {
        "uniform": k * true / n if n else 0.0,
        "rank_bse": _expected(occ, (bits >> 3) & 3, k),
        "rank_se": _expected(occ, (bits >> 5) & 3, k),
        "ceiling": ceiling,
    }
    require(
        actual <= ceiling and all(0 <= v <= ceiling + 1e-8 for v in scores.values()),
        "Placement exceeds its quota ceiling",
    )
    return {
        "size": n,
        "quota": k,
        "max_swaps": min(k, n - k),
        "traced_pixels": true,
        "actual": actual,
        **scores,
    }


def assess(bits: np.ndarray, reference: np.ndarray) -> tuple[Row, list[Row]]:
    """Check all agreements, trace exact native supports and score the fixed reports."""
    side = bits.shape[0]
    full = reference.shape[0]
    require(
        bits.dtype == np.uint8
        and bits.shape == (side, side)
        and not np.any(bits & 128)
        and reference.dtype == bool
        and reference.shape == (full, full)
        and full % side == 0,
        "Invalid detector grids",
    )
    scale = full // side
    occ = reference.reshape(side, scale, side, scale).sum(axis=(1, 3), dtype=np.int64)
    t = int(occ.sum())
    b, s, f = ((bits & k) != 0 for k in (1, 2, 4))
    require(np.all((bits[b == s] == 0) | (bits[b == s] == 7)), "Invalid agreement")
    parts = [stratum(bits[d], occ[d]) for d in (b & ~s, s & ~b)]
    step = scale**2
    i = int((s & b).sum())
    keep = sum(r["quota"] for r in parts)
    change2 = 2 * keep - sum(r["size"] for r in parts)
    require(
        2 * int(f.sum()) - int(s.sum()) - int(b.sum()) == change2
        and int(f.sum()) == i + keep
        and int(occ[f].sum()) == int(occ[b & s].sum()) + sum(r["actual"] for r in parts),
        "Count decomposition failed",
    )
    row: Row = {
        "traced": t,
        **limits(i, parts[0]["size"], parts[1]["size"], t, step, full**2),
        "max_swaps": sum(r["max_swaps"] for r in parts),
        "change_pp": 50 * step * change2 / (full**2),
    }
    for label, mask in zip(("bse", "se", "both"), (b, s, f), strict=True):
        count = step * int(mask.sum())
        tp = int(occ[mask].sum())
        row[label + "_pp"] = 100 * count / (full**2)
        row[label + "_iou"] = tp / (t + count - tp) if count + t else 1.0
    row["average_pp"] = (row["bse_pp"] + row["se_pp"]) / 2
    for label in REPORTS:
        error = abs(row[label + "_pp"] - 100 * t / (full**2))
        row[label + "_error"] = error
        row[label + "_miss"] = int(error > 5)
    for name in TESTS:
        row["over_" + name] = sum(r["actual"] - r[name] for r in parts)
    return row, parts


def _sealed(source: Path) -> tuple[list[Row], dict[int, np.ndarray]]:
    """Match both decision grids to their acquisition records.

    Args:
        source: Folder of saved detector decisions.

    Returns:
        The index and the decision maps grouped by grid side.

    Raises:
        ValueError: A field is missing or the recorded grid size differs from the masks.
    """
    tag = read_json(source / "sealed.json")

    rows = read_csv(source / "index.csv")
    n = 12 if tag["starter_only"] else 133
    require(
        len(rows) == tag["count"] == 2 * n
        and {(int(r["side"]), int(r["position"])) for r in rows}
        == {(side, i) for i in range(n) for side in SIDES},
        "Incomplete detector index",
    )
    with np.load(source / "decisions.npz", allow_pickle=False) as pack:
        arrays = {g: pack[f"grid{g}"] for g in SIDES}
    require(all(x.shape == (n, g, g) for g, x in arrays.items()), "Incomplete grid pack")
    return rows, arrays


def evaluate(source: Path) -> tuple[list[Row], list[Row]]:
    """Bind the SE-only and rank controls to previously replayed masks and charges."""
    records, bits = _sealed(source)
    compact = len(records) == 24
    cases = [e for e in read_json(DATA / "episodes.json") if e["standard"] or not compact]
    old = {
        (r["case"], r["policy"]): r
        for phase in (["starter"] if compact else ["starter", "stress"])
        for r in read_csv(STUDY / phase / "fields.csv")
        if r["seed"] == "0"
    }
    refs = references(DATA, Dataset(DATA / "starter"))
    rows = []
    strata: list[Row] = []
    for r in records:
        g, index = int(r["side"]), int(r["position"])
        e = cases[index]
        require(
            e["identifier"] == r["case"]
            and r["fold"] == fold(e)
            and all(int(r[v + "_id"]) == e["views"][v + "_low"]["file_id"] for v in ("bse", "se"))
            and abs(float(r["cost_proxy"]) / CELLS - float(price(e, "both"))) < 1e-12,
            "Unpaired detector observations",
        )
        grid = bits[g][index]
        for j, label in enumerate(("bse", "se", "both")):
            digest = digest_mask(restore((grid & (1 << j)) != 0))
            require(digest == r[label + "_mask"], "Bad detector mask")
            if label != "se":
                prior = old[(r["case"], f"{'low' if j == 0 else 'both'}_{g}")]
                require(digest == prior["mask"], "Mismatch against original replay")
        info = {
            "case": r["case"],
            "side": g,
            "roi": e["roi"],
            "specimen": e["specimen"],
            "sem": e["sem"],
            "voltage": e["voltage"],
            "starter": e["standard"],
            "paid_us": float(price(e, "both")),
        }
        result, parts = assess(grid, refs[e["roi"]])
        rows.append({**info, **result})
        strata.extend(
            {**info, "dispute": label, **part}
            for label, part in zip(("bse", "se"), parts, strict=True)
        )
    return rows, strata


def _field(rows: list[Row], name: str) -> float:
    """Average within each traced field before averaging across fields."""
    by_roi: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_roi[r["roi"]].append(r[name])
    return fmean(fmean(v) for v in by_roi.values())


def _summary(rows: list[Row]) -> Row:
    """Report raw misses alongside field-balanced errors and dwell.

    Args:
        rows: Detector comparisons for one cohort.

    Returns:
        Area errors, paired differences, acquisition dwell and raw failure counts.
    """
    data: Row = {
        "n": len(rows),
        "fields": len({r["roi"] for r in rows}),
        "paid_us": _field(rows, "paid_us"),
    }
    for label in REPORTS:
        data[label + "_mae"] = _field(rows, label + "_error")
        data[label + "_misses"] = sum(r[label + "_miss"] for r in rows)
    data["replace_gain"] = data["bse_mae"] - data["se_mae"]
    data["pool_gain"] = data["se_mae"] - data["both_mae"]
    return data


def summarize(rows: list[Row]) -> Row:
    """Give each physical field one vote for each rate and retain raw case counts."""
    data = _summary(rows)
    for label in ("bse", "se", "both"):
        data[label + "_iou"] = _field(rows, label + "_iou")
    data["better"] = int(
        all(
            data["both_mae"] < data[k + "_mae"] and data["both_misses"] <= data[k + "_misses"]
            for k in REPORTS[:-1]
        )
    )
    for k in ("scalar_fails", "dispute_fails"):
        data[k] = sum(r[k] for r in rows)
    for name in TESTS:
        k = "over_" + name
        data[k] = _field(rows, k)
        data[k + "_wins"] = sum(r[k] > 1e-8 for r in rows)
        data[k + "_losses"] = sum(r[k] < -1e-8 for r in rows)
    return data


def cohorts(rows: list[Row]) -> dict[str, list[Row]]:
    """Match both short dwell bills and exclude unmatched field-instrument pairs."""
    match = {(r["roi"], r["sem"], r["voltage"]): r for r in rows}
    require(len(match) == len(rows), "Duplicate field setting")
    base = {"starter": [r for r in rows if r["starter"]]}
    if len(rows) == 12:
        return base
    base["stress"] = [r for r in rows if not r["starter"]]
    keys = sorted((f, m) for f, m, v in match if v == 5000 and (f, m, 20000) in match)
    require(
        len(keys) == 41
        and all(match[f, m, 5000]["paid_us"] == match[f, m, 20000]["paid_us"] for f, m in keys),
        "Unmatched exposure prices",
    )
    for v in (5000, 20000):
        base[f"pair{v // 1000}"] = [match[f, m, v] for f, m in keys]
    return base


def groupings(rows: list[Row]) -> list[Row]:
    """Break each matched comparison down by training grid, microscope and specimen."""
    out = []
    for g in SIDES:
        for name, part in cohorts([r for r in rows if r["side"] == g]).items():
            out.append(
                {"panel": name, "side": g, "group": "all", "value": "all", **summarize(part)}
            )
            for group in ("specimen", "sem"):
                for value in sorted({r[group] for r in part}):
                    subset = [r for r in part if r[group] == value]
                    out.append(
                        {
                            "panel": name,
                            "side": g,
                            "group": group,
                            "value": value,
                            **summarize(subset),
                        }
                    )
    return out


def midpoints(rows: list[Row]) -> list[Row]:
    """Keep the original trigger unchanged and pool the issued percentages over grids."""
    by_case: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        by_case[r["case"]].append(r)
    out = []
    for case, (a, b) in by_case.items():
        require(
            [a["side"], b["side"]] == list(SIDES) and a["traced"] == b["traced"],
            "Unpaired response",
        )
        row = {
            k: a[k] for k in ("roi", "specimen", "sem", "voltage", "starter", "paid_us", "traced")
        }
        row["case"] = case
        row["requested"] = int(abs(a["bse_pp"] - b["bse_pp"]) > 10)
        for label in REPORTS:
            midpoint = (a[label + "_pp"] + b[label + "_pp"]) / 2
            err = abs(midpoint - 100 * row["traced"] / CELLS)
            row[label + "_pp"] = midpoint
            row[label + "_error"] = err
            row[label + "_miss"] = int(err > 5)
        out.append(row)
    if len(out) == 133:
        issued = {
            r["case"]: r
            for r in read_csv(STUDY / "stop-stress/fields.csv")
            if r["policy"] == "conflict_forced"
        }
        purchases = {r["case"] for r in out if r["requested"]}
        require(
            purchases == {k for k, r in issued.items() if r["purchase"] == "True"}
            and len(purchases) == 15,
            "Purchases changed",
        )
        for r in out:
            if r["case"] in purchases:
                require(
                    r["both_error"] == float(issued[r["case"]]["error_pp"]),
                    "Recovered report changed",
                )
    return out


def run(source: Path, out: Path) -> None:
    """Publish checksummed comparisons with both scalar and integer feasibility limits."""
    require(not out.exists(), "Expected new detector result directory")
    rows, parts = evaluate(source)
    paired = midpoints(rows)
    groups = groupings(rows)
    panels = cohorts(paired)
    if len(paired) == 133:
        panels["purchased"] = [r for r in paired if r["requested"]]
    out.mkdir(parents=True)
    exports = {
        "cases": rows,
        "strata": parts,
        "summary": groups,
        "paired": paired,
        "averages": [{"panel": k, **_summary(v)} for k, v in panels.items()],
    }
    for name, data in exports.items():
        table(out / (name + ".csv"), data)
    dump(
        out / "manifest.json",
        {
            "input": sha(source / "sealed.json"),
            "tables": {name: sha(out / (name + ".csv")) for name in exports},
        },
    )
    print("Verified detector reports", len(rows), "and region-by-setting pairs", len(paired))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=OUTPUT)
    cli.add_argument("--out", type=Path, default=DEFAULT)
    args = cli.parse_args()
    run(args.source, args.out)
