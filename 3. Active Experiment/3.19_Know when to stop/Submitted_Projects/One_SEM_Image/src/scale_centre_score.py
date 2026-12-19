"""Verify the frozen midpoint policy and score alternative spatial assignments."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
import scale_centre as ce
from common import DATA, PAPER, dump, read_csv, read_json, require, sha, table
from field_replay import Dataset
from integrity import references
from scale_map import CELLS, digest_mask
from scale_slot_data import fold

Row = dict[str, Any]
STUDY = PAPER / "study/scale-v1"
REPORTS = (*ce.VARIANTS, "opposite")
MEANS = (
    "error",
    "dwell",
    "uniform_gain",
    "uniform_tp",
    "ceiling_tp",
    "best_tie_iou",
    "worst_tie_iou",
    "ceiling_iou",
    "centred_gain",
    "shared_wrong",
    "disagree",
    "radius",
    "pooled_radius",
    "global_radius",
    *(k + "_iou" for k in REPORTS),
)


def precision_limits(
    a: np.ndarray, b: np.ndarray, centre: np.ndarray, ties: np.ndarray, truth: np.ndarray
) -> tuple[int, int, int]:
    """Sharp lower and upper true positives over ties, then arbitrary quota assignments."""
    require(not (ties & ~(a ^ b)).any(), "Tie on a hard agreement")
    low = high = int((centre & ~ties & truth).sum())
    ceiling = int((a & b & truth).sum())
    for region in (a & ~b, b & ~a):
        size = int(region.sum())
        require(2 * int((centre & region).sum()) == size, "Incomplete direction")
        ceiling += min(size // 2, int((truth & region).sum()))
        cut = region & ties
        n = int(cut.sum())
        q = int((centre & cut).sum())
        require(not n or 0 < q < n, "No ambiguity at labelled tie")
        t = int((truth & cut).sum())
        low += max(0, q + t - n)
        high += min(q, t)
    return low, high, ceiling


def score(masks: dict[str, np.ndarray], y: np.ndarray) -> Row:
    """Verify equal amounts and both distances before using the tracing for that case."""
    a, b, m = (masks[name] for name in ("a", "b", "centre"))
    x = a ^ b
    disagree = int(x.sum())
    k = int(m.sum())
    require(
        y.shape == a.shape
        and y.dtype == bool
        and not ((m ^ a) & ~x).any()
        and not ((masks["pooled"] ^ a) & ~x).any()
        and (a ^ m).sum() * 2 == disagree == (b ^ m).sum() * 2
        and int(a.sum()) + int(b.sum()) == 2 * k
        and masks["native512"].sum() == b.sum()
        and all(masks[g].sum() == k for g in ("pooled", "rank256", "rank512", "global")),
        "Readout changed the midpoint constraints",
    )
    variants = {**masks, "opposite": m ^ x}
    traced = int(y.sum())
    require(traced > 0, "Empty reference")
    out: Row = {
        "traced": traced,
        "pixels": k,
        "disagree": disagree,
        "radius": disagree // 2,
        "error": abs(k - traced) * 100 / y.size,
        "miss": int(abs(k - traced) * 20 > y.size),
        "shared_wrong": int(((a ^ y) & ~x).sum()),
        "ties": int(masks["ties"].sum()),
    }
    for key in REPORTS:
        current = variants[key]
        tp = int((y & current).sum())
        count = int(current.sum())
        out[key + "_count"] = count
        out[key + "_tp"] = tp
        out[key + "_iou"] = tp / (count + traced - tp)
        if key in ("pooled", "global"):
            out[key + "_radius"] = max(int((current ^ w).sum()) for w in (a, b))
            out[key + "_agreements_changed"] = int(((current ^ a) & ~x).sum())

    low, high, ceiling = precision_limits(a, b, m, masks["ties"], y)
    require(
        out["opposite_tp"] + out["centre_tp"] == out["a_tp"] + out["b_tp"]
        and low <= out["centre_tp"] <= high <= ceiling
        and min(out["pooled_radius"], out["global_radius"]) >= out["radius"],
        "Invalid complementary count, tie range or Hamming distance",
    )
    out.update(
        uniform_tp=(out["a_tp"] + out["b_tp"]) / 2,
        uniform_gain=out["centre_tp"] - (out["a_tp"] + out["b_tp"]) / 2,
        ceiling_tp=ceiling,
        ceiling_iou=ceiling / (k + traced - ceiling),
        worst_tie_iou=low / (k + traced - low),
        best_tie_iou=high / (k + traced - high),
        centred_gain=out["centre_tp"] - out["pooled_tp"],
    )
    return out


def _check(source: Path) -> tuple[list[Row], bool]:
    """Match every stored mask to a unique acquisition and detector choice.

    Args:
        source: Directory containing the decisions and mask index.

    Returns:
        The two entries for each case and whether only starter fields are present.

    Raises:
        ValueError: A case or an observation path is missing or repeated.
    """
    tag = read_json(source / "sealed.json")

    only = tag["starter_only"]
    rows = read_csv(source / "index.csv")
    cases = read_json(DATA / "episodes.json")
    require(
        len(rows) == len({r["file"] for r in rows}) == tag["count"] == (24 if only else 266)
        and {(r["case"], r["path"]) for r in rows}
        == {
            (e["identifier"], path)
            for e in cases
            if e["standard"] or not only
            for path in ("first", "both")
        },
        "Mismatched or missing case",
    )
    return rows, only


def evaluate(source: Path) -> list[Row]:
    """Bind all hard masks to the original observations, training folds and actual decisions."""
    rows, only = _check(source)
    policies = ce.archived(starter_only=only)
    hard = {
        (r["case"], r["policy"]): r["mask"]
        for cohort in (["starter"] if only else ["starter", "stress"])
        for r in read_csv(STUDY / cohort / "fields.csv")
        if r["seed"] == "0"
    }
    cases = {e["identifier"]: e for e in read_json(DATA / "episodes.json")}
    truths = references(DATA, Dataset(DATA / "starter"))
    result = []
    for r in rows:
        key, label = r["case"], r["path"]
        e = cases[key]
        action = policies[key, label]
        chosen = policies[key, "conflict"]
        online = bool(chosen["purchase"] == (label == "both"))
        name = f"{int(e['views']['bse_low']['file_id'])}-{label}.bin"
        path = source / "masks" / name
        require(
            r["file"] == name
            and fold(e) == action["fold"]
            and (int(r["online"]) == int(online))
            and (
                not online
                or all(
                    action[k] == chosen[k]
                    for k in (
                        "before",
                        "after",
                        "image_ids",
                        "requested",
                        "cost_proxy",
                        "accepted",
                    )
                )
            ),
            "Changed exposure or assignment",
        )

        masks = ce.decode(path.read_bytes())
        prefix = "low_" if label == "first" else "both_"
        require(
            digest_mask(masks["a"]) == hard[key, prefix + "256"]
            and digest_mask(masks["b"]) == hard[key, prefix + "512"]
            and digest_mask(masks["centre"]) == r["digest"]
            and masks["centre"].mean() == action["prediction_fraction"],
            "Mask and original estimate differ",
        )
        result.append(
            {
                "case": key,
                "roi": e["roi"],
                "specimen": e["specimen"],
                "sem": e["sem"],
                "voltage": e["voltage"],
                "starter": e["standard"],
                "path": label,
                "online": online,
                "issued": action["accepted"],
                "dwell": action["cost_proxy"] / CELLS,
                **score(masks, truths[e["roi"]]),
            }
        )
    return result


def _means(rows: list[Row]) -> Row:
    """Summarise counts across attempts and weight each distinct field equally for errors.

    Args:
        rows: Measurements for the same policy and cohort.

    Returns:
        Raw counts and mean effects with equal weight per tracing.
    """
    groups: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        groups[r["roi"]].append(r)
    result: Row = {
        "n": len(rows),
        "fields": len(groups),
        "purchases": sum(r["path"] == "both" for r in rows),
        "misses": sum(r["miss"] for r in rows),
        "ties_split": sum(r["ties"] > 0 for r in rows),
    }
    for k in ("centred_gain", "uniform_gain"):
        for name, sign in (("better", 1), ("same", 0), ("worse", -1)):
            result[k + "_" + name] = sum(np.sign(r[k]) == sign for r in rows)
    for key in MEANS:
        result[key] = (
            fmean(fmean(r[key] for r in cells) for cells in groups.values()) if groups else None
        )
    return result


def summaries(rows: list[Row]) -> list[Row]:
    """Balance fields after averaging over settings, retaining unweighted counts."""
    results = []
    for name in ("starter", "stress"):
        data = [r for r in rows if r["starter"] == (name == "starter")]
        if not data:
            continue
        for spec in ["all", *sorted({r["specimen"] for r in data})]:
            for path in ("first", "both", "conflict"):
                panel = [
                    r
                    for r in data
                    if (spec == "all" or spec == r["specimen"])
                    and (r["online"] if path == "conflict" else path == r["path"])
                ]
                for pop in ("all", "issued"):
                    rows_out = [r for r in panel if pop == "all" or r["issued"]]
                    results.append(
                        {
                            "cohort": name,
                            "specimen": spec,
                            "path": path,
                            "population": pop,
                            "attempts": len(panel),
                            "invoice": _means(panel)["dwell"],
                            **_means(rows_out),
                        }
                    )
    return results


def run(source: Path, out: Path) -> None:
    """Publish a complete check of pixels, purchases, reports and location comparisons."""
    require(not out.exists(), "Expected new centre scoring folder")
    rows = evaluate(source)
    out.mkdir(parents=True)
    table(out / "cases.csv", rows)
    table(out / "summary.csv", summaries(rows))
    dump(
        out / "manifest.json",
        {
            "inputs": sha(source / "sealed.json"),
            "outputs": {f: sha(out / f) for f in ("cases.csv", "summary.csv")},
        },
    )
    print("Verified", len(rows), "mask sets and", len(rows) // 2, "unchanged online measurements")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=ce.OUTPUT)
    cli.add_argument("--out", type=Path, default=STUDY / "centre")
    args = cli.parse_args()
    run(args.source, args.out)
