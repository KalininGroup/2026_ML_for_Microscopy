"""Verify the sealed grid replay, then score area, foreground overlap and targeted spending."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import math
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from common import DATA, check_files, dump, read_csv, read_json, require, sha, table
from controller import HIGH, LOW, SE
from field_replay import Dataset
from integrity import references
from prediction_data import mask_bytes
from scale_map import (
    BASE,
    CELLS,
    CONFIG,
    FINE,
    SEEDS,
    TOLERANCE,
    difference,
    digest_mask,
    order,
    routes,
)
from scale_replay import panels
from score import flatten, iou, stress_table, summarize

Row = dict[str, Any]


def labels(*, standard: bool, crossed: bool) -> set[tuple[str, int]]:
    """Enumerate exactly the reports required for every individual field."""
    sides = CONFIG["train_sides"] if standard else (BASE, FINE)
    masks = {f"{kind}_{side}" for side in sides for kind in ("low", "both", "long")}
    if standard and crossed:
        masks.update(f"train_{t}_grid_{s}_tile_{b}" for t, s, b in routes() if t != s or b)
    solo = {"count_256", "locate_256", "locate_512", *(f"mean_{s}" for s in sides)}
    solo.update(
        f"buy{k}_{cue}" if standard else f"half_{cue}"
        for k in (CONFIG["gate_budget"] if standard else [0])
        for cue in CONFIG["ranking"]
    )
    return {(r, 0) for r in solo | masks} | (
        {(r, k) for r in masks for k in SEEDS} if standard else set()
    )


@lru_cache(maxsize=32)
def load_mask(folder: Path, digest: str) -> np.ndarray:
    """Reconstruct and verify one recorded Boolean mask."""
    require(
        len(digest) == 64 and all(t in "0123456789abcdef" for t in digest), "Invalid mask name"
    )
    raw = mask_bytes(folder, digest)
    require(len(raw) == CELLS // 8 and hashlib.sha256(raw).hexdigest() == digest, "Damaged mask")
    out = np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).reshape(1024, 1024).astype(bool)
    out.setflags(write=False)
    return out


def evaluate(folder: Path) -> tuple[list[Row], bool, dict[str, Row], list[list[Row]]]:
    """Rebuild the expected request universe and score a sealed inventory against the starter."""
    load_mask.cache_clear()
    doc = read_json(folder / "sealed.json")
    require(
        set(doc["outputs"]) == {"priorities.csv", "reports.json", "calibration.json"}
        and doc["cohort"] in {"starter", "stress"},
        "Modified ledger",
    )
    check_files(folder, doc["outputs"], set(doc["outputs"]))
    standard = doc["cohort"] == "starter"
    groups = panels(read_json(DATA / "episodes.json"), standard=standard)
    entries = {e["identifier"]: e for g in groups for e in g}
    expected = labels(standard=standard, crossed=doc["crossed"])
    records = read_json(folder / "reports.json")
    mask_keys = sorted({r["mask"] for r in records if r["mask"]})
    require(
        len(records) == len(entries) * len(expected) == doc["n"]
        and {(r["case"], r["policy"], r["seed"]) for r in records}
        == {(c, k, i) for c in entries for k, i in expected}
        and doc["masks"] == len(mask_keys)
        and hashlib.sha256("\n".join(mask_keys).encode()).hexdigest() == doc["mask_index"],
        "Incomplete reports",
    )
    priorities = read_csv(folder / "priorities.csv")
    require(
        len(priorities) == len(entries) and {r["case"] for r in priorities} == set(entries),
        "Priorities missing",
    )
    parsed = {}
    for r in priorities:
        e = entries[r["case"]]
        require(
            e["roi"] == r["roi"]
            and e["specimen"] == r["specimen"]
            and float(r["initial_us"]) == float(e["views"][LOW]["dwell_s"]) * 1e6
            and float(r["upgrade_us"]) == float(e["views"][HIGH]["dwell_s"]) * 1e6,
            "Priority or price mismatch",
        )
        parsed[r["case"]] = {
            k: float(v) if k in (*CONFIG["ranking"], "enter_pp", "leave_pp", "cancelled_pp") else v
            for k, v in r.items()
        }
    refs = references(DATA, Dataset(DATA / "starter"))
    for row in records:
        score_one(folder, row, entries[row["case"]], refs[row["roi"]])
    for case in entries:
        current = {r["policy"]: r for r in records if r["case"] == case and r["seed"] == 0}
        dif = difference(
            load_mask(folder, current["low_256"]["mask"]),
            load_mask(folder, current["low_512"]["mask"]),
        )
        require(all(v == parsed[case][k] for k, v in dif.items()), "Different priority inputs")
        result = current["mean_256"]["prediction_fraction"]
        for name, cells in (("count_256", BASE**2), ("locate_256", CELLS), ("locate_512", CELLS)):
            require(
                current[name]["prediction_fraction"] == math.floor(result * cells + 0.5) / cells,
                "Bad pixel count",
            )
    return records, standard, parsed, groups


def score_one(folder: Path, r: Row, e: Row, reference: np.ndarray) -> None:
    """Independently verify one bill, reference and issued fraction."""
    name = r["policy"]
    seq = r["requested"]
    if name.startswith(("both_", "se_only_")):
        require(seq == [LOW, SE], "Missing short detector")
    elif name.startswith("long_"):
        require(seq == [LOW, HIGH], "Missing long observation")
    elif name.startswith(("buy", "half")):
        require(seq in ([LOW], [LOW, HIGH]), "Unexpected extra purchase")
    else:
        require(seq == [LOW], "Wrong initial payment")
    payments = [e["views"][v] for v in seq]
    require(
        r["image_ids"] == [x["file_id"] for x in payments]
        and all(r[k] == e[k] for k in ("specimen", "roi", "sem", "voltage"))
        and r["accepted"] is True
        and abs(r["cost_proxy"] - math.fsum(float(x["dwell_s"]) * 1e6 * CELLS for x in payments))
        < 1e-7
        and 0 <= r["prediction_fraction"] <= 1,
        "Charge or identity mismatch",
    )
    p = r["prediction_fraction"]
    truth = float(reference.mean())
    signed = 100 * (p - truth)
    area_fp = area_fn = overlap = None
    if not name.startswith("mean_"):
        pixels = load_mask(folder, r["mask"])
        require(p == float(pixels.mean()) and digest_mask(pixels) == r["mask"], "Mask count")
        area_fp = 100 * float((pixels & ~reference).mean())
        area_fn = 100 * float((~pixels & reference).mean())
        require(signed == area_fp - area_fn, "Signed error mismatch")
        overlap = iou(pixels, reference)
    else:
        require(not r["mask"], "Direct area cannot supply a mask")
    r.update(
        reference_fraction=truth,
        signed_pp=signed,
        error_pp=abs(signed),
        miss=abs(signed) > TOLERANCE,
        iou=overlap,
        excess_pp=area_fp,
        missed_pp=area_fn,
        simultaneous_us=(
            max(float(x["dwell_s"]) * 1e6 for x in payments)
            if SE in seq
            else r["cost_proxy"] / CELLS
        ),
    )


def metrics(rows: list[Row], *, standard: bool) -> list[Row]:
    """Apply the unaltered organiser's scorer and keep seed and field weighting separate."""

    def display(r: Row) -> Row:
        """Extend each row by the maximum of individual errors under that policy."""
        group = r["specimen"]
        q = [
            x
            for x in chunk
            if x["policy"] == r["policy"] and (group == "macro" or x["specimen"] == group)
        ]
        if not standard and r["roi"] != "aggregate":
            q = [x for x in q if x["roi"] == r["roi"]]
        return {
            **r,
            "seed": idx,
            "miss_count": sum(x["miss"] for x in q),
            "worst_pp": max(x["error_pp"] for x in q),
        }

    all_summaries: list[Row] = []
    for idx in sorted({r["seed"] for r in rows}):
        chunk = [r for r in rows if r["seed"] == idx]
        summary = flatten(chunk, summarize(chunk, TOLERANCE)) if standard else stress_table(chunk)
        all_summaries.extend(display(r) for r in summary)
    return all_summaries


def allocations(
    prices: list[Decimal], kinds: list[str], chosen: set[int], *, same_kind: bool
) -> list[tuple[int, ...]]:
    """Enumerate all subsets having the same price and count, optionally within field kind."""
    require(
        2 <= len(prices) == len(kinds) <= 4
        and all(i in range(len(prices)) for i in chosen)
        and all(x.is_finite() and x > 0 for x in prices),
        "Bad placement data",
    )
    budget = sum(prices[i] for i in chosen)
    block = sorted(kinds[i] for i in chosen)
    matches = [
        q
        for q in itertools.combinations(range(len(prices)), len(chosen))
        if sum(prices[i] for i in q) == budget
        and (not same_kind or sorted(kinds[i] for i in q) == block)
    ]
    require(tuple(sorted(chosen)) in matches, "Identity not matched")
    return matches


def outcomes(
    panel: list[Row],
    book: dict[tuple[str, str], Row],
    priorities: dict[str, Row],
    cue: str,
    k: int,
    *,
    same_kind: bool,
) -> tuple[Row, list[Row]]:
    """Verify an observed assignment and generate the exact choices under the same exposure."""
    rows = [priorities[e["identifier"]] for e in panel]
    selected, tied = order(rows, cue, k)
    chosen = {i for i, e in enumerate(panel) if e["roi"] in selected}
    label = f"buy{k}_{cue}" if panel[0]["standard"] else f"half_{cue}"
    cases = [e["identifier"] for e in panel]
    prices = [Decimal(str(e["views"][HIGH]["dwell_s"])) for e in panel]
    kinds = ["Overview" if "_Overview_" in e["roi"] else "Detail" for e in panel]
    options = allocations(prices, kinds, chosen, same_kind=same_kind)
    low = [book[c, "low_256"] for c in cases]
    high = [book[c, "long_256"] for c in cases]
    for i, c in enumerate(cases):
        record = book[c, label]
        base = high[i] if i in chosen else low[i]
        require(
            all(
                record[key] == base[key]
                for key in ("requested", "mask", "cost_proxy", "prediction_fraction")
            )
            and record["priority"] == rows[i][cue]
            and record["cutoff_tie"] == tied,
            "Wrong rank or readout",
        )
    candidates = []
    for choice in options:
        trial = [high[i] if i in choice else low[i] for i in range(len(panel))]
        candidates.append(
            {
                "choice": choice,
                "mae_pp": fmean(x["error_pp"] for x in trial),
                "iou": fmean(x["iou"] for x in trial),
                "wrong": sum(x["miss"] for x in trial),
                "us": fmean(x["cost_proxy"] / CELLS for x in trial),
            }
        )
    actual = candidates[options.index(tuple(sorted(chosen)))]
    require(all(abs(x["us"] - actual["us"]) < 1e-12 for x in candidates), "Unmatched cost")
    summary = {
        "specimen": panel[0]["specimen"],
        "sem": panel[0]["sem"],
        "voltage": panel[0]["voltage"],
        "cue": cue,
        "k": k,
        "rule": "within_kind" if same_kind else "uniform",
        "regions": len(panel),
        "chosen": "|".join(sorted(selected)),
        "overviews": sum(kinds[i] == "Overview" for i in chosen),
        "placements": len(options),
        "tied": tied,
        "us": actual["us"],
        "mae_pp": actual["mae_pp"],
        "uniform_pp": fmean(x["mae_pp"] for x in candidates),
        "gain_pp": fmean(x["mae_pp"] for x in candidates) - actual["mae_pp"],
        "wrong": actual["wrong"],
        "uniform_wrong": fmean(x["wrong"] for x in candidates),
        "rescues": sum(low[i]["miss"] and not high[i]["miss"] for i in chosen),
        "induced": sum(not low[i]["miss"] and high[i]["miss"] for i in chosen),
        "iou": actual["iou"],
        "uniform_iou": fmean(x["iou"] for x in candidates),
    }
    return summary, candidates


def compare(
    rows: list[Row], groups: list[list[Row]], priorities: dict[str, Row], *, standard: bool
) -> tuple[list[Row], list[Row]]:
    """Compute each exact uniform mean. Combine the three standard folds by Cartesian product."""
    book = {(r["case"], r["policy"]): r for r in rows if not r["seed"]}
    results: list[Row] = []
    combined: list[Row] = []
    for same, cue in itertools.product((False, True), CONFIG["ranking"]):
        for size in CONFIG["gate_budget"] if standard else [-1]:
            comps = []
            for g in groups:
                k = size if standard else round(len(g) / 2)
                comps.append(outcomes(g, book, priorities, cue, k, same_kind=same))
            results.extend(a for a, _ in comps)
            actual = fmean(x["mae_pp"] for x, _ in comps)
            scores = (
                [
                    fmean(m["mae_pp"] for m in plan)
                    for plan in itertools.product(*(choices for _, choices in comps))
                ]
                if standard
                else []
            )
            avg = fmean(x["uniform_pp"] for x, _ in comps)
            require(
                not scores or math.isclose(fmean(scores), avg, abs_tol=1e-13), "Placement mean"
            )
            combined.append(
                {
                    "cue": cue,
                    "k": size,
                    "rule": "within_kind" if same else "uniform",
                    "panels": len(comps),
                    "variable": sum(len(c) > 1 for _, c in comps),
                    "mae_pp": actual,
                    "uniform_pp": avg,
                    "gain_pp": avg - actual,
                    "placements": len(scores) if scores else None,
                    "as_good": sum(x <= actual + 1e-12 for x in scores) if scores else None,
                    "min_pp": min(scores) if scores else None,
                    "max_pp": max(scores) if scores else None,
                    "iou": fmean(x["iou"] for x, _ in comps),
                    "uniform_iou": fmean(x["uniform_iou"] for x, _ in comps),
                    "wrong": sum(x["wrong"] for x, _ in comps),
                    "uniform_wrong": sum(x["uniform_wrong"] for x, _ in comps),
                    "rescues": sum(x["rescues"] for x, _ in comps),
                    "induced": sum(x["induced"] for x, _ in comps),
                    "us": fmean(x["us"] for x, _ in comps),
                }
            )
    return results, combined


def effect(rows: list[Row]) -> list[Row]:
    """Identify corrections and newly wrong cases without treating repeated fields as new ones."""
    index = {(r["case"], r["policy"]): r for r in rows if r["seed"] == 0}
    out = []
    for case in sorted({r["case"] for r in rows}):
        for a, b in (
            ("low_256", "low_512"),
            ("both_256", "low_512"),
            ("low_256", "both_256"),
            ("low_512", "both_512"),
            ("locate_256", "locate_512"),
            ("low_256", "long_256"),
            ("low_512", "long_512"),
        ):
            x, y = index[case, a], index[case, b]
            out.append(
                {
                    "case": case,
                    "roi": x["roi"],
                    "specimen": x["specimen"],
                    "sem": x["sem"],
                    "voltage": x["voltage"],
                    "from": a,
                    "to": b,
                    "before": x["error_pp"],
                    "after": y["error_pp"],
                    "gain_pp": x["error_pp"] - y["error_pp"],
                    "iou_gain": y["iou"] - x["iou"],
                    "rescued": int(x["miss"] and not y["miss"]),
                    "induced": int(not x["miss"] and y["miss"]),
                }
            )
    return out


def verdict(stats: list[Row], ranks: list[Row]) -> Row:
    """Evaluate the two locked tests even when neither proposal improves the benchmark."""
    index = {r["policy"]: r for r in stats if r["specimen"] == "macro" and r["seed"] == 0}
    x, y = index["low_512"], index["both_256"]
    area = x["accepted"] == 12 and x["wrong"] == 0 and x["mae_pp"] <= y["mae_pp"]
    reviews = [r for r in ranks if r["rule"] == "uniform" and r["k"] == CONFIG["primary_budget"]]
    require(len(reviews) == len(CONFIG["ranking"]), "Missing ranking control")
    net = next(r for r in reviews if r["cue"] == "net")
    better = (
        net["mae_pp"] < net["uniform_pp"]
        and net["wrong"] <= net["uniform_wrong"]
        and all(
            net["mae_pp"] < r["mae_pp"] and net["wrong"] <= r["wrong"]
            for r in reviews
            if r["cue"] != "net"
        )
    )
    return {
        "area_substitution": area,
        "mask_substitution": area and x["iou"] >= y["iou"],
        "net_beats_placement_controls": better,
        "net_beats_both_single_view_maes": all(
            net["mae_pp"] < index[name]["mae_pp"] for name in ("low_256", "low_512")
        ),
        "primary_mae_gain": y["mae_pp"] - x["mae_pp"],
        "primary_iou_gain": x["iou"] - y["iou"],
        "location_iou_gain": index["locate_512"]["iou"] - index["locate_256"]["iou"],
    }


def score(folder: Path, out: Path) -> None:
    """Publish a complete official and matched-control score set without touching predictions."""
    rows, standard, pr, groups = evaluate(folder)
    stats = metrics(rows, standard=standard)
    panels_out, rank = compare(rows, groups, pr, standard=standard)
    decisions = verdict(stats, rank) if standard else {}
    out.mkdir(exist_ok=False, parents=True)
    table(out / "metrics.csv", stats)
    table(out / "changes.csv", effect(rows))
    table(out / "allocations.csv", panels_out)
    table(out / "ranking.csv", rank)
    table(
        out / "fields.csv",
        [
            {
                **r,
                "requested": ";".join(r["requested"]),
                "image_ids": ";".join(map(str, r["image_ids"])),
            }
            for r in rows
        ],
    )
    dump(
        out / "result.json",
        {
            "cohort": "starter" if standard else "stress",
            "ledger": sha(folder / "sealed.json"),
            "outputs": {f.name: sha(f) for f in out.glob("*.csv")},
            "criteria": decisions,
        },
    )
    print(len(rows), "reports verified.", decisions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ledger", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    arg = cli.parse_args()
    score(arg.ledger, arg.out)
