"""Compare purchased detector edits with both model and raw-intensity rankings."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
import scale_intensity as raw
import scale_votes as v
from common import DATA, PAPER, SAMPLES, dump, read_csv, read_json, require, sha, table
from field_replay import Dataset
from integrity import references
from scale_votes_score import tie_bounds

Row = dict[str, Any]
VOTES = PAPER / "study/scale-v1/votes"
DEFAULT = PAPER / "study/scale-v1/intensity"


def strongest(ranks: list[Row], fixed: int) -> Row:
    """Resolve both the ranking and any cutoff ties in favour of the initial image."""
    rows = sorted(ranks, key=lambda r: r["ranking"])
    best = max(r["best"] for r in rows)
    random = max(r["expected"] for r in rows)
    return {
        "best": best,
        "gain": fixed - best,
        "expected": random,
        "expected_gain": fixed - random,
        "winner": ";".join(r["ranking"] for r in rows if r["best"] == best),
    }


def compare(source: Path) -> tuple[list[Row], list[Row], list[Row]]:
    """Regenerate the frozen membership sets before reading the matching tracing."""
    seal = read_json(source / "sealed.json")

    base = read_json(VOTES / "manifest.json")
    require(base["inputs"] == seal["votes"], "Altered vote scores")

    locked = read_csv(source / "membership.csv")
    actions = raw.requested()
    support = raw.load_votes()
    refs = references(DATA, Dataset(DATA / "starter"))
    y = {(r["case"], r["terminal"]): r for r in read_csv(VOTES / "cases.csv")}
    learned: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
    for r in read_csv(VOTES / "rankings.csv"):
        key = r["case"], r["terminal"], r["direction"]
        learned[key].append(
            {"ranking": r["ranking"], "best": int(r["best"]), "expected": float(r["expected"])}
        )
    directions = []
    images = []
    reports = []
    with np.load(source / "frames.npz", allow_pickle=False) as data:
        for i, action in enumerate(actions):
            name, detector = action["case"], action["terminal"]
            stamped, options = raw.membership(support[name], action, data)
            require(
                [{k: str(a) for k, a in rr.items()} for rr in stamped]
                == locked[2 * i : 2 * i + 2],
                "Different ranked pixels",
            )
            prior = y[name, detector]
            key_data = {"case": name, "terminal": detector}
            label = refs[prior["roi"]]
            for direction, (region, flip, codes) in options.items():
                target = (label if direction == "addition" else ~label)[region]
                n = int(flip.sum())
                correct = int(np.count_nonzero(flip & target))
                extra = [
                    {
                        **key_data,
                        "direction": direction,
                        "ranking": k,
                        **tie_bounds(code, target, n),
                    }
                    for k, code in zip(raw.NAMES, codes, strict=True)
                ]
                baseline = learned[name, detector, direction]
                require(len(baseline) == 11 and len(extra) == 10, "Changed competing scores")
                first = strongest(baseline, correct)
                simple = strongest(extra, correct)
                combined = strongest(baseline + extra, correct)
                directions.append(
                    {
                        **key_data,
                        "direction": direction,
                        "quota": n,
                        "correct": correct,
                        "learned": first["best"],
                        "intensity": simple["best"],
                        **combined,
                    }
                )
                images.extend(extra)
            total = {
                k: sum(r[k] for r in directions[-2:])
                for k in (
                    "quota",
                    "correct",
                    "learned",
                    "intensity",
                    "best",
                    "gain",
                    "expected",
                    "expected_gain",
                )
            }
            require(
                total["learned"] == int(prior["best"])
                and total["correct"] == int(prior["correct"])
                and total["best"] >= max(total["learned"], total["intensity"]),
                "Mismatched overlap",
            )
            tp = int(prior["tp"]) - total["gain"]
            size = int(prior["paid"]) + int(prior["trace"])
            reports.append(
                {
                    **key_data,
                    **{k: prior[k] for k in ("specimen", "roi", "reason")},
                    "issued": int(prior["issued"]),
                    "fixed": int(prior["fixed"]),
                    "tp": int(prior["tp"]),
                    "alternative_tp": tp,
                    "iou": float(prior["iou"]),
                    "alternative_iou": tp / (size - tp),
                    **total,
                }
            )
    require(len(images) == 680 and len(reports) == 34, "Incomplete tests")
    return reports, directions, images


def groups(reports: list[Row]) -> list[Row]:
    """Keep condition, material and magnitude visible even when the average over fields differs."""
    result = []
    for terminal in v.PAID:
        for material in ("all", *SAMPLES):
            rows = [
                r
                for r in reports
                if r["terminal"] == terminal and (material == "all" or r["specimen"] == material)
            ]
            for group, data in {
                "requested": rows,
                "issued": [r for r in rows if r["issued"]],
                "issued_rescue": [r for r in rows if r["issued"] and r["fixed"]],
                "conflict": [r for r in rows if r["reason"] == "conflict"],
                "endpoint": [r for r in rows if r["reason"] != "conflict"],
            }.items():
                gain = [r["gain"] for r in data]
                fields = sorted({r["roi"] for r in data})
                result.append(
                    {
                        "terminal": terminal,
                        "specimen": material,
                        "group": group,
                        "cases": len(gain),
                        "fields": len(fields),
                        "wins": sum(x > 0 for x in gain),
                        "losses": sum(x < 0 for x in gain),
                        "ties": sum(x == 0 for x in gain),
                        "drop_max": sum(gain) - max(gain) if len(gain) > 1 else None,
                        "field_gain": fmean(
                            fmean(r["gain"] for r in data if r["roi"] == k) for k in fields
                        )
                        if fields
                        else None,
                        **{
                            k: sum(r[k] for r in data)
                            for k in (
                                "quota",
                                "correct",
                                "learned",
                                "intensity",
                                "best",
                                "gain",
                                "expected",
                                "expected_gain",
                            )
                        },
                    }
                )
    return result


def run(source: Path, out: Path) -> None:
    """Save all locations, competing scores and payment-specific totals."""
    require(not out.exists(), "Expected new scoring directory")
    reports, pools, features = compare(source)
    out.mkdir(parents=True)
    records = {
        "cases.csv": reports,
        "pools.csv": pools,
        "rankings.csv": features,
        "summary.csv": groups(reports),
    }
    for fn, rows in records.items():
        table(out / fn, rows)
    dump(
        out / "manifest.json",
        {
            "membership": sha(source / "sealed.json"),
            "scores": sha(VOTES / "manifest.json"),
            "outputs": {f: sha(out / f) for f in records},
        },
    )
    print("Attested", len(features), "new rankings and", len(reports), "reported comparisons")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=raw.OUTPUT)
    cli.add_argument("--out", type=Path, default=DEFAULT)
    args = cli.parse_args()
    run(args.source, args.out)
