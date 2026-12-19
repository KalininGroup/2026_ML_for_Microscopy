"""Account for model training and single-image processing independently of SEM dwell."""

from __future__ import annotations

import argparse
import itertools
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from typing import Any

from common import PAPER, dump, read_csv, read_json, require, sha, table
from controller import HIGH, LOW, SE
from scale_map import CONFIG, SEEDS, routes

Row = dict[str, Any]
RUN = PAPER / "runs/scale-v1"
REPORT = PAPER / "study/scale-v1/compute"


def training(fits: list[Row]) -> list[Row]:
    """Summarise the 27 outer fits separately from the nine single-specimen calibrators."""
    report = []
    expected = [(s, "outer", CONFIG["folds"]) for s in sorted(CONFIG["train_sides"])]
    expected.append((CONFIG["baseline_side"], "calibration", CONFIG["calibration_folds"]))
    require(len(fits) == 36 and len({r["device"] for r in fits}) == 1, "Training inventory")
    for side, kind, folds in expected:
        subset = [r for r in fits if r["side"] == side and r["train"] in folds]
        require(
            {(v["train"], v["seed"]) for v in subset} == set(itertools.product(folds, SEEDS))
            and len(subset) == len(folds) * len(SEEDS)
            and all(
                r["images"] == len(r["train"]) * 16
                and r["pixels_per_update"] == 8 * side**2
                and 0 < float(r["seconds"]) < math.inf
                and int(r["peak_bytes"]) > 0
                for r in subset
            ),
            "Training side, sample count or timing changed",
        )
        times = [r["seconds"] for r in subset]
        report.append(
            {
                "role": kind,
                "training_side": side,
                "fits": len(subset),
                "image_pixels_per_update": 8 * side**2,
                "megapixels_per_fit": 384 * 8 * side**2 / 1e6,
                "seconds_min": min(times),
                "seconds_median": median(times),
                "seconds_max": max(times),
                "seconds_total": math.fsum(times),
                "peak_allocated_gib_max": max(r["peak_bytes"] for r in subset) / 2**30,
            }
        )
    return report


def stages(observations: list[Row]) -> tuple[list[Row], list[Row]]:
    """Keep the repeated condition and inner fold costs out of the starter timings."""
    times: dict[tuple[int, int, int], dict[str, float]] = defaultdict(dict)
    masks: dict[str, dict[tuple[int, str], float]] = defaultdict(dict)
    cases: dict[str, str] = {}
    for r in observations:
        if str(r["starter"]) != "True" or r["fold"] not in CONFIG["folds"]:
            continue
        t, g, b = (int(r[k]) for k in ("train", "grid", "tile"))
        value = float(r["milliseconds"])
        k = r["case"]
        require(
            0 < value < math.inf and r["fold"] == cases.setdefault(k, r["fold"]),
            "Nonpositive latency or ambiguous case",
        )
        if r["view"] == LOW:
            batch = times[t, g, b]
            require(k not in batch, "Duplicate timing for a short BSE image")
            batch[k] = value
        if t == g and b == 0:
            tag = t, r["view"]
            require(tag not in masks[k], "Duplicate matching timing")
            masks[k][tag] = value
    require(
        set(times) == set(routes())
        and len(cases) == 12
        and all(list(cases.values()).count(f) == 4 for f in CONFIG["folds"])
        and all(set(batch) == set(cases) for batch in times.values())
        and set(cases) == set(masks)
        and all(
            set(batch) == set(itertools.product(CONFIG["train_sides"], (LOW, SE, HIGH)))
            for batch in masks.values()
        ),
        "Missing matched timings",
    )
    grids = []
    for (t, g, b), records in sorted(times.items()):
        chunks = (g // b) ** 2 if b else 1
        grids.append(
            {
                "training_side": t,
                "prediction_side": g,
                "tile_side": b,
                "tiles": chunks,
                "fields": len(records),
                "forward_calls_per_image": len(SEEDS) * chunks,
                "median_ms": median(records.values()),
                "mean_ms": fmean(records.values()),
                "min_ms": min(records.values()),
                "max_ms": max(records.values()),
            }
        )
    paths: dict[str, list[tuple[int, str]]] = {}
    for t in sorted(CONFIG["train_sides"]):
        paths[f"low_{t}"] = [(t, LOW)]
        paths[f"both_{t}"] = [(t, LOW), (t, SE)]
        # This fixed purchase always pays for both frames, but scores only the second.
        paths[f"long_{t}"] = [(t, HIGH)]
    paths["locate_256"] = [(256, LOW)]
    paths["locate_512"] = [(256, LOW), (512, LOW)]
    matched = []
    for name, schedule in paths.items():
        durations = [math.fsum(batch[pair] for pair in schedule) for batch in masks.values()]
        matched.append(
            {
                "policy": name,
                "fields": len(durations),
                "distinct_views": len({LOW} | {k[1] for k in schedule}),
                "processed_views": len({k[1] for k in schedule}),
                "forward_calls": len(SEEDS) * len(schedule),
                "median_map_ms": median(durations),
                "mean_map_ms": fmean(durations),
                "min_map_ms": min(durations),
                "max_map_ms": max(durations),
            }
        )
    return grids, matched


def timing_source(folder: Path) -> Row:
    """Resolve the full timing manifest even in the smaller offline bank."""
    bank = read_json(folder / "complete.json")
    if "full_bank_sha256" in bank:
        full = folder / "full-bank-manifest.json"
        require(bank["count"] == 204, "Unexpected number of exported maps")
        bank = read_json(full)
        require(bank["count"] == 1110, "Incomplete timing history")
    return bank


def run(root: Path, out: Path) -> None:
    """Check all declared fits and all local clock readings before publication."""
    folder = root / "maps"
    bank = timing_source(folder)
    latency = folder / "latency.csv"
    req = folder / "request.json"
    logs = read_csv(latency)
    inputs = read_json(req)
    require(
        bank["count"] == len(logs) == 1110
        and read_csv(root / "fits.csv")
        == [{k: str(v) for k, v in row.items()} for row in inputs["training"]]
        and ({r["device"] for r in inputs["training"]} == {inputs["device"]}),
        "Only the complete local benchmark supports timing comparisons",
    )

    trial = training(inputs["training"])
    grids, matched = stages(logs)
    out.mkdir(exist_ok=False, parents=True)
    table(out / "training.csv", trial)
    table(out / "grids.csv", grids)
    table(out / "schedules.csv", matched)
    dump(
        out / "manifest.json",
        {
            "device": inputs["device"],
            "torch": inputs["torch"],
            "input_sha256": {
                f.name: sha(f) for f in (latency, req, root / "fits.csv", Path(__file__))
            },
            "outputs": {f.name: sha(f) for f in out.glob("*.csv")},
            "scope": "Warm per-image timing including resizing and return of all three maps. "
            "Excludes weight loading, file IO, ranking, policy, camera and microscope overhead. "
            "Multi-map sums assume serial evaluation and already loaded weights. "
            "These timings have no effect on a replay invoice.",
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=RUN)
    cli.add_argument("--out", type=Path, default=REPORT)
    opts = cli.parse_args()
    run(opts.root, opts.out)
