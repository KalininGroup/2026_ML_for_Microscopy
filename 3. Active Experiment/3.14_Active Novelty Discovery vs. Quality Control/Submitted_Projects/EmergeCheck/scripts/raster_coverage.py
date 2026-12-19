"""Measure full-grid raster discovery under the archived mixed-fault conditions."""

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from threadpoolctl import threadpool_limits

import micnovelty
from micnovelty.agent import ObservationScorer, _decision
from micnovelty.benchmark import Case, _worker_scope, _write_rows, annotate_and_score, run_paired_cases
from micnovelty.models import train_models
from micnovelty.report import read_csv
from micnovelty.simulator import ControlledMicroscope, PRESETS, load_scene


_MODELS = None
_REGIONS = None
_THREADS = None


def _initialize(models, regions):
    global _MODELS, _REGIONS, _THREADS
    _MODELS, _REGIONS = models, regions
    _THREADS = threadpool_limits(limits=1)


def _raster_episode(case):
    models, regions = _MODELS[case.preset], _REGIONS[case.preset]
    scorer = ObservationScorer(models)
    truth, actions = [], []
    scope = ControlledMicroscope(case.preset, case.scenario, case.seed, truth,
                                 base_scope=_worker_scope(case.preset))
    for call, (row, col) in enumerate(np.ndindex(regions.shape), 1):
        voltage, response = scope.spectroscopy(col, row, units="px")
        quality, rarity, features = scorer(voltage, response, (row, col, 1))
        decision, _ = _decision("gp_qc", quality, rarity, features, models.roughness_limit)
        actions.append({"call": call, "row": row, "col": col, "attempt": 1,
                        "decision": decision, "accepted": decision in {"valid", "novelty"}})

    summary = annotate_and_score(case, "raster_qc", actions, truth, regions)
    discoveries = [record["call"] for record in actions if record["new_discovery"]]
    summary.update({"calls_to_final": discoveries[-1] if discoveries else 0,
                    "calls_to_100": (discoveries[-1] if len(discoveries) == summary["reference_regions"]
                                     else None),
                    "discovery_calls": ",".join(map(str, discoveries)),
                    "fraction_at_200": actions[199]["fraction_found"],
                    "auc_at_200": mean(record["fraction_found"] for record in actions[:200])})
    return [summary], actions


def _verify_overlap(raster_path, replay_path):
    fields = ("decision", "artifact_family", "reference_region")
    key_fields = ("preset", "seed", "row", "col", "attempt")
    replay = {tuple(row[field] for field in key_fields): tuple(row[field] for field in fields)
              for row in read_csv(replay_path)}
    if not replay:
        raise ValueError("Missing the archived extended replay")
    count = len(replay)
    for row in read_csv(raster_path):
        key = tuple(row[field] for field in key_fields)
        if key in replay and tuple(row[field] for field in fields) != replay.pop(key):
            raise ValueError(f"The frozen gate or reading changed at {key}")
    if replay:
        raise ValueError("The raster missed archived locations")
    return count


def _digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def measure(output, workers):
    benchmark = Path("results/full-revision")
    extended = Path("results/coverage-cost")
    protocol = json.loads((benchmark / "manifest.json").read_text(encoding="utf-8"))
    previous = {(row["preset"], int(row["seed"])): row
                for row in read_csv(extended / "episodes.csv")}
    scenes = {preset: load_scene(preset) for preset in PRESETS}
    hashes = {name: scene.dataset_sha256 for name, scene in scenes.items()}
    if hashes != protocol["preset_hashes"]:
        raise ValueError("The simulator data differ from the frozen benchmark")
    regions = {name: scene.regions for name, scene in scenes.items()}
    cases = [Case(preset, "mixed", seed, regions[preset].size, 0)
             for preset in PRESETS for seed in protocol["seeds"]]
    if {(case.preset, case.seed) for case in cases} != previous.keys():
        raise ValueError("The raster and archived replay must use the same episodes")

    with threadpool_limits(limits=1):
        models = {test: train_models([scenes[name] for name in PRESETS if name != test],
                                     objective=protocol["novelty_objective"]) for test in PRESETS}

    output.mkdir(parents=True, exist_ok=True)
    calls_path = output / "calls.csv.gz"
    episodes = run_paired_cases(cases, workers, _initialize, (models, regions),
                              _raster_episode, print, calls_path)
    for row in episodes:
        reference = previous[row["preset"], row["seed"]]
        if (row["reference_regions"], row["regions_discovered"], row["repeat_calls"]) != (
            int(reference["regions"]), int(reference["reachable_regions"]), 0
        ):
            raise ValueError(f"Unexpected coverage under a single reading per pixel: {row}")
    overlap = _verify_overlap(calls_path, extended / "calls.csv.gz")
    _write_rows(output / "episodes.csv", episodes)

    by_preset = defaultdict(list)
    for row in episodes:
        by_preset[row["preset"]].append(row)
    per_preset = {name: {"episodes": len(rows), "calls_per_scan": rows[0]["budget"],
                         "median_calls_to_final": median(row["calls_to_final"] for row in rows),
                         "last_discovery_call": max(row["calls_to_final"] for row in rows),
                         "mean_final_fraction": mean(row["fraction_discovered"] for row in rows)}
                  for name, rows in by_preset.items()}
    cost = {
        "policy": "raster_qc", "scan_order": "row-major from the top left", "scenario": "mixed",
        "seeds": protocol["seeds"], "preset_hashes": hashes, "episodes": len(episodes),
        "spectroscopy_calls": sum(row["budget"] for row in episodes),
        "calls_per_scan": sorted({row["budget"] for row in episodes}),
        "mean_final_fraction": mean(row["fraction_discovered"] for row in episodes),
        "complete_episodes": sum(row["calls_to_100"] is not None for row in episodes),
        "last_discovery_call": max(row["calls_to_final"] for row in episodes),
        "median_calls_to_final": median(row["calls_to_final"] for row in episodes),
        "mean_accepted_artifacts": mean(row["accepted_artifacts"] for row in episodes),
        "mean_auc_at_200": mean(row["auc_at_200"] for row in episodes),
        "mean_fraction_at_200": mean(row["fraction_at_200"] for row in episodes),
        "overlapping_calls_verified": overlap, "presets": per_preset,
        "source_sha256": {name: _digest(Path(micnovelty.__file__).with_name(f"{name}.py"))
                          for name in ("agent", "benchmark", "models", "signals", "simulator")},
    }
    (output / "manifest.json").write_text(json.dumps(cost, indent=2) + "\n", encoding="utf-8")
    return cost


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--output", default=Path("results/full-raster"), type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.output, args.workers), indent=2), flush=True)
