"""Nested development and locked replay of spectroscopically refined groups."""

from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .adaptive_sampling import MAX_PROBES, MAX_SPLITS, MIN_ACCEPTED, MIN_CHILD_SIZE, PROBE, SCANS, RefinementPlan
from .agent import ObservationScorer, run_policy
from .benchmark import Case, _comparisons, _worker_scope, _write_rows, annotate_and_score, run_paired_cases
from .group_sampling import GroupPlan
from .models import train_models
from .simulator import ControlledMicroscope, PRESETS, load_scene


ARMS = {
    "gp_qc": ("GP + QC", None),
    "blocks": ("Fixed blocks + GP + QC", GroupPlan(kind="blocks", coverage_only=True)),
    "static": ("Fixed topographic SLICO", GroupPlan(coverage_only=True)),
    "texture": ("Multichannel topographic SLICO", RefinementPlan(mode="texture")),
    "posterior_light": ("SLICO + spectral GP, weight 0.30", RefinementPlan(weight=.30)),
    "posterior_heavy": ("SLICO + spectral GP, weight 0.75", RefinementPlan(weight=.75)),
    "local_24": ("Passive watershed, contrast 0.24", RefinementPlan(mode="local", contrast=.24)),
    "local_34": ("Passive watershed, contrast 0.34", RefinementPlan(mode="local", contrast=.34)),
    "probe": ("Watershed with probing", RefinementPlan(mode="local", contrast=.24, probe_limit=MAX_PROBES)),
}
ADAPTIVE = tuple(name for name, (_, plan) in ARMS.items() if name.startswith(("posterior", "local", "probe")))
TEST_COMPARISONS = (
    ("adaptive_locked", "gp_qc"), ("adaptive_locked", "static"), ("adaptive_locked", "blocks"),
    ("adaptive_locked", "texture"), ("probe", "static"),
)
STATIC_NOTES = ("source_call", "group", "groups_seen", "refinement_event", "partition_changed", "partition_size",
                "second_source_call", "refinement_anchor_calls")
METRICS = ("discovery_auc", "fraction_discovered", "accepted_artifacts", "regions_reached",
           "regions_retained", "boundary_probes", "partition_changes", "probe_discoveries")
_STATE = None
_LIMIT = None


def _setup(models, masks, selected):
    global _STATE, _LIMIT
    _STATE = models, masks, selected
    _LIMIT = threadpool_limits(limits=1)


def _execute(task):
    stage, outer, preset, scenario, seed, budget = task
    fitted, masks, selected = _STATE
    key = (outer, preset) if stage == "development" else (outer, outer)
    model = fitted[key]
    base = _worker_scope(preset)
    reference, switch = masks[preset]
    case = Case(preset, scenario, seed, budget, 0)
    scorer = ObservationScorer(model)
    roles = (
        tuple((name, name) for name in ARMS) if stage == "development" else
        (("gp_qc", "gp_qc"), ("blocks", "blocks"), ("static", "static"), ("texture", "texture"),
         ("probe", "probe"), ("adaptive_locked", selected[outer]))
    )
    summaries, records = [], []
    for role, name in roles:
        truth = []
        scope = ControlledMicroscope(preset, scenario, seed, truth, base_scope=base)
        actions = run_policy(scope, model, "gp_qc", seed, budget=budget, max_repeats=0,
                             scorer=scorer, group_plan=ARMS[name][1])
        stats = annotate_and_score(case, role, actions, truth, reference, switch)
        probes = [row for row in actions if row["strategy"] == PROBE]
        stats.update({
            "stage": stage, "outer_preset": outer, "implementation": name,
            "boundary_probes": len(probes), "partition_changes": sum(bool(row.get("partition_changed")) for row in actions),
            "probe_discoveries": sum(row["new_discovery"] for row in probes),
            "probe_failed_qc": sum(row.get("refinement_event") == "probe_failed_qc" for row in probes),
            "probe_confirmed": sum(row.get("refinement_event") == "probe_confirmed" for row in probes),
        })
        summaries.append(stats)
        if stage != "development":
            for row in actions:
                for field in (*STATIC_NOTES, "followup_outcome", "followup_error", "source_decision"):
                    row.setdefault(field, None)
                anchors = [int(x) for x in (row["refinement_anchor_calls"] or "").split(",") if x]
                row["anchors_injected"] = sum(actions[i - 1]["artifact_family"] != "none" for i in anchors)
                row["implementation"] = name
            records.extend(actions)
    return summaries, records


def _run(tasks, workers, arguments, progress, path=None):
    return run_paired_cases(tasks, workers, _setup, arguments, _execute, progress, path)


def summarize(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    result = []
    for key, group in groups.items():
        record = dict(zip(fields, key, strict=True))
        record["episodes"] = len(group)
        record.update({name: float(np.mean([float(r[name]) for r in group])) for name in METRICS})
        result.append(record)
    return result


def select(development):
    selection = {}
    for outer in sorted({row["outer_preset"] for row in development}):
        scores = {(row["scenario"], row["policy"]): row for row in development if row["outer_preset"] == outer}
        legacy, replay = scores["mixed", "gp_qc"], scores["replay", "gp_qc"]
        table = []
        for arm in ADAPTIVE:
            mixed = scores["mixed", arm]
            passed = (mixed["accepted_artifacts"] <= legacy["accepted_artifacts"] + .5
                      and scores["replay", arm]["discovery_auc"] >= replay["discovery_auc"] - .05)
            table.append({"implementation": arm, "passes_development_constraints": passed,
                          "mixed_auc": mixed["discovery_auc"],
                          "mixed_artifacts": mixed["accepted_artifacts"]})
        feasible = [r for r in table if r["passes_development_constraints"]]
        chosen = max(feasible or table, key=lambda row: row["mixed_auc"])
        selection[outer] = {"chosen": chosen["implementation"], "eligible": bool(feasible), "alternatives": table}
    return selection


def _demo(scenes, fitted, selected, episodes, directory):
    # Pick the first case of the frozen policy with a genuine partition change.
    row = next((r for r in episodes if r["scenario"] == "mixed" and r["policy"] == "adaptive_locked"
                and r["partition_changes"] > 0), None)
    if row is None:
        return None
    name, seed = row["preset"], row["seed"]
    plan = ARMS[selected[name]][1]

    class Capture:
        def start(self, image, max_repeats):
            self.sampler = plan.start(image, max_repeats)
            self.before = self.sampler.labels.reshape(image.shape).copy()
            return self.sampler

    trace = []
    source = ControlledMicroscope(name, "mixed", seed, trace, base_scope=_worker_scope(name))
    capture = Capture()
    with threadpool_limits(limits=1):
        actions = run_policy(source, fitted[name, name], "gp_qc", seed, budget=row["budget"], group_plan=capture)
    assert sum(bool(r.get("partition_changed")) for r in actions) == row["partition_changes"]
    end = capture.sampler.labels.reshape(capture.before.shape)
    np.savez_compressed(directory / "demo_partition.npz", before=capture.before, after=end)
    return scenes[name], seed, capture.before, end, actions


def _locked_replay(output, protocol, scenes, masks, workers, progress, started, development_count):
    outer_maps = tuple(protocol["folds"])
    selected = {outer: value["chosen"] for outer, value in protocol["selection"].items()}
    quick = protocol["profile"] == "quick"
    fitted = {}
    with threadpool_limits(limits=1):
        for outer in outer_maps:
            fitted[outer, outer] = train_models(
                [scenes[name] for name in protocol["folds"][outer]["final_training"]], quick, "opening"
            )
    test_cases = [("test", name, name, scenario, seed, protocol["budget"])
                  for name in outer_maps for scenario in protocol["test_scenarios"] for seed in protocol["test_seeds"]]
    progress(f"Locked outer comparison: {selected}", flush=True)
    episodes = _run(test_cases, workers, (fitted, masks, selected), progress, output / "calls.csv.gz")
    _write_rows(output / "episodes.csv", episodes)
    _write_rows(output / "paired_differences.csv", _comparisons(episodes, TEST_COMPARISONS, revision=True))
    summary = summarize(episodes, ("scenario", "policy"))
    by_map = summarize(episodes, ("preset", "scenario", "policy", "implementation"))
    _write_rows(output / "means.csv", summary)
    _write_rows(output / "by_preset.csv", by_map)
    protocol = {**protocol, "development_episodes": development_count, "test_episodes": len(episodes),
                "runtime_seconds": round(perf_counter() - started, 2)}
    (output / "manifest.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    demo = _demo(scenes, fitted, selected, episodes, output)
    from .adaptive_report import make_adaptive_report

    make_adaptive_report(output, protocol, summary, demo)
    return protocol


def run_adaptive(output, profile="quick", workers=1, progress=print, reference=None):
    if profile not in {"quick", "full", "recheck"} or workers < 1:
        raise ValueError("Use quick, full or recheck with at least one worker")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    quick = profile == "quick"
    outer_maps = PRESETS[:1] if quick else PRESETS
    dev_seeds = [10031] if quick else list(range(10031, 10037))
    test_seeds = [10431] if quick else list(range(11231, 11251))
    budget = 48 if quick else 200
    scenarios = ["mixed"] if quick else ["replay", "mixed", "drift_holdout"]
    scenes = {name: load_scene(name) for name in PRESETS}
    masks = {name: (scene.regions, scene.geometry.switching_reference(scene.cube)[0]) for name, scene in scenes.items()}
    hashes = {name: scene.dataset_sha256 for name, scene in scenes.items()}
    arm_parameters = {name: {"label": label, **(asdict(plan) if plan else {})}
                      for name, (label, plan) in ARMS.items()}
    software = {name: version(name) for name in ("mexpsimu", "scikit-image", "numpy", "scikit-learn")}
    constants = {"posterior_checkpoints": list(SCANS), "minimum_accepted_for_posterior": MIN_ACCEPTED,
                 "minimum_child_pixels": MIN_CHILD_SIZE, "maximum_local_splits": MAX_SPLITS,
                 "maximum_boundary_probes": MAX_PROBES}
    if profile == "recheck":
        original_path = Path(reference or "results/full-adaptive/locked_protocol.json")
        raw = original_path.read_bytes()
        original = json.loads(raw)
        # Localize display labels before comparing the archived acquisition settings.
        original["arms"] = {name: {**settings, "label": arm_parameters.get(name, {}).get("label")}
                            for name, settings in original["arms"].items()}
        expected = {"profile": "full", "preset_hashes": hashes, "arms": arm_parameters,
                    "software": software, "constants": constants}
        if any(original[key] != value for key, value in expected.items()):
            raise ValueError("Recheck requires the unchanged full-study maps, settings, software and frozen protocol")
        protocol = {**original, "profile": profile, "budget": 100, "test_seeds": list(range(11631, 11651)),
                    "test_scenarios": ["mixed", "drift_smooth_holdout"],
                    "source_protocol_sha256": sha256(raw).hexdigest()}
        (output / "locked_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
        return _locked_replay(output, protocol, scenes, masks, workers, progress, started, 0)
    tasks, dev_models, fold_info = [], {}, {}
    with threadpool_limits(limits=1):
        inner_cache = {}
        for outer in outer_maps:
            development = [name for name in PRESETS if name != outer]
            fold_info[outer] = {"inner_folds": {}, "final_training": development}
            for validation in development:
                source = next(name for name in development if name != validation)
                if source not in inner_cache:
                    inner_cache[source] = train_models([scenes[source]], quick, "opening")
                dev_models[outer, validation] = inner_cache[source]
                fold_info[outer]["inner_folds"][validation] = [source]
                tasks.extend(("development", outer, validation, scenario, seed, budget)
                             for scenario in ("mixed", "replay") for seed in dev_seeds)
    progress("Development folds: model and scheduler selection without outer replays", flush=True)
    pilot = _run(tasks, workers, (dev_models, masks, {}), progress)
    dev = summarize(pilot, ("outer_preset", "scenario", "policy"))
    choices = select(dev)
    _write_rows(output / "development.csv", dev)
    # This is written before launching any outer episode.
    protocol = {
        "profile": profile, "budget": budget, "development_seeds": dev_seeds, "test_seeds": test_seeds,
        "test_scenarios": scenarios, "folds": fold_info, "selection": choices,
        "preset_hashes": hashes, "arms": arm_parameters,
        "software": software, "constants": constants,
        "scope": "Previously studied PTO maps; test seeds unused for this selection, not new specimens.",
    }
    (output / "locked_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    return _locked_replay(output, protocol, scenes, masks, workers, progress, started, len(pilot))
