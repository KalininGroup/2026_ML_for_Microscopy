"""Paired acquisition study of GP kernels, with development and test seeds kept separate."""

from collections import defaultdict
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .adaptive_sampling import RefinementPlan
from .agent import ObservationScorer, run_policy
from .benchmark import Case, _worker_scope, _write_rows, annotate_and_score, run_paired_cases
from .kernels import BASELINE, KERNELS
from .models import train_models
from .simulator import ControlledMicroscope, PRESETS, load_scene, rng_for


STRUCTURES = {"gp_qc": None, "slico_texture": RefinementPlan(mode="texture")}
METRICS = ("discovery_auc", "early_auc", "fraction_discovered", "accepted_artifacts", "artifacts_per_100")
LIMITS = {"mixed_artifacts_per_100": .125, "drift_artifacts_per_100": .5, "auc_loss": .025}
DEVELOPMENT_SCENARIOS = ("mixed", "replay", "drift_holdout")
_STATE = None
_THREADS = None


def _initialize(fitted, references, arms, retain_calls):
    global _STATE, _THREADS
    _STATE = fitted, references, arms, retain_calls
    _THREADS = threadpool_limits(limits=1)


def _evaluate(case):
    fitted, references, arms, retain_calls = _STATE
    model = fitted[case.preset]
    reference, switch = references[case.preset]
    source = _worker_scope(case.preset)
    scorer = ObservationScorer(model)
    episodes, trace = [], []
    for structure, role, name in arms:
        truth = []
        microscope = ControlledMicroscope(case.preset, case.scenario, case.seed, truth, base_scope=source)
        actions = run_policy(microscope, model, "gp_qc", case.seed, budget=case.budget, max_repeats=0,
                             scorer=scorer, group_plan=STRUCTURES[structure], kernel=KERNELS[name])
        row = annotate_and_score(case, f"{structure}/{role}", actions, truth, reference, switch)
        row.update(structure=structure, role=role, kernel=name,
                   early_auc=float(np.mean([r["fraction_found"] for r in actions[:100]])),
                   artifacts_per_100=100 * row["accepted_artifacts"] / case.budget)
        episodes.append(row)
        if retain_calls:
            for call in actions:
                call.setdefault("group", None)
                call.setdefault("groups_seen", None)
                call.setdefault("source_call", None)
                call.setdefault("followup_outcome", None)
                call.setdefault("followup_error", None)
                call.setdefault("source_decision", None)
                call.update(structure=structure, role=role, kernel=name)
            trace.extend(actions)
    return episodes, trace


def summarize(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in fields)].append(row)
    return [{**dict(zip(fields, key, strict=True)), "episodes": len(group),
             **{metric: float(np.mean([row[metric] for row in group])) for metric in METRICS}}
            for key, group in groups.items()]


def _eligible(values, reference):
    for scenario, row in values.items():
        base = reference[scenario]
        if scenario == "replay":
            if row["discovery_auc"] < base["discovery_auc"] - LIMITS["auc_loss"]:
                return False
        elif scenario == "mixed":
            if row["artifacts_per_100"] > base["artifacts_per_100"] + LIMITS["mixed_artifacts_per_100"]:
                return False
        else:
            if (row["discovery_auc"] < base["discovery_auc"] - LIMITS["auc_loss"]
                    or row["artifacts_per_100"] > base["artifacts_per_100"] + LIMITS["drift_artifacts_per_100"]):
                return False
    return True


def select(development):
    table = defaultdict(dict)
    for row in development:
        table[row["structure"], row["kernel"]][row["scenario"]] = row
    choices, ranking = {}, []
    for structure in STRUCTURES:
        reference = table[structure, BASELINE]
        candidates = []
        for name in KERNELS:
            values = table[structure, name]
            mixed = values["mixed"]
            score = .5 * (mixed["discovery_auc"] + mixed["early_auc"])
            candidates.append({"structure": structure, "kernel": name, "eligible": _eligible(values, reference),
                               "score": score, "mixed_auc": mixed["discovery_auc"], "early_auc": mixed["early_auc"],
                               "mixed_artifacts_per_100": mixed["artifacts_per_100"],
                               "replay_auc": values["replay"]["discovery_auc"],
                               "drift_auc": values["drift_holdout"]["discovery_auc"],
                               "drift_artifacts_per_100": values["drift_holdout"]["artifacts_per_100"]})
        candidates.sort(key=lambda r: (not r["eligible"], -r["score"], r["mixed_artifacts_per_100"],
                                       r["kernel"] != BASELINE, r["kernel"]))
        ranking.extend({"rank": rank, **row} for rank, row in enumerate(candidates, 1))
        choices[structure] = candidates[0]["kernel"]
    return choices, ranking


def paired_differences(episodes, pairs):
    """Resample paired seeds after averaging each seed across the available presets."""
    data = {(r["scenario"], r["preset"], r["seed"], r["policy"]): r for r in episodes}
    scenarios = sorted({r["scenario"] for r in episodes})
    seeds = sorted({r["seed"] for r in episodes})
    presets = sorted({r["preset"] for r in episodes})
    rows = []
    for scenario in scenarios:
        for method, baseline in pairs:
            for metric in METRICS:
                delta = np.array([[data[scenario, preset, seed, method][metric]
                                   - data[scenario, preset, seed, baseline][metric] for preset in presets]
                                  for seed in seeds]).mean(axis=1)
                low, high = None, None
                if len(seeds) > 1:
                    rng = rng_for("kernel-study-ci", scenario, method, baseline, metric)
                    means = rng.choice(delta, (4000, len(seeds)), replace=True).mean(axis=1)
                    low, high = np.quantile(means, [.025, .975]).tolist()
                rows.append({"scenario": scenario, "method": method, "baseline": baseline, "metric": metric,
                             "pairs": len(seeds) * len(presets), "mean_delta": float(delta.mean()),
                             "ci_low": low, "ci_high": high})
    return rows


def _cases(presets, scenarios, seeds, budget):
    return [Case(preset, scenario, seed, budget, 0)
            for preset in presets for scenario in scenarios for seed in seeds]


def _settings():
    return {"kernels": {name: asdict(spec) for name, spec in KERNELS.items()}, "baseline": BASELINE,
            "structures": {name: asdict(spec) if spec else None for name, spec in STRUCTURES.items()},
            "limits": LIMITS, "objective": "opening", "max_repeats": 0,
            "software": {key: version(key) for key in ("numpy", "scipy", "scikit-image", "mexpsimu", "scikit-learn")}}


def _json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def run_kernels(output, profile="quick", workers=1, progress=print, reference=None):
    if profile not in {"quick", "full", "recheck"} or workers < 1:
        raise ValueError("Use quick, full or recheck and at least one worker")
    started = perf_counter()
    quick = profile == "quick"
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    presets = PRESETS[:1] if quick else PRESETS
    scenes = {name: load_scene(name) for name in PRESETS}
    inputs = {"preset_hashes": {name: scene.dataset_sha256 for name, scene in scenes.items()},
              "qc_training_maps": {name: [p for p in PRESETS if p != name] for name in presets}}
    references = {name: (scenes[name].regions, scenes[name].geometry.switching_reference(scenes[name].cube)[0])
                  for name in presets}
    manifest = {"profile": profile, "settings": _settings(), **inputs}
    with threadpool_limits(limits=1):
        fitted = {name: train_models([scenes[p] for p in inputs["qc_training_maps"][name]], quick, "opening")
                  for name in presets}

    if profile == "recheck":
        from hashlib import sha256

        raw = Path(reference or "results/full-kernels/locked_protocol.json").read_bytes()
        original = json.loads(raw)
        expected = {**inputs, "settings": manifest["settings"], "profile": "full"}
        if any(original[key] != value for key, value in expected.items()):
            raise ValueError("Recheck requires the unchanged full-study kernel settings, software and map hashes")
        selected = original["selected"]
        manifest.update(development_seeds=original["development_seeds"], full_test_seeds=original["test_seeds"],
                        source_protocol_sha256=sha256(raw).hexdigest())
        budget, scenarios, seeds = 100, DEVELOPMENT_SCENARIOS, list(range(13201, 13225))
        development_count = 0
    else:
        development_seeds = [12401] if quick else list(range(12401, 12409))
        development_budget = 40 if quick else 160
        tasks = _cases(presets, DEVELOPMENT_SCENARIOS, development_seeds, development_budget)
        arms = [(structure, name, name) for structure in STRUCTURES for name in KERNELS]
        progress(f"Development: {len(KERNELS)} kernel configurations for each structure", flush=True)
        dev = run_paired_cases(tasks, workers, _initialize, (fitted, references, arms, False), _evaluate, progress)
        means = summarize(dev, ("structure", "kernel", "scenario"))
        selected, ranking = select(means)
        _write_rows(output / "development_episodes.csv", dev)
        _write_rows(output / "development_means.csv", means)
        _write_rows(output / "development_ranking.csv", ranking)
        manifest.update(development_seeds=development_seeds, development_budget=development_budget,
                        development_scenarios=DEVELOPMENT_SCENARIOS)
        budget = 48 if quick else 200
        scenarios = ("mixed",) if quick else ("mixed", "replay", "drift_step_holdout", "drift_smooth_holdout")
        seeds = [12801] if quick else list(range(12801, 12825))
        development_count = len(dev)

    manifest.update(selected=selected, test_seeds=seeds, test_scenarios=scenarios, budget=budget)
    _json(output / "locked_protocol.json", manifest)
    arms = [(structure, role, kernel) for structure in STRUCTURES
            for role, kernel in (("reference", BASELINE), ("selected", selected[structure]))]
    progress(f"Locked comparison: {selected}", flush=True)
    tasks = _cases(presets, scenarios, seeds, budget)
    episodes = run_paired_cases(tasks, workers, _initialize, (fitted, references, arms, True), _evaluate, progress,
                               output / "calls.csv.gz")
    pairs = [(f"{structure}/selected", f"{structure}/reference") for structure in STRUCTURES]
    pairs.extend((f"slico_texture/{role}", f"gp_qc/{gp_role}")
                 for role in ("selected", "reference") for gp_role in ("selected", "reference"))
    _write_rows(output / "episodes.csv", episodes)
    _write_rows(output / "means.csv", summarize(episodes, ("scenario", "structure", "role", "kernel")))
    _write_rows(output / "by_preset.csv", summarize(episodes, ("preset", "scenario", "structure", "role", "kernel")))
    _write_rows(output / "paired_differences.csv", paired_differences(episodes, pairs))
    manifest.update(development_episodes=development_count, test_episodes=len(episodes),
                    runtime_seconds=round(perf_counter() - started, 2))
    _json(output / "manifest.json", manifest)
    return manifest
