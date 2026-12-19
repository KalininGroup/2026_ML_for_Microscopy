"""Reproducible, paired, leave-one-preset-out evaluation."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
import csv
from dataclasses import dataclass
from functools import lru_cache
import gzip
from importlib.metadata import version
import io
import json
from pathlib import Path
import platform
from time import perf_counter

import mexpsimu
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from .agent import DIVERSITY_PENALTY, DIVERSITY_RADIUS, POLICIES, ObservationScorer, run_policy
from .models import ACCEPT, INJECTION_PREVALENCE, NOVELTY, REJECT, train_models
from .simulator import DRIFT_STRESS, ControlledMicroscope, FAMILIES, PRESETS, SCENARIOS, distort, load_scene, rng_for


@dataclass(frozen=True)
class Case:
    preset: str
    scenario: str
    seed: int
    budget: int
    max_repeats: int


POLICY_LABELS = {
    "random": "Random",
    "gp_naive": "GP, no QC",
    "gp_roughness": "GP + spike filter",
    "gp_qc": "GP + QC, no repeat",
    "gp_threshold_repeat": "GP + QC, threshold repeat",
    "gp_selective": "GP + QC, selective repeat",
    "image2": "Selective repeat + image2",
}
COMPARISONS = (
    ("gp_selective", "gp_naive"), ("gp_selective", "gp_qc"),
    ("gp_selective", "gp_threshold_repeat"), ("image2", "gp_selective"),
)
REVISION_LABELS = {
    "gp_naive": POLICY_LABELS["gp_naive"],
    "gp_qc": "GP + previous QC",
    "gp_revised_qc": "GP + drift-aware QC",
    "maximin": "Maximin + drift-aware QC",
    "gp_diverse": "Diverse GP + drift-aware QC",
    "gp_diverse_threshold": "Diverse GP + repeat by threshold",
    "gp_diverse_selective": "Diverse GP + selective repeat",
    "gp_revised_threshold": "GP + repeat by threshold",
    "gp_revised_selective": "GP + selective repeat",
}
REVISION_COMPARISONS = (
    ("gp_revised_qc", "gp_qc"), ("gp_diverse", "gp_qc"),
    ("gp_diverse", "gp_revised_qc"), ("gp_diverse", "maximin"),
    ("gp_diverse_threshold", "gp_diverse"), ("gp_diverse_selective", "gp_diverse"),
    ("gp_revised_threshold", "gp_revised_qc"), ("gp_revised_selective", "gp_revised_qc"),
    ("gp_diverse_selective", "gp_diverse_threshold"), ("gp_revised_selective", "gp_revised_threshold"),
)
REVISION_MILESTONES = (50, 100, 150, 200)
METRICS = (
    "discovery_auc", "fraction_discovered", "regions_discovered", "artifact_calls",
    "accepted_artifacts", "accepted_calls", "abstentions", "nominations",
    "false_nominations", "repeat_calls", "repeat_discoveries", "repeat_valid_calls",
)


def annotate_and_score(case, policy, records, truth, regions, switch_regions=None):
    """Join instrument truth only after the policy has finished."""
    if len(records) != case.budget or len(truth) != case.budget:
        raise RuntimeError("The policy did not consume exactly the declared budget")
    found = set()
    total = int(regions.max())
    counters = dict.fromkeys(METRICS, 0)
    curve = []
    reached, unmodified, retained, switch_found = set(), set(), set(), set()
    switch_total = int(switch_regions.max()) if switch_regions is not None else 0
    switch_curve = []
    checkpoints = {}
    indicators = dict(candidate_calls=0, unmodified_candidate_calls=0, retained_candidate_calls=0,
                      nominations_outside_reference=0, nominated_artifacts=0)
    for record, (row, col, attempt, family) in zip(records, truth, strict=True):
        if (row, col, attempt) != (record["row"], record["col"], record["attempt"]):
            raise RuntimeError("Observation ledger and action log are misaligned")
        region = int(regions[row, col])
        artifact = family != "none"
        nomination = record["decision"] == "novelty"
        correct = nomination and region > 0 and not artifact
        discovered = correct and region not in found
        if discovered:
            found.add(region)
        fraction = len(found) / total if total else None
        if fraction is not None:
            curve.append(fraction)
        counters["artifact_calls"] += artifact
        counters["accepted_artifacts"] += artifact and record["accepted"]
        counters["accepted_calls"] += record["accepted"]
        counters["abstentions"] += record["decision"] == "inconclusive"
        counters["nominations"] += nomination
        counters["false_nominations"] += nomination and not correct
        counters["repeat_calls"] += attempt > 1
        counters["repeat_discoveries"] += attempt > 1 and discovered
        counters["repeat_valid_calls"] += attempt > 1 and record["accepted"] and not artifact
        record.update({
            "preset": case.preset, "scenario": case.scenario, "seed": case.seed, "policy": policy,
            "artifact_family": family, "reference_region": region, "new_discovery": discovered,
            "regions_found": len(found), "fraction_found": fraction,
        })
        if switch_regions is not None:
            switch_region = int(switch_regions[row, col])
            first_switch = (nomination and not artifact and switch_region > 0
                            and switch_region not in switch_found)
            if first_switch:
                switch_found.add(switch_region)
            if region:
                reached.add(region)
                if not artifact:
                    unmodified.add(region)
                    if record["accepted"]:
                        retained.add(region)
            switch_fraction = len(switch_found) / switch_total if switch_total else None
            switch_curve.append(switch_fraction)
            record.update({
                "reference_pixel_visited": region > 0,
                "reference_pixel_unmodified": region > 0 and not artifact,
                "reference_pixel_retained": region > 0 and not artifact and record["accepted"],
                "switch_region": switch_region, "first_switch_discovery": first_switch,
                "switch_fraction_found": switch_fraction,
            })
            indicators["candidate_calls"] += record["reference_pixel_visited"]
            indicators["unmodified_candidate_calls"] += record["reference_pixel_unmodified"]
            indicators["retained_candidate_calls"] += record["reference_pixel_retained"]
            indicators["nominations_outside_reference"] += nomination and region == 0 and not artifact
            indicators["nominated_artifacts"] += nomination and artifact
            if record["call"] in REVISION_MILESTONES or record["call"] == case.budget:
                checkpoints[f"discovered_at_{record['call']}"] = len(found)
    counters.update({
        "discovery_auc": float(np.mean(curve)) if total else None,
        "fraction_discovered": curve[-1] if total else None, "regions_discovered": len(found),
    })
    if switch_regions is not None:
        counters.update({
            "regions_reached": len(reached), "regions_unmodified": len(unmodified),
            "regions_retained": len(retained), "switch_reference_regions": switch_total,
            "switch_regions_discovered": len(switch_found),
            "switch_discovery_auc": float(np.mean(switch_curve)) if switch_total else None,
            **indicators, **checkpoints,
        })
    return {
        "preset": case.preset, "scenario": case.scenario, "seed": case.seed, "policy": policy,
        "budget": case.budget, "reference_regions": total, **counters,
    }


@lru_cache(maxsize=len(PRESETS))
def _worker_scope(preset):
    return mexpsimu.Microscope(preset)


_WORKER_MODELS = None
_WORKER_REGIONS = None
_WORKER_LIMIT = None
_WORKER_SWITCH = None
_WORKER_REVISED = None


def _initialize_worker(models, regions, revision=None):
    global _WORKER_MODELS, _WORKER_REGIONS, _WORKER_LIMIT, _WORKER_SWITCH, _WORKER_REVISED
    _WORKER_MODELS, _WORKER_REGIONS = models, regions
    _WORKER_SWITCH, _WORKER_REVISED = revision if revision is not None else (None, None)
    _WORKER_LIMIT = threadpool_limits(limits=1)


def run_paired_cases(tasks, workers, initialize, arguments, evaluate, progress, path=None):
    """Collect episode summaries and optionally stream the call log in paired-case order."""
    summaries = []
    output = _text_output(path) if path is not None else nullcontext()

    def consume(results, file):
        writer = None
        for i, (episodes, calls) in enumerate(results, 1):
            summaries.extend(episodes)
            if file is not None and calls:
                if writer is None:
                    writer = csv.DictWriter(file, calls[0].keys())
                    writer.writeheader()
                writer.writerows(calls)
            if i % 24 == 0 or i == len(tasks):
                progress(f"Completed {i}/{len(tasks)} paired cases ({len(summaries)} episodes)", flush=True)

    with output as file:
        if workers == 1:
            with threadpool_limits(limits=1):
                initialize(*arguments)
                consume(map(evaluate, tasks), file)
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=arguments) as executor:
                consume(executor.map(evaluate, tasks), file)
    return summaries


def _run_case(case):
    scope = _worker_scope(case.preset)
    models = _WORKER_MODELS[case.preset]
    regions = _WORKER_REGIONS[case.preset]
    scorer = ObservationScorer(models)
    revised = _WORKER_REVISED[case.preset] if _WORKER_REVISED is not None else None
    revised_scorer = ObservationScorer(revised) if revised is not None else None
    summaries, records = [], []
    for label in REVISION_LABELS if revised is not None else (*POLICIES, "image2"):
        truth = []
        instrument = ControlledMicroscope(case.preset, case.scenario, case.seed, truth, base_scope=scope)
        policy = {"image2": "gp_selective", "gp_revised_qc": "gp_qc",
                  "gp_revised_threshold": "gp_threshold_repeat",
                  "gp_revised_selective": "gp_selective"}.get(label, label)
        current, current_scorer = (revised, revised_scorer) if revised is not None and label not in {
            "gp_naive", "gp_qc"
        } else (models, scorer)
        actions = run_policy(instrument, current, policy, case.seed, budget=case.budget,
                             max_repeats=case.max_repeats, use_image2=label == "image2", scorer=current_scorer)
        switch_regions = _WORKER_SWITCH[case.preset] if _WORKER_SWITCH is not None else None
        summaries.append(annotate_and_score(case, label, actions, truth, regions, switch_regions))
        records.extend(actions)
    return summaries, records


def _offline_panel(scene, models, sample_size, *, revision=False):
    """Frozen counterfactual set. Every selected pixel is evaluated under every failure."""
    rng = rng_for("paired-panel", scene.name)
    m, n = scene.regions.shape
    uniform = rng.choice(m * n, min(sample_size, m * n), replace=False)
    candidate_pixels = np.flatnonzero(scene.regions.ravel())
    positions = np.union1d(uniform, candidate_pixels)
    uniform = set(uniform.tolist())
    panel = []
    families = ("none", *FAMILIES, "drift", *DRIFT_STRESS.values()) if revision else ("none", *FAMILIES, "drift")
    for point in positions:
        row, col = divmod(int(point), n)
        y = scene.cube[row, col]
        for family in families:
            noise = rng_for("panel-reading", scene.name, row, col, family)
            signal = models.features(scene.geometry, distort(y, family, noise))
            panel.append((row, col, family, int(point) in uniform, signal))
    q, rarity = models.predict_many(np.stack([t[-1] for t in panel]))
    decisions = np.where(q < ACCEPT, np.where(rarity >= NOVELTY, "novelty", "valid"),
                         np.where(q >= REJECT, "artifact", "inconclusive"))
    rows = [{
        "preset": scene.name, "row": r, "col": c, "family": family,
        "uniform_panel": sampled, "reference_candidate": bool(scene.regions[r, c]),
        "artifact_score": float(p), "rarity": float(v), "decision": str(decision),
    } for (r, c, family, sampled, _), p, v, decision in zip(panel, q, rarity, decisions, strict=True)]
    metrics = []
    for family in families[1:]:
        subset = [row for row in rows if row["uniform_panel"] and row["family"] in {"none", family}]
        actual = np.array([row["family"] != "none" for row in subset])
        score = np.array([row["artifact_score"] for row in subset])
        weight = np.where(actual, INJECTION_PREVALENCE, 1.0 - INJECTION_PREVALENCE)
        natural = [row for row in rows if row["family"] == "none" and row["reference_candidate"]]
        metrics.append({
            "preset": scene.name, "family": family, "positions": int(actual.sum()),
            "assumed_prevalence": INJECTION_PREVALENCE,
            "average_precision": float(average_precision_score(actual, score, sample_weight=weight)),
            "roc_auc": float(roc_auc_score(actual, score)),
            "brier": float(brier_score_loss(actual, score, sample_weight=weight)),
            "artifact_rejected_rate": float(np.mean(score[actual] >= REJECT)),
            "artifact_accepted_rate": float(np.mean(score[actual] < ACCEPT)),
            "valid_reading_retention": float(np.mean(score[~actual] < ACCEPT)),
            "candidate_retention": np.mean([row["artifact_score"] < ACCEPT for row in natural]) if natural else None,
            "candidate_nomination": np.mean([row["decision"] == "novelty" for row in natural]) if natural else None,
        })
    return rows, metrics


@contextmanager
def _text_output(path):
    if path.suffix == ".gz":
        with path.open("wb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as archive:
            with io.TextIOWrapper(archive, encoding="utf-8", newline="") as text:
                yield text
    else:
        with path.open("w", encoding="utf-8", newline="") as text:
            yield text


def _write_rows(path, rows):
    if not rows:
        raise ValueError(f"Cannot write an empty table to {path}")
    with _text_output(path) as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _comparisons(summaries, comparisons=COMPARISONS, *, revision=False):
    indexed = {(r["preset"], r["scenario"], r["policy"], r["seed"]): r for r in summaries}
    rows = []
    groups = sorted({(r["preset"], r["scenario"]) for r in summaries})
    for preset, scenario in groups:
        seeds = sorted({r["seed"] for r in summaries if r["preset"] == preset and r["scenario"] == scenario})
        for method, baseline in comparisons:
            left = [indexed[preset, scenario, method, seed] for seed in seeds]
            right = [indexed[preset, scenario, baseline, seed] for seed in seeds]
            metrics = ("discovery_auc", "fraction_discovered", "accepted_artifacts", "false_nominations")
            if revision:
                metrics += ("switch_discovery_auc", "regions_retained", "regions_reached")
            for metric in metrics:
                differences = np.array([a[metric] - b[metric] for a, b in zip(left, right, strict=True)
                                        if a[metric] is not None and b[metric] is not None])
                if not differences.size:
                    continue
                rng = rng_for("bootstrap", preset, scenario, method, baseline, metric)
                means = rng.choice(differences, (4000, differences.size), replace=True).mean(axis=1)
                interval = np.quantile(means, [0.025, 0.975]) if len(seeds) > 1 else (None, None)
                rows.append({
                    "preset": preset, "scenario": scenario, "method": method, "baseline": baseline,
                    "metric": metric, "seeds": len(seeds), "mean_delta": float(differences.mean()),
                    "ci_low": interval[0], "ci_high": interval[1],
                })
    return rows


def run_benchmark(output, profile="quick", workers=1, progress=print, *, objective="generic", revision=False):
    """Generate machine-readable tables and graphics; launch from a fresh process for parallelism."""
    if profile not in {"quick", "full"} or workers < 1:
        raise ValueError("Expected quick/full and at least one worker")
    started = perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    quick = profile == "quick"
    if revision:
        objective = "opening"
    first_seed = 4134 if revision else 314
    seeds = [first_seed] if quick else list(range(first_seed, first_seed + 20))
    scenes = {name: load_scene(name) for name in PRESETS}
    presets = [PRESETS[0]] if quick else list(PRESETS)
    scenarios = ["mixed"] if quick else (
        ["replay", "transient", "mixed", *DRIFT_STRESS] if revision else list(SCENARIOS)
    )
    budget, repeats = (40, 4) if quick else (200, 20)
    panel, panel_metrics, models = [], [], {}
    revised, switch_regions, switch_notes = {}, {}, {}
    labels = REVISION_LABELS if revision else POLICY_LABELS
    with threadpool_limits(limits=1):
        for held_out in presets:
            progress(f"Calibrating with the two development presets; held out: {held_out}")
            development = [scene for name, scene in scenes.items() if name != held_out]
            model = train_models(development, quick, objective)
            models[held_out] = model
            rows, metrics = _offline_panel(scenes[held_out], model, 80 if quick else 256, revision=revision)
            if revision:
                revised[held_out] = train_models(development, quick, objective, drift=True)
                scene = scenes[held_out]
                switch_regions[held_out], switch_notes[held_out] = scene.geometry.switching_reference(scene.cube)
                new_rows, new_metrics = _offline_panel(scene, revised[held_out], 80 if quick else 256, revision=True)
                for entries, version_name in ((rows + metrics, "previous"), (new_rows + new_metrics, "drift-aware")):
                    for entry in entries:
                        entry["quality_version"] = version_name
                rows += new_rows
                metrics += new_metrics
            panel.extend(rows)
            panel_metrics.extend(metrics)
    regions = {p: scenes[p].regions for p in presets}
    cases = [Case(p, scenario, seed, budget, repeats)
             for p in presets for scenario in scenarios for seed in seeds]
    summaries = []
    worker_args = (models, regions, (switch_regions, revised) if revision else None)
    with _text_output(output / "calls.csv.gz") as log:
        writer = None

        def consume(iterator):
            nonlocal writer
            for i, (stats, run) in enumerate(iterator, 1):
                if writer is None:
                    writer = csv.DictWriter(log, run[0].keys())
                    writer.writeheader()
                writer.writerows(run)
                summaries.extend(stats)
                if i in {1, len(cases)} or i % 12 == 0:
                    progress(f"Completed {i}/{len(cases)} paired cases ({i * len(labels)} episodes)")

        if workers == 1:
            with threadpool_limits(limits=1):
                _initialize_worker(*worker_args)
                consume(map(_run_case, cases))
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_initialize_worker,
                                     initargs=worker_args) as pool:
                consume(pool.map(_run_case, cases))

    _write_rows(output / "episodes.csv", summaries)
    pairs = REVISION_COMPARISONS if revision else COMPARISONS
    _write_rows(output / "paired_differences.csv", _comparisons(summaries, pairs, revision=revision))
    _write_rows(output / "matched_readings.csv.gz", panel)
    _write_rows(output / "quality_metrics.csv", panel_metrics)
    manifest = {
        "profile": profile, "novelty_objective": objective, "post_hoc_opening_study": objective == "opening",
        "revision": revision,
        "seeds": seeds, "budget": budget, "repeat_limit": repeats,
        "policies": labels, "scenarios": scenarios, "preset_hashes": {
            p: scenes[p].dataset_sha256 for p in PRESETS
        },
        "reference_regions": {p: int(scenes[p].regions.max()) for p in PRESETS},
        "oracle_opening_thresholds": {p: scenes[p].opening_threshold for p in PRESETS},
        "config": {
            "accept_below": ACCEPT, "reject_at_or_above": REJECT, "novelty_at_or_above": NOVELTY,
            "replay": {"transient": 0, "persistent": 0},
            "transient": {"transient": 0.10, "persistent": 0},
            "mixed": {"transient_outside_patch": 0.05, "persistent_clipping_area": 0.05},
            "drift_holdout": {"transient_drift": 0.10, "persistent": 0},
            "oracle": {"quantile": 0.97, "cycle_fraction": 0.75, "minimum_four_connected_size": 4},
            "spatial_blocks": {"side": 5, "train": 15, "calibration": 5, "selection": 5},
            "gp": {"kernel": "Matern52", "prior_mean": 0.5, "prior_sd": 0.30, "noise_sd": 0.12,
                   "ucb": 1.5, "candidate_pool": 256, "warmup": 12, "coverage_every": 4},
            "bootstrap_samples": 4000,
        },
        "folds": {p: models[p].report for p in presets},
        "runtime": {"python": platform.python_version(), "seconds": round(perf_counter() - started, 2)},
        "packages": {pkg: version(pkg) for pkg in (
            "mexpsimu", "numpy", "scipy", "scikit-learn", "matplotlib", "notebook", "nbclient", "nbformat",
        )},
    }
    if revision:
        manifest["revised_folds"] = {p: model.report for p, model in revised.items()}
        manifest["switching_reference"] = {
            p: {**notes, "regions": int(switch_regions[p].max())} for p, notes in switch_notes.items()
        }
        manifest["config"].update({
            "blind_drift": list(DRIFT_STRESS.values()), "blind_drift_prevalence": .10,
            "alert_radius_steps": DIVERSITY_RADIUS, "alert_penalty": DIVERSITY_PENALTY,
        })
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if revision:
        from .revision_report import make_revision_report

        make_revision_report(output, scenes)
    else:
        from .report import make_report

        make_report(output, scenes)
    return manifest
