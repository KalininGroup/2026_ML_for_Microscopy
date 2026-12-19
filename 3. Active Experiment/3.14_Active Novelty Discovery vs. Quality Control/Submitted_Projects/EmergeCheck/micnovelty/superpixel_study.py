"""Paired replay of topography-stratified GP acquisition and follow-up actions."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .agent import ObservationScorer, run_policy
from .benchmark import Case, _comparisons, _text_output, _worker_scope, _write_rows, annotate_and_score
from .group_sampling import GroupPlan, NEIGHBOR, NEIGHBOR_CANDIDATES, NEIGHBOR_TOLERANCE, REPLICATE, REPEAT_TOLERANCE, partition
from .models import train_models
from .simulator import ControlledMicroscope, PRESETS, SCENARIOS, load_scene


BASE = GroupPlan()
ARMS = {
    "gp_qc": ("GP + QC", None),
    "maximin": ("Maximin + QC", None),
    "blocks_gp": ("Blocks + GP", GroupPlan(kind="blocks")),
    "slico_gp": ("SLICO + GP", BASE),
    "slico_random": ("SLICO + random pixel", replace(BASE, pixel_choice="random")),
    "slico_32": ("SLICO ×32 + GP", replace(BASE, groups=32)),
    "slico_128": ("SLICO ×128 + GP", replace(BASE, groups=128)),
    "slico_neighbor": ("SLICO + neighbor", replace(BASE, neighbor_limit=10)),
    "slico_repeat": ("SLICO + repeat", replace(BASE, repeat_limit=10)),
    "slico_both": ("SLICO + both checks", replace(BASE, neighbor_limit=10, repeat_limit=10)),
    "blocks_both": ("Blocks + both checks", GroupPlan(kind="blocks", neighbor_limit=10, repeat_limit=10)),
}
COVERAGE_ARMS = {
    key: ARMS[key] for key in ("gp_qc", "blocks_gp", "slico_gp")
}
COVERAGE_ARMS.update({
    "slico_soft": ("SLICO + softer weighting", replace(BASE, coverage_power=.15)),
    "slico_quota": ("SLICO on coverage turns only", replace(BASE, coverage_only=True)),
    "blocks_quota": ("Blocks on coverage turns only", GroupPlan(kind="blocks", coverage_only=True)),
})
CHECK_ARMS = {key: value for key, value in COVERAGE_ARMS.items()
              if key in {"gp_qc", "slico_quota", "blocks_quota"}}
CHECK_ARMS.update({
    "slico_quota_neighbor": ("SLICO coverage + neighbor", replace(BASE, coverage_only=True, neighbor_limit=10)),
    "slico_quota_repeat": ("SLICO coverage + repeat", replace(BASE, coverage_only=True, repeat_limit=10)),
    "slico_quota_both": ("SLICO coverage + both checks", replace(BASE, coverage_only=True, neighbor_limit=10, repeat_limit=10)),
    "blocks_quota_both": ("Blocks coverage + both checks",
                         GroupPlan(kind="blocks", coverage_only=True, neighbor_limit=10, repeat_limit=10)),
})
PAIRS = (
    ("slico_gp", "gp_qc"), ("slico_gp", "maximin"), ("slico_gp", "blocks_gp"),
    ("slico_gp", "slico_random"), ("slico_32", "slico_gp"), ("slico_128", "slico_gp"),
    ("slico_neighbor", "slico_gp"), ("slico_repeat", "slico_gp"), ("slico_both", "slico_gp"),
    ("slico_both", "slico_neighbor"), ("slico_both", "slico_repeat"), ("slico_both", "blocks_both"),
)
COVERAGE_PAIRS = (
    ("slico_gp", "gp_qc"), ("slico_soft", "slico_gp"), ("slico_soft", "gp_qc"),
    ("slico_quota", "gp_qc"), ("blocks_quota", "gp_qc"), ("slico_quota", "blocks_quota"),
    ("slico_quota", "slico_gp"),
)
CHECK_PAIRS = (
    ("slico_quota", "gp_qc"), ("blocks_quota", "gp_qc"), ("slico_quota", "blocks_quota"),
    ("slico_quota_neighbor", "slico_quota"), ("slico_quota_repeat", "slico_quota"),
    ("slico_quota_both", "slico_quota"), ("blocks_quota_both", "blocks_quota"),
    ("slico_quota_both", "blocks_quota_both"),
)
FOLLOWUP_COLUMNS = ("group", "groups_seen", "source_call", "source_decision", "followup_outcome", "followup_error")
_WORK = None
_THREADS = None


def _install(models, evaluators, quick, arms):
    global _WORK, _THREADS
    _WORK = models, evaluators, quick, arms
    _THREADS = threadpool_limits(limits=1)


def _score_followups(actions):
    totals = Counter()
    for row in actions:
        is_followup = row["strategy"] in {NEIGHBOR, REPLICATE}
        source = actions[row["source_call"] - 1] if is_followup else None
        matched = (
            source is not None and row["reference_region"] > 0
            and row["reference_region"] == source["reference_region"]
            and row["artifact_family"] == source["artifact_family"] == "none"
        )
        clean_pair = source is not None and row["artifact_family"] == source["artifact_family"] == "none"
        row.update({"followup_same_clean_reference": matched, "followup_clean_pair": clean_pair})
        if not is_followup:
            continue
        name = "neighbor" if row["strategy"] == NEIGHBOR else "repeat"
        totals[f"{name}_calls"] += 1
        totals[f"{name}_corroborated"] += row["followup_outcome"] == "corroborated"
        totals[f"{name}_different"] += row["followup_outcome"] == "different"
        totals[f"{name}_inconclusive"] += row["followup_outcome"] == "inconclusive"
        totals[f"{name}_recovered_candidate"] += row["followup_outcome"] == "recovered_candidate"
        totals[f"{name}_recovered_common"] += row["followup_outcome"] == "recovered_common"
        totals[f"{name}_clean_pairs"] += clean_pair
        totals[f"{name}_new_regions"] += row["new_discovery"]
        totals[f"{name}_corroborated_same_reference"] += row["followup_outcome"] == "corroborated" and matched
        totals[f"{name}_corroborated_injected"] += row["followup_outcome"] == "corroborated" and not clean_pair
    fields = ("calls", "corroborated", "different", "inconclusive", "recovered_candidate", "recovered_common",
              "clean_pairs", "new_regions", "corroborated_same_reference", "corroborated_injected")
    return {f"check_{name}_{field}": totals[f"{name}_{field}"] for name in ("neighbor", "repeat") for field in fields}


def _execute(case):
    models, evaluators, quick, arms = _WORK
    model = models[case.preset]
    reference, switch = evaluators[case.preset]
    scorer = ObservationScorer(model)
    base = _worker_scope(case.preset)
    episodes, all_actions = [], []
    for name, (_, strategy) in arms.items():
        if strategy is not None and quick:
            strategy = replace(strategy, neighbor_limit=min(3, strategy.neighbor_limit),
                               repeat_limit=min(3, strategy.repeat_limit))
        truth = []
        instrument = ControlledMicroscope(case.preset, case.scenario, case.seed, truth, base_scope=base)
        policy = "maximin" if name == "maximin" else "gp_qc"
        actions = run_policy(instrument, model, policy, case.seed, budget=case.budget,
                             max_repeats=case.max_repeats, scorer=scorer, group_plan=strategy)
        for row in actions:
            for field in FOLLOWUP_COLUMNS:
                row.setdefault(field, None)
        metrics = annotate_and_score(case, name, actions, truth, reference, switch)
        metrics.update(_score_followups(actions))
        metrics["acquisition_groups_visited"] = actions[-1]["groups_seen"]
        episodes.append(metrics)
        all_actions.extend(actions)
    return episodes, all_actions


def _segment_diagnostics(scene):
    rows = []
    opening = scene.opening
    delta = np.r_[np.abs(np.diff(opening, axis=0)).ravel(), np.abs(np.diff(opening, axis=1)).ravel()]
    extreme = delta >= np.quantile(delta, .90)
    for key, kind, count in (("blocks_gp", "blocks", 64), ("slico_gp", "slico", 64),
                             ("slico_32", "slico", 32), ("slico_128", "slico", 128)):
        labels = partition(scene.topography, kind, count)
        within = np.r_[(np.diff(labels, axis=0) == 0).ravel(), (np.diff(labels, axis=1) == 0).ravel()]
        sizes = np.bincount(labels.ravel())
        rows.append({
            "preset": scene.name, "arm": key, "requested_groups": count, "actual_groups": len(sizes),
            "min_pixels": int(sizes.min()), "median_pixels": float(np.median(sizes)),
            "max_pixels": int(sizes.max()), "within_group_pairs": int(within.sum()),
            "within_group_large_opening_difference": float(extreme[within].mean()) if within.any() else None,
            "across_group_large_opening_difference": float(extreme[~within].mean()) if (~within).any() else None,
        })
    return rows


def run_superpixels(output, profile="quick", workers=1, progress=print):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if profile not in {"quick", "full", "coverage", "checks"} or workers < 1:
        raise ValueError("Use quick, full, coverage or checks with at least one worker")
    start = perf_counter()
    quick = profile == "quick"
    coverage = profile == "coverage"
    checks = profile == "checks"
    arms, pairs = {
        "coverage": (COVERAGE_ARMS, COVERAGE_PAIRS), "checks": (CHECK_ARMS, CHECK_PAIRS),
    }.get(profile, (ARMS, PAIRS))
    first = {"coverage": 8314, "checks": 9314}.get(profile, 7314)
    seeds = [first] if quick else list(range(first, first + 20))
    presets = PRESETS[:1] if quick else PRESETS
    scenarios = {
        "quick": ("mixed",), "coverage": ("replay", "mixed"), "checks": ("mixed", "drift_holdout"),
    }.get(profile, SCENARIOS)
    budget, repeat_limit = (40, 3) if quick else (200, 10)
    scenes = {name: load_scene(name) for name in PRESETS}
    models, evaluators, patches = {}, {}, []
    with threadpool_limits(limits=1):
        for name in presets:
            progress(f"Fitting previous QC and opening score with {name} held out", flush=True)
            development = [scene for label, scene in scenes.items() if label != name]
            scene = scenes[name]
            models[name] = train_models(development, quick, "opening")
            evaluators[name] = scene.regions, scene.geometry.switching_reference(scene.cube)[0]
            patches.extend(_segment_diagnostics(scene))
    cases = [Case(name, scenario, seed, budget, repeat_limit)
             for name in presets for scenario in scenarios for seed in seeds]
    results = []
    with _text_output(output / "calls.csv.gz") as file:
        def consume(iterator):
            writer = None
            for count, (episodes, calls) in enumerate(iterator, 1):
                if writer is None:
                    writer = csv.DictWriter(file, calls[0].keys())
                    writer.writeheader()
                writer.writerows(calls)
                results.extend(episodes)
                if count in {1, len(cases)} or count % 20 == 0:
                    progress(f"Completed {count}/{len(cases)} paired cases ({len(results)} episodes)", flush=True)

        arguments = (models, evaluators, quick, arms)
        if workers == 1:
            with threadpool_limits(limits=1):
                _install(*arguments)
                consume(map(_execute, cases))
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_install, initargs=arguments) as pool:
                consume(pool.map(_execute, cases))
    _write_rows(output / "episodes.csv", results)
    _write_rows(output / "paired_differences.csv", _comparisons(results, pairs, revision=True))
    _write_rows(output / "segment_diagnostics.csv", patches)
    manifest = {
        "profile": profile, "budget": budget, "seeds": seeds, "scenarios": scenarios,
        "episodes": len(results), "preset_hashes": {name: scene.dataset_sha256 for name, scene in scenes.items()},
        "folds": {name: fitted.report for name, fitted in models.items()},
        "packages": {name: version(name) for name in ("mexpsimu", "scikit-image", "numpy", "scikit-learn")},
        "arms": {name: {"label": label, **(vars(plan) if plan is not None else {})}
                 for name, (label, plan) in arms.items()},
        "settings": {
            "input": "topography only", "slico_compactness_initial": .1, "gp_ucb": "mean + 1.5 SD",
            "group_priority": "nonnegative UCB / (1 + calls in group) ** coverage_power",
            "coverage_only": "ordinary GP on regular turns; highest GP-UCB among least-sampled groups on coverage turns",
            "warmup": 12, "unrestricted_coverage_every": 4, "candidate_pool": 256,
            "neighbor_search_count": NEIGHBOR_CANDIDATES, "neighbor_relative_rms_tolerance": NEIGHBOR_TOLERANCE,
            "repeat_relative_rms_tolerance": REPEAT_TOLERANCE, "followup_cap_each": repeat_limit,
            "followup_checks_per_group_per_kind": 1,
            "interpretation": "Existing PTO maps; seed intervals conditional on those maps. Replay repeats are synthetic.",
        },
        "post_hoc_coverage_sensitivity": coverage, "post_hoc_coverage_followups": checks,
        "reference_regions": {name: int(pair[0].max()) for name, pair in evaluators.items()},
        "switch_reference_regions": {name: int(pair[1].max()) for name, pair in evaluators.items()},
        "runtime_seconds": round(perf_counter() - start, 2),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    from .superpixel_report import make_superpixel_report

    make_superpixel_report(output, scenes, manifest)
    return manifest
