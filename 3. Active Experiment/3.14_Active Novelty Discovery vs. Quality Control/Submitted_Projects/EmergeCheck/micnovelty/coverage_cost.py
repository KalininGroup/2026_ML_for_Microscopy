"""Measure the calls to full reference-region discovery in the frozen replay protocol."""

from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .agent import GaussianProcess, ObservationScorer, run_policy
from .benchmark import Case, _worker_scope, _write_rows, annotate_and_score, run_paired_cases
from .kernels import KERNELS
from .models import ACCEPT, NOVELTY, train_models
from .report import read_csv
from .simulator import ControlledMicroscope, PRESETS, load_scene


POLICY = "gp_qc"
KERNEL = "m52_default"
SCENARIO = "mixed"
CHECKPOINTS = (50, 100, 200)
_STATE = None
_THREADS = None


class GridGaussianProcess:
    """Exact rank-one GP conditioning, cached at the finite grid of candidates."""

    def __init__(self, covariates, budget, *, kernel):
        self.points = covariates
        self.kernel = kernel
        self.indices = {row.tobytes(): i for i, row in enumerate(covariates)}
        self.mean = .50
        self.variance = .30**2
        self.noise = .12**2
        self.n = 0
        self._mean = np.full(len(covariates), self.mean)
        self._variance = np.full(len(covariates), self.variance)
        self._terms = np.empty((len(covariates), budget), order="F")

    def update(self, point, score):
        idx = self.indices[point.tobytes()]
        cross = self.variance * self.kernel(self.points, point[None, :])[:, 0]
        if self.n:
            terms = self._terms[:, :self.n]
            cross -= terms @ terms[idx]
        scale = np.sqrt(max(self._variance[idx] + self.noise, 1e-12))
        factor = cross / scale
        self._terms[:, self.n] = factor
        self._mean += factor * ((score - self._mean[idx]) / scale)
        self._variance -= factor**2
        self.n += 1

    def posterior(self, candidates):
        idx = [self.indices[point.tobytes()] for point in candidates]
        return self._mean[idx], np.sqrt(np.maximum(self._variance[idx], 0.))

    def ucb(self, candidates):
        mean, sd = self.posterior(candidates)
        return mean + 1.5 * sd


def _initialize(models, references, original, use_cached_gp):
    global _STATE, _THREADS
    _STATE = models, references, original, use_cached_gp
    _THREADS = threadpool_limits(limits=1)


def _attainable_regions(case, mask, scorer, base):
    """Test feasibility with an evaluator-only microscope, never the acquisition scope."""
    truth = []
    scope = ControlledMicroscope(case.preset, case.scenario, case.seed, truth, base_scope=base)
    attainable = set()
    for row, col in np.argwhere(mask > 0):
        region = int(mask[row, col])
        if region in attainable:
            continue
        v, response = scope.spectroscopy(int(col), int(row), units="px")
        quality, rarity, _ = scorer(v, response, (int(row), int(col), 1))
        if truth[-1][3] == "none" and quality is not None and quality < ACCEPT and rarity >= NOVELTY:
            attainable.add(region)
    return attainable


def _evaluate(case):
    models, references, original, use_cached_gp = _STATE
    model = models[case.preset]
    mask = references[case.preset]
    total = int(mask.max())
    base = _worker_scope(case.preset)
    # Use a separate cache so the policy processes each requested spectrum online.
    attainable = _attainable_regions(case, mask, ObservationScorer(model), base)
    truth, found = [], set()
    discovery_calls = []
    scope = ControlledMicroscope(case.preset, case.scenario, case.seed, truth, base_scope=base)
    minimum_calls = CHECKPOINTS[-1]

    def stop_after(record):
        row, col, _, family = truth[-1]
        region = int(mask[row, col])
        if record["decision"] == "novelty" and family == "none" and region > 0 and region not in found:
            if region not in attainable:
                raise RuntimeError(f"Evaluator feasibility pass missed region {region} in {case}")
            found.add(region)
            discovery_calls.append(record["call"])
        # A complete episode stops immediately. An infeasible episode still verifies
        # the benchmark prefix and stops when its certified maximum is attained.
        return len(found) == total or (record["call"] >= minimum_calls and found == attainable)

    actions = run_policy(scope, model, POLICY, case.seed, budget=mask.size, max_repeats=0,
                         kernel=KERNELS[KERNEL],
                         gp_factory=GridGaussianProcess if use_cached_gp else GaussianProcess,
                         stop_after=stop_after)
    assert found == attainable
    evaluated = replace(case, budget=len(actions))
    summary = annotate_and_score(evaluated, POLICY, actions, truth, mask)
    fields = ("call", "row", "col", "attempt", "decision", "strategy", "artifact_family", "new_discovery")
    reference = original[case.preset, case.seed]
    matched = min(minimum_calls, len(actions))
    for action, archived in zip(actions[:matched], reference[:matched], strict=True):
        if any(str(action[key]) != archived[key] for key in fields):
            raise RuntimeError(f"Benchmark prefix changed for {case} at call {action['call']}")
    complete = len(found) == total
    if complete:
        assert discovery_calls[-1] == len(actions)
    assert summary["regions_discovered"] == len(found) and summary["repeat_calls"] == 0
    return [{"preset": case.preset, "seed": case.seed, "grid_pixels": mask.size, "regions": total,
             "reachable_regions": len(attainable), "complete": complete, "calls_observed": len(actions),
             "calls_to_100": discovery_calls[-1] if complete else None,
             "verified_prefix": matched, "discovery_calls": ",".join(map(str, discovery_calls)),
             **{f"fraction_at_{k}": sum(n <= k for n in discovery_calls) / total for k in CHECKPOINTS}}], actions


def run_coverage_cost(output, workers=4, *, use_cached_gp=True):
    archive = Path("results/full-revision")
    revision = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    recommendation = json.loads(Path("results/recheck-kernels/recommendation.json").read_text(encoding="utf-8"))
    if recommendation["recommended"] != {"structure": POLICY, "kernel": KERNEL}:
        raise ValueError("The frozen recommended policy changed")
    original = defaultdict(list)
    for row in read_csv(archive / "calls.csv.gz"):
        if row["policy"] == POLICY and row["scenario"] == SCENARIO:
            original[row["preset"], int(row["seed"])].append(row)
    scenes = {name: load_scene(name) for name in PRESETS}
    if {name: scene.dataset_sha256 for name, scene in scenes.items()} != revision["preset_hashes"]:
        raise ValueError("The simulator datasets differ from the benchmark")
    tasks = [Case(name, SCENARIO, seed, revision["budget"], 0) for name in PRESETS for seed in revision["seeds"]]
    if len(original) != len(tasks) or any(len(trace) != CHECKPOINTS[-1] for trace in original.values()):
        raise ValueError("The archived mixed benchmark is incomplete")
    with threadpool_limits(limits=1):
        models = {name: train_models([scenes[p] for p in PRESETS if p != name], quick=False,
                                     objective=revision["novelty_objective"]) for name in PRESETS}
    references = {name: scene.regions for name, scene in scenes.items()}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    episodes = run_paired_cases(tasks, workers, _initialize, (models, references, dict(original), use_cached_gp),
                               _evaluate, print, output / "calls.csv.gz")
    _write_rows(output / "episodes.csv", episodes)
    horizon = max(row["grid_pixels"] for row in episodes)
    calls = np.arange(horizon + 1)
    curves = [np.searchsorted([int(t) for t in row["discovery_calls"].split(",") if t], calls, side="right")
              / row["regions"] for row in episodes]
    average = np.mean(curves, axis=0)
    _write_rows(output / "mean_curve.csv", [{"call": int(call), "mean_fraction": float(value)}
                                             for call, value in zip(calls, average, strict=True)])
    full = [row for row in episodes if row["complete"]]
    later = sorted((row for row in full if row["calls_to_100"] > CHECKPOINTS[-1]),
                   key=lambda row: (row["calls_to_100"], row["preset"], row["seed"]))
    examples = later or sorted(full, key=lambda row: (row["calls_to_100"], row["preset"], row["seed"]))
    representative = examples[(len(examples) - 1) // 2] if examples else None
    result = {"policy": POLICY, "kernel": KERNEL, "scenario": SCENARIO, "seeds": revision["seeds"],
              "episodes": len(episodes), "complete": len(full), "complete_after_200": len(later),
              "verified_prefix_calls": sum(row["verified_prefix"] for row in episodes),
              "mean_fraction": {str(k): float(average[k]) for k in (*CHECKPOINTS, horizon)},
              "horizon": horizon, "last_observed": max(row["calls_observed"] for row in episodes),
              "example_rule": "Lower median among complete episodes requiring more than 200 calls; "
                              "if none, lower median among all complete episodes.",
              "example": representative, "seed_scope": "Same preset, seeds and mixed faults as the revision.",
              "censoring": "A separate exhaustive check of reference pixels establishes attainable regions. "
                           "With no repeat, the trajectory is flat after every attainable region is discovered.",
              "preset_hashes": revision["preset_hashes"]}
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
