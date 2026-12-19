"""Opt-in diagnostic and confirmatory tests against the archived GP + QC benchmark."""

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
from threadpoolctl import threadpool_limits

from .agent import ObservationScorer, run_policy
from .benchmark import Case, _offline_panel, _worker_scope, _write_rows, annotate_and_score, run_paired_cases
from .external import BUDGET, EXTERNAL_RULES, FILENAME, SEEDS as PZT_SEEDS, ExternalReplay, _quality_panel, load_external
from .improvement_features import QC_WIDTHS, quality_width
from .kernels import KERNELS
from .models import NOVELTY, train_models
from .report import read_csv
from .signals import CycleGeometry
from .simulator import ControlledMicroscope, PRESETS, load_scene, rng_for


REFERENCE = Path("results/full-revision")
PZT_REFERENCE = Path("results/external")
NEW_SEEDS = tuple(range(14401, 14421))
DRIFT_CASES = ("drift_step", "drift_smooth")
OFFICIAL = "published_gp_qc"
ARTIFACT_MARGIN = .25
AUC_MARGIN = .02
CENTER_MINIMUM = .01
RETENTION_MARGIN = .05
DRIFT_LIMIT = .60
BOOTSTRAPS = 4000
METRICS = ("discovery_auc", "fraction_discovered", "switch_discovery_auc", "accepted_artifacts",
           "artifact_acceptance", "false_nominations", "nominations_outside_reference", "nominated_artifacts",
           "regions_retained", "discovered_at_50", "discovered_at_100", "discovered_at_200")
_WORKER = None
_LIMIT = None


@dataclass(frozen=True)
class Arm:
    name: str
    quality: str = "previous"
    novelty: str = "opening"
    policy: str = "gp_qc"
    diversity: bool = False
    quality_weighted: bool = False

    @property
    def model_key(self):
        return self.quality, self.novelty


@dataclass(frozen=True, slots=True)
class ArchivedCall:
    row: int
    col: int
    attempt: int
    strategy: str
    decision: str
    artifact: str
    accepted: bool
    quality: float | None
    rarity: float | None


def _digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _mask_digest(mask):
    shape = np.asarray(mask.shape, dtype="<i8").tobytes()
    return sha256(shape + np.asarray(mask, dtype="<i4").tobytes()).hexdigest()


def _freeze(output, scenes, profile, workers):
    revision = _load(REFERENCE / "manifest.json")
    if {name: scene.dataset_sha256 for name, scene in scenes.items()} != revision["preset_hashes"]:
        raise ValueError("The simulator recordings differ from the archived benchmark")
    if _load(REFERENCE / "selection.json")["default_policy"] != "gp_qc":
        raise ValueError("The study expects the archived GP + QC baseline")
    versions = {k: version(k) for k in ("mexpsimu", "numpy", "scipy", "scikit-learn")}
    archived = revision["packages"]
    for name, value in versions.items():
        if archived.get(name, value) != value:
            raise ValueError(f"Use the archived environment for {name}: {archived[name]}")
    known_seeds = set()
    for path in Path("results").glob("*/manifest.json"):
        known = _load(path)
        for key in ("seeds", "test_seeds", "development_seeds", "seed_order"):
            known_seeds.update(known.get(key, []))
    if known_seeds.intersection(NEW_SEEDS):
        raise ValueError("Confirmatory seeds overlap a recorded study")

    references, hashes = {}, {}
    for name, scene in scenes.items():
        center, notes = scene.geometry.switching_reference(scene.cube)
        switch_notes = {**notes, "regions": int(center.max())}
        if (switch_notes != revision["switching_reference"][name]
                or scene.opening_threshold != revision["oracle_opening_thresholds"][name]
                or int(scene.regions.max()) != revision["reference_regions"][name]):
            raise ValueError(f"Reference construction changed for {name}")
        pair = scene.regions, center
        for mask in pair:
            mask.setflags(write=False)
        references[name] = pair
        hashes[name] = dict(zip(("opening", "center"), map(_mask_digest, pair), strict=True))
    frozen_paths = [REFERENCE / name for name in ("manifest.json", "selection.json", "episodes.csv", "calls.csv.gz",
                                                 "matched_readings.csv.gz", "quality_metrics.csv")]
    frozen_paths.extend(PZT_REFERENCE / name for name in ("protocol.json", "manifest.json", "episodes.csv", "calls.csv.gz"))
    frozen = {p.as_posix(): _digest(p) for p in frozen_paths}
    _json(output / "protocol.json", {
        "baseline": asdict(Arm(OFFICIAL)), "kernel": "m52_default", "budget": revision["budget"], "max_repeats": 0,
        "development_seeds": revision["seeds"], "confirmation_seeds": NEW_SEEDS, "scenarios": revision["scenarios"],
        "recordings": revision["preset_hashes"], "reference_masks": hashes, "archived_files": frozen,
        "software": versions, "host": platform.platform(), "processor": platform.processor(),
        "python": platform.python_version(), "profile": profile, "workers": workers,
        "qc_variants": ["previous", "drift-aware", *QC_WIDTHS],
        "qc_panel": {"drift_threshold": DRIFT_LIMIT, "maximum_retention_loss": RETENTION_MARGIN,
                     "target": "PTO_BEPS_1d7um", "families": DRIFT_CASES},
        "novelty_gate": {"minimum_center_gain": CENTER_MINIMUM, "maximum_opening_loss": AUC_MARGIN},
        "confirmation_gate": {"positive_paired_lower_bound_opening_or_center": True, "auc_margin": AUC_MARGIN,
                              "artifact_margin_per_episode": ARTIFACT_MARGIN, "retention_margin": RETENTION_MARGIN},
        "selection_scenario": "mixed", "paired_bootstrap_draws": BOOTSTRAPS,
        "scope": "New seeds on previously studied PTO recordings. The PZT field is a frozen transfer check.",
    })
    return revision, references, frozen


def _assert_frozen(frozen, references, protocol):
    for path, original in frozen.items():
        if _digest(Path(path)) != original:
            raise RuntimeError(f"An archived benchmark file changed: {path}")
    for name, masks in references.items():
        expected = protocol["reference_masks"][name]
        if any(_mask_digest(mask) != expected[key] for mask, key in zip(masks, expected, strict=True)):
            raise RuntimeError(f"A frozen evaluator mask changed: {name}")
        if _digest(Path(_worker_scope(name).dataset.path)) != protocol["recordings"][name]:
            raise RuntimeError(f"A frozen simulator source changed: {name}")


def _train(development, quality="previous", novelty="opening", baseline=None):
    return train_models(development, objective=novelty, drift=quality == "drift-aware",
                        qc_variant=quality if quality in QC_WIDTHS else None, baseline_quality=baseline)


def _archive(references):
    number = lambda val: float(val) if val else None
    grouped = defaultdict(list)
    for row in read_csv(REFERENCE / "calls.csv.gz"):
        if row["policy"] != "gp_qc":
            continue
        key = row["preset"], row["scenario"], int(row["seed"])
        y, x = int(row["row"]), int(row["col"])
        opening, center = references[row["preset"]]
        if opening[y, x] != int(row["reference_region"]) or center[y, x] != int(row["switch_region"]):
            raise ValueError(f"Frozen masks disagree with the archived labels at {key}, pixel ({y}, {x})")
        grouped[key].append(ArchivedCall(y, x, int(row["attempt"]), row["strategy"],
                                         row["decision"], row["artifact_family"], row["accepted"] == "True",
                                         number(row["quality"]), number(row["rarity"])))
    return grouped


def _assert_reproduction(actions, archived, case):
    for row, old in zip(actions, archived, strict=True):
        actual = (row["row"], row["col"], row["attempt"], row["strategy"], row["decision"], row["artifact_family"],
                  row["accepted"])
        expected = (old.row, old.col, old.attempt, old.strategy, old.decision, old.artifact, old.accepted)
        if actual != expected:
            raise RuntimeError(f"Baseline changed in {case} at call {row['call']}: {actual} != {expected}")
        for key in ("quality", "rarity"):
            value = getattr(old, key)
            if value is None or row[key] is None:
                matches = value is row[key]
            else:
                matches = np.isclose(value, row[key], rtol=0, atol=1e-12)
            if not matches:
                raise RuntimeError(f"Baseline {key} changed in {case} at call {row['call']}")


def _build_scope(case, truth, field):
    if field is not None:
        return ExternalReplay(field, case.scenario, case.seed, truth)
    return ControlledMicroscope(case.preset, case.scenario, case.seed, truth, base_scope=_worker_scope(case.preset))


def _score(case, arm, actions, truth, reference):
    summary = annotate_and_score(case, arm.name, actions, truth, *reference)
    summary["artifact_acceptance"] = (summary["accepted_artifacts"] / summary["artifact_calls"]
                                      if summary["artifact_calls"] else None)
    return summary


def _episode(case, arm, model, reference, field=None, *, timing=False):
    truth = []
    scope = _build_scope(case, truth, field)
    actions = run_policy(
        scope, model, arm.policy, case.seed, budget=case.budget, max_repeats=0,
        kernel=KERNELS["m52_default"], diversity=arm.diversity, quality_weighted=arm.quality_weighted,
        scorer=ObservationScorer(model, allow_single_peak_cycle=field is not None),
        measure_processing=timing,
    )
    if any(row["attempt"] != 1 for row in actions):
        raise RuntimeError(f"Unexpected repeat in {case}")
    return _score(case, arm, actions, truth, reference), actions


def _initialize(models, references, arms, field, timing):
    global _WORKER, _LIMIT
    _WORKER = models, references, arms, field, timing
    _LIMIT = threadpool_limits(limits=1)


def _online(case):
    models, references, arms, field, timing = _WORKER
    summaries, calls = [], []
    for arm in arms:
        row, trace = _episode(case, arm, models[case.preset][arm.model_key], references[case.preset], field, timing=timing)
        summaries.append(row)
        calls.extend(trace)
    return summaries, calls


def _fixed(task):
    """Rescore exactly the acquired curve, in its original order, with fixed QC."""
    case, archived = task
    models, references, arms, _, _ = _WORKER
    model = models[case.preset]["previous", "opening_center"]
    truth, control, candidate = [], [], []
    scope = _build_scope(case, truth, None)
    geometry = None
    width = quality_width(model.drift_features, model.qc_variant)
    for call, row in enumerate(archived, 1):
        if row.attempt != 1:
            raise RuntimeError("The published fixed-trajectory test expects unique pixels")
        v, response = scope.spectroscopy(row.col, row.row, units="px")
        if truth[-1][3] != row.artifact:
            raise RuntimeError(f"Replay changed the injected fault in {case}, call {call}")
        if geometry is None:
            geometry = CycleGeometry(v)
        record = {"call": call, "row": row.row, "col": row.col, "attempt": row.attempt, "strategy": row.strategy,
                  "decision": row.decision, "accepted": row.accepted, "quality": row.quality, "rarity": row.rarity}
        control.append(record)
        updated = record.copy()
        if row.accepted:
            measured = model.features(geometry, response)
            updated["rarity"] = float(model.novelty.percentile(measured[None, width:])[0])
            updated["decision"] = "novelty" if updated["rarity"] >= NOVELTY else "valid"
        candidate.append(updated)
    reference = references[case.preset]
    return [_score(case, arm, actions, truth, reference) for arm, actions in zip(arms, (control, candidate), strict=True)], control + candidate


def _qc_study(output, scenes, development, fitted):
    panel, metrics = [], []
    variants = ("previous", "drift-aware", *QC_WIDTHS)
    for quality in variants:
        print(f"QC panel: {quality}", flush=True)
        for name, scene in scenes.items():
            if quality != "previous":
                baseline = fitted[name]["previous", "opening"]
                fitted[name][quality, "opening"] = _train(development[name], quality, baseline=baseline)
            model = fitted[name][quality, "opening"]
            readings, scores = _offline_panel(scene, model, 256, revision=True)
            panel.extend({**r, "quality_variant": quality} for r in readings)
            metrics.extend({**r, "quality_variant": quality} for r in scores)
    _write_rows(output / "matched_readings.csv.gz", panel)
    _write_rows(output / "quality_metrics.csv", metrics)
    rows = qc_gates(metrics, variants)
    _write_rows(output / "qc_gates.csv", rows)
    eligible = [r for r in rows if r["eligible"]]
    chosen = min(eligible, key=lambda r: (r["mean_1d7um_drift_accepted"], -r["worst_candidate_retention"],
                                         r["quality_variant"]), default=None)
    return chosen["quality_variant"] if chosen else "previous"


def qc_gates(metrics, variants):
    index = {(r["quality_variant"], r["preset"], r["family"]): r for r in metrics}
    rows = []
    for quality in variants:
        group = [r for r in metrics if r["quality_variant"] == quality]
        target = [r for r in group if r["preset"] == "PTO_BEPS_1d7um" and r["family"] in DRIFT_CASES]
        passed = [r["family"] for r in target if r["artifact_accepted_rate"] <= DRIFT_LIMIT]
        uniform_loss, candidate_loss = [], []
        for row in group:
            old = index["previous", row["preset"], row["family"]]
            uniform_loss.append(old["valid_reading_retention"] - row["valid_reading_retention"])
            candidate_loss.append(old["candidate_retention"] - row["candidate_retention"])
        rows.append({"quality_variant": quality,
                     "eligible": quality != "previous" and bool(passed)
                     and max(uniform_loss + candidate_loss) <= RETENTION_MARGIN,
                     "passed_1d7um_families": ",".join(passed),
                     "mean_1d7um_drift_accepted": float(np.mean([r["artifact_accepted_rate"] for r in target])),
                     "worst_uniform_loss": max(uniform_loss), "worst_candidate_loss": max(candidate_loss),
                     "worst_candidate_retention": min(r["candidate_retention"] for r in group)})
    return rows


def paired_metrics(episodes, pairs, metrics=METRICS):
    """Resample paired seeds, sharing each draw across maps for the pooled estimate."""
    index = {(r["scenario"], r["preset"], r["seed"], r["policy"]): r for r in episodes}
    rows = []
    for scenario in sorted({r["scenario"] for r in episodes}):
        keys = {(r["preset"], r["seed"]) for r in episodes if r["scenario"] == scenario}
        for scope in ("pooled", *sorted({preset for preset, _ in keys})):
            scope_keys = sorted((preset, seed) for preset, seed in keys if scope in {"pooled", preset})
            for method, baseline in pairs:
                left = [index[scenario, p, s, method] for p, s in scope_keys]
                right = [index[scenario, p, s, baseline] for p, s in scope_keys]
                for metric in metrics:
                    by_seed = defaultdict(list)
                    for (_, seed), a, b in zip(scope_keys, left, right, strict=True):
                        if a[metric] is not None and b[metric] is not None:
                            by_seed[seed].append(a[metric] - b[metric])
                    if not by_seed:
                        continue
                    delta = np.array([np.mean(by_seed[seed]) for seed in sorted(by_seed)])
                    interval = (None, None)
                    if delta.size > 1:
                        rng = rng_for("improvement-bootstrap", scope, scenario, method, baseline, metric)
                        means = rng.choice(delta, (BOOTSTRAPS, delta.size), replace=True).mean(axis=1)
                        interval = np.quantile(means, [.025, .975]).tolist()
                    rows.append({"scope": scope, "scenario": scenario, "method": method, "baseline": baseline,
                                 "metric": metric, "seeds": len(delta), "mean_delta": float(delta.mean()),
                                 "ci_low": interval[0], "ci_high": interval[1]})
    return rows


def _means(episodes):
    groups = defaultdict(list)
    for row in episodes:
        groups[row["preset"], row["scenario"], row["policy"]].append(row)
        if row["preset"] != "pooled":
            groups["pooled", row["scenario"], row["policy"]].append(row)
    return [{"scope": scope, "scenario": scenario, "policy": policy, "episodes": len(rows),
             **{m: float(np.mean([r[m] for r in rows if r[m] is not None]))
                if any(r[m] is not None for r in rows) else None for m in METRICS}}
            for (scope, scenario, policy), rows in sorted(groups.items())]


def _stage(directory, tasks, workers, models, references, arms, pairs, *, fixed=False, field=None, timing=False):
    directory.mkdir()
    print(f"{directory.name}: {len(tasks)} paired cases, {len(arms)} arms", flush=True)
    evaluations = run_paired_cases(tasks, workers, _initialize, (models, references, arms, field, timing),
                                  _fixed if fixed else _online, print, directory / "calls.csv.gz")
    comparisons = paired_metrics(evaluations, pairs)
    _write_rows(directory / "episodes.csv", evaluations)
    _write_rows(directory / "means.csv", _means(evaluations))
    _write_rows(directory / "paired.csv", comparisons)
    return comparisons


def _mixed(rows, name, reference):
    return {r["metric"]: r for r in rows if (r["scope"], r["scenario"], r["method"], r["baseline"]) ==
            ("pooled", "mixed", name, reference)}


def novelty_pass(rows):
    delta = _mixed(rows, "combined", "opening")
    return (delta["switch_discovery_auc"]["mean_delta"] >= CENTER_MINIMUM
            and delta["discovery_auc"]["mean_delta"] >= -AUC_MARGIN)


def _acquisition_winner(rows, arms):
    best = [arms[0]]
    gain = 0.
    for arm in arms[1:4]:
        delta = _mixed(rows, arm.name, arms[0].name)
        opening = delta["discovery_auc"]["mean_delta"]
        center = delta["switch_discovery_auc"]["mean_delta"]
        primary = opening if arm.novelty == "opening" else max(opening, center)
        if (primary > gain and min(opening, center) >= -AUC_MARGIN
                and delta["accepted_artifacts"]["mean_delta"] <= ARTIFACT_MARGIN):
            best, gain = [arm], primary
    return best[0]


def _confirmation(rows, qc_choice, qc_summary, candidate, profile):
    delta = _mixed(rows, candidate.name, OFFICIAL)
    opening, center = delta["discovery_auc"], delta["switch_discovery_auc"]
    distinct = candidate.model_key != ("previous", "opening") or candidate.diversity or candidate.quality_weighted
    criteria = {
        "different_config": distinct,
        "confirmatory_profile": profile == "full",
        "positive_paired_lower_bound": any(d["ci_low"] is not None and d["ci_low"] > 0 for d in (opening, center)),
        "both_auc_within_margin": min(opening["mean_delta"], center["mean_delta"]) >= -AUC_MARGIN,
        "artifacts_within_margin": delta["accepted_artifacts"]["mean_delta"] <= ARTIFACT_MARGIN,
        "retention_within_margin": (qc_choice == "previous" or
                                     max(qc_summary["worst_uniform_loss"], qc_summary["worst_candidate_loss"]) <= RETENTION_MARGIN),
    }
    return {"adopt": all(criteria.values()), "candidate": asdict(candidate), "criteria": criteria, "mixed_paired": delta}


def _timing(directory):
    durations = defaultdict(list)
    for row in read_csv(directory / "calls.csv.gz"):
        durations[row["policy"]].append(int(row["processing_ns"]) / 1e6)
    _write_rows(directory / "processing_latency.csv", [
        {"policy": name, "calls": len(values), "median_ms": float(np.median(values)),
         "p95_ms": float(np.quantile(values, .95)), "timing_scope": "Replay processing, spectroscopy excluded"}
        for name, values in sorted(durations.items())
    ])


def _report(output, chosen_qc, static, online_center, acquisition, verdict, external):
    baseline, candidate = OFFICIAL, verdict["candidate"]["name"]
    delta = verdict["mixed_paired"]
    lines = ["# Controlled GP + QC improvement tests", "",
             f"**Decision.** {'Adopt the confirmed variant.' if verdict['adopt'] else 'Keep the published GP + QC.'}", "",
             "## Development", "", f"- QC selected by the panel: `{chosen_qc}`.",
             f"- Opening + switching center passed on the fixed trajectory: {'yes' if static else 'no'}.",
             (f"- Opening + switching center passed in the fixed online acquisition test: {'yes' if online_center else 'no'}."
              if static else "- Opening + switching center exceeded the opening loss margin on the fixed trajectory."),
             f"- Selected acquisition policy: `{acquisition}`.", "", "### Quality control", "",
             "| Variant | Drift accepted at 1.7 µm | Largest loss of uniform-sample retention | Eligible |",
             "|---|---:|---:|---|"]
    for r in read_csv(output / "qc_gates.csv"):
        lines.append(f"| {r['quality_variant']} | {float(r['mean_1d7um_drift_accepted']):.1%} | "
                     f"{100 * float(r['worst_uniform_loss']):.1f} pp | {'Yes' if r['eligible'] == 'True' else 'No'} |")
    lines.extend(["", "### Discovery with fixed trajectories and active acquisition", "",
                  "| Stage | Policy | Opening AUC | Switching-center AUC | Accepted artifacts per episode |",
                  "|---|---|---:|---:|---:|"])
    for stage in ("novelty-fixed", "novelty-online", "acquisition"):
        path = output / stage / "means.csv"
        if path.is_file():
            for r in read_csv(path):
                if r["scope"] == "pooled" and r["scenario"] == "mixed":
                    lines.append(f"| {stage} | {r['policy']} | {float(r['discovery_auc']):.4f} | "
                                 f"{float(r['switch_discovery_auc']):.4f} | {float(r['accepted_artifacts']):.2f} |")
    lines.extend(["",
             "## Paired confirmation under mixed faults", "",
             f"Comparison of `{candidate}` with `{baseline}`. The interval resamples the same seeds across the maps.", "",
             "| Metric | Mean difference | 95% CI |", "|---|---:|---:|"])
    for metric, label in (("discovery_auc", "Opening AUC"), ("switch_discovery_auc", "Switching-center AUC"),
                          ("fraction_discovered", "Fraction discovered at 200 calls"),
                          ("accepted_artifacts", "Accepted artifacts per episode")):
        r = delta[metric]
        interval = "—" if r["ci_low"] is None else f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
        lines.append(f"| {label} | {r['mean_delta']:+.4f} | {interval} |")
    lines.extend(["", "Confirmation uses new seeds on the same PTO recordings. "
                  "The quick profile checks execution.", "", "## Transfer and processing", "",
                  f"PZT transfer: {external}. Calibration uses the PTO maps only."])
    transfer = output / "external/means.csv"
    if transfer.is_file():
        lines.extend(["", "| PZT under mixed faults | Opening AUC | Switching-center AUC | Accepted artifacts per episode |",
                      "|---|---:|---:|---:|"])
        for r in read_csv(transfer):
            if (r["scope"], r["scenario"]) == ("pooled", "external_mixed"):
                lines.append(f"| {r['policy']} | {float(r['discovery_auc']):.4f} | "
                             f"{float(r['switch_discovery_auc']):.4f} | {float(r['accepted_artifacts']):.2f} |")
    lines.extend(["", "| Replay processing | Median (ms) | P95 (ms) |",
                  "|---|---:|---:|"])
    for r in read_csv(output / "confirmation/processing_latency.csv"):
        lines.append(f"| {r['policy']} | {float(r['median_ms']):.2f} | {float(r['p95_ms']):.2f} |")
    lines.extend(["", "Processing time excludes spectroscopy and model fitting.", ""])
    (output / "results.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def _external(output, path, candidate, scenes, workers, profile):
    external_field, fingerprint = load_external(path)
    original = _load(PZT_REFERENCE / "manifest.json")
    if fingerprint != original["external_sha256"]:
        raise ValueError("The transfer dataset does not match the original PZT study")
    if (external_field.regions.max() != original["reference_regions"]
            or external_field.switch_regions.max() != original["secondary_regions"]):
        raise ValueError("The external reference masks differ from the original PZT study")
    pzt = "PZT-mixed-1482091"
    development = list(scenes.values())
    baseline = _train(development)
    fitted = {Arm(OFFICIAL).model_key: baseline}
    if candidate.model_key not in fitted:
        fitted[candidate.model_key] = _train(development, *candidate.model_key, baseline=baseline)
    arms = (Arm(OFFICIAL), replace(candidate, name="confirmed_candidate"),
            Arm("maximin", *candidate.model_key, policy="maximin"),
            Arm("ungated", *candidate.model_key, policy="gp_naive"))
    seeds = PZT_SEEDS if profile == "full" else PZT_SEEDS[:1]
    tasks = [Case(pzt, scenario, seed, BUDGET, 0) for scenario in EXTERNAL_RULES["scenarios"] for seed in seeds]
    refs = {pzt: (external_field.regions, external_field.switch_regions)}
    directory = output / "external"
    _stage(directory, tasks, workers, {pzt: fitted}, refs, arms,
           (("confirmed_candidate", OFFICIAL), ("confirmed_candidate", "maximin"),
            ("confirmed_candidate", "ungated")), field=external_field)
    panel = _quality_panel(external_field, {OFFICIAL: baseline, "confirmed_candidate": fitted[candidate.model_key]})
    _write_rows(directory / "quality_metrics.csv", panel)
    _json(directory / "protocol.json", {**EXTERNAL_RULES, "fingerprint": fingerprint, "seeds_evaluated": seeds,
                                        "arms": [asdict(arm) for arm in arms], "reference_masks": {
                                            "opening": _mask_digest(external_field.regions),
                                            "center": _mask_digest(external_field.switch_regions)}})
    return f"{len(tasks)} paired cases in `external/`"


def run_improvement_study(output, profile="full", workers=4, pzt=None):
    if profile not in {"quick", "full"} or workers < 1:
        raise ValueError("Choose quick or full and at least one worker")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory to preserve previous results")
    output.mkdir(parents=True, exist_ok=True)
    scenes = {name: load_scene(name) for name in PRESETS}
    revision, references, frozen = _freeze(output, scenes, profile, workers)
    protocol = _load(output / "protocol.json")
    development = {name: [scene for other, scene in scenes.items() if other != name] for name in scenes}
    archive = _archive(references)
    seed = revision["seeds"][0]
    budget = revision["budget"]
    baseline = Arm(OFFICIAL)
    pzt_path = Path(pzt or Path("data/external") / FILENAME)

    with threadpool_limits(limits=1):
        fitted = {name: {baseline.model_key: _train(development[name])} for name in scenes}
        reproduction = []
        for name in scenes:
            case = Case(name, "mixed", seed, budget, 0)
            _, actions = _episode(case, baseline, fitted[name][baseline.model_key], references[name])
            _assert_reproduction(actions, archive[name, "mixed", seed], case)
            reproduction.append({"preset": name, "seed": seed, "scenario": "mixed", "matched_calls": len(actions)})
        _write_rows(output / "reproduction.csv", reproduction)
        print("Reproduced all 600 positions, decisions and scores in the published replay", flush=True)
        chosen_qc = _qc_study(output, scenes, development, fitted)
        for name in scenes:
            fitted[name]["previous", "opening_center"] = _train(development[name], "previous", "opening_center")
            if chosen_qc != "previous":
                fitted[name][chosen_qc, "opening_center"] = _train(development[name], chosen_qc, "opening_center",
                                                                   fitted[name][baseline.model_key])
    seeds = revision["seeds"] if profile == "full" else [seed]
    scenarios = revision["scenarios"] if profile == "full" else ["mixed"]
    cases = [Case(name, scenario, s, budget, 0) for name in PRESETS for scenario in scenarios for s in seeds]
    fixed_tasks = [(case, archive[case.preset, case.scenario, case.seed]) for case in cases]
    fixed_arms = Arm("opening"), Arm("combined", novelty="opening_center")
    contrast = (("combined", "opening"),)
    static = novelty_pass(_stage(output / "novelty-fixed", fixed_tasks, workers, fitted, references,
                                 fixed_arms, contrast, fixed=True))
    online_center = False
    if static:
        online_arms = tuple(replace(arm, quality=chosen_qc) for arm in fixed_arms)
        online_center = novelty_pass(_stage(output / "novelty-online", cases, workers, fitted, references,
                                            online_arms, contrast))
    objective = "opening_center" if online_center else "opening"
    gp = Arm("gp", chosen_qc, objective)
    acquisition_arms = (gp, replace(gp, name="diversity", diversity=True),
                        replace(gp, name="quality_weighted", quality_weighted=True),
                        replace(gp, name="both", diversity=True, quality_weighted=True),
                        replace(gp, name="maximin", policy="maximin"),
                        replace(gp, name="ungated", policy="gp_naive"))
    pairs = tuple((arm.name, "gp") for arm in acquisition_arms[1:]) + (("maximin", "ungated"),)
    comparisons = _stage(output / "acquisition", cases, workers, fitted, references, acquisition_arms, pairs)
    selected_acquisition = _acquisition_winner(comparisons, acquisition_arms)
    candidate = replace(selected_acquisition, name="confirmed_candidate")
    confirmation_seeds = NEW_SEEDS if profile == "full" else NEW_SEEDS[:1]
    _json(output / "locked_candidate.json", {"quality": chosen_qc, "static_novelty_gate": static,
                                             "online_novelty_gate": online_center,
                                             "candidate": asdict(candidate), "baseline": asdict(baseline),
                                             "confirmation_seeds": confirmation_seeds})
    confirm_cases = [Case(p, scenario, s, budget, 0) for p in PRESETS for scenario in scenarios for s in confirmation_seeds]
    comparisons = _stage(output / "confirmation", confirm_cases, workers, fitted, references, (baseline, candidate),
                         ((candidate.name, OFFICIAL),), timing=True)
    _timing(output / "confirmation")
    qc_row = next(r for r in read_csv(output / "qc_gates.csv") if r["quality_variant"] == chosen_qc)
    qc_summary = {k: float(qc_row[k]) for k in ("worst_uniform_loss", "worst_candidate_loss")}
    verdict = _confirmation(comparisons, chosen_qc, qc_summary, candidate, profile)
    external = (_external(output, pzt_path, candidate, scenes, workers, profile) if pzt_path.is_file() else
                f"no data file at {pzt_path}")
    verdict["external"] = external
    verdict["deployment"] = verdict["candidate"] if verdict["adopt"] else asdict(baseline)
    _assert_frozen(frozen, references, protocol)
    verdict["archive_preserved"] = True
    _json(output / "selection.json", verdict)
    _report(output, chosen_qc, static, online_center, selected_acquisition.name, verdict, external)
    return verdict
