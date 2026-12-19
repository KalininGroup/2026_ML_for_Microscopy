"""Confirmatory test of two opt-in refinements against the published GP + QC policy.

Amplitude-free QC removes the only quality descriptor that carries absolute signal scale.
Spending rejections lets a rejected reading use up the exploration bonus at its site.
The published policy stays the default; both switches are off unless an arm enables them.
"""

from collections import defaultdict
from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .agent import ObservationScorer, run_policy
from .benchmark import Case, _offline_panel, _worker_scope, _write_rows, annotate_and_score, run_paired_cases
from .external import EXTERNAL_RULES, FILENAME, SEEDS as PZT_SEEDS, ExternalReplay, load_external
from .improvement_study import ARTIFACT_MARGIN, AUC_MARGIN, BOOTSTRAPS, RETENTION_MARGIN, paired_metrics
from .models import train_models
from .report import read_csv
from .simulator import ControlledMicroscope, PRESETS, load_scene


REFERENCE = Path("results/full-revision")
CONFIRMATION_SEEDS = tuple(range(52001, 52021))
EXPLORATORY_SEEDS = tuple(range(27001, 27021))
PUBLISHED, UNGATED = "published_gp_qc", "ungated_gp"
PZT = "PZT-mixed-1482091"
METRICS = ("discovery_auc", "fraction_discovered", "switch_discovery_auc", "accepted_artifacts", "artifact_calls",
           "abstentions", "nominations", "false_nominations", "nominated_artifacts", "regions_retained")
_WORKER = None
_LIMIT = None


@dataclass(frozen=True)
class Arm:
    name: str
    policy: str = "gp_qc"
    quality: str = "previous"
    spend_rejected: bool = False


ARMS = (
    Arm(PUBLISHED),
    Arm(UNGATED, policy="gp_naive"),
    Arm("spend_rejected", spend_rejected=True),
    Arm("amplitude_free", quality="amplitude_free"),
    Arm("amplitude_free_spend", quality="amplitude_free", spend_rejected=True),
)
CANDIDATES = tuple(arm.name for arm in ARMS[2:])
PAIRS = (*((name, PUBLISHED) for name in CANDIDATES), (PUBLISHED, UNGATED),
         *((name, UNGATED) for name in CANDIDATES), ("amplitude_free_spend", "amplitude_free"))
LABELS = {
    PUBLISHED: "Published GP + QC", UNGATED: "GP, no QC", "spend_rejected": "Rejections spend the bonus",
    "amplitude_free": "Amplitude-free QC", "amplitude_free_spend": "Amplitude-free QC + spent rejections",
}


def _json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _recorded_seeds(own):
    """Every seed list in a saved study, except the caller's own so that it can be rerun elsewhere."""
    known = set()
    for path in (*Path("results").glob("*/manifest.json"), *Path("results").glob("*/protocol.json")):
        if path.parent.name.startswith(own):
            continue
        for key, value in _load(path).items():
            if "seed" in key and isinstance(value, list):
                known.update(v for v in value if isinstance(v, int))
    return known


def _initialize(models, references, arms, field):
    global _WORKER, _LIMIT
    _WORKER = models, references, arms, field
    _LIMIT = threadpool_limits(limits=1)


def _evaluate(case):
    models, references, arms, field = _WORKER
    scorers = {name: ObservationScorer(model, allow_single_peak_cycle=field is not None)
               for name, model in models[case.preset].items()}
    summaries, calls = [], []
    for arm in arms:
        truth = []
        scope = (ExternalReplay(field, case.scenario, case.seed, truth) if field is not None else
                 ControlledMicroscope(case.preset, case.scenario, case.seed, truth,
                                      base_scope=_worker_scope(case.preset)))
        actions = run_policy(scope, models[case.preset][arm.quality], arm.policy, case.seed, budget=case.budget,
                             max_repeats=0, scorer=scorers[arm.quality], spend_rejected=arm.spend_rejected)
        summaries.append(annotate_and_score(case, arm.name, actions, truth, *references[case.preset]))
        calls.extend(actions)
    return summaries, calls


def _means(episodes):
    groups = defaultdict(list)
    for row in episodes:
        groups[row["preset"], row["scenario"], row["policy"]].append(row)
        groups["pooled", row["scenario"], row["policy"]].append(row)
    return [{"scope": scope, "scenario": scenario, "policy": policy, "episodes": len(rows),
             **{m: float(np.mean([r[m] for r in rows if r[m] is not None]))
                if any(r[m] is not None for r in rows) else None for m in METRICS}}
            for (scope, scenario, policy), rows in sorted(groups.items())]


def _stage(directory, cases, workers, models, references, *, field=None, calls=False):
    directory.mkdir()
    print(f"{directory.name}: {len(cases)} paired cases, {len(ARMS)} arms", flush=True)
    episodes = run_paired_cases(cases, workers, _initialize, (models, references, ARMS, field), _evaluate, print,
                                directory / "calls.csv.gz" if calls else None)
    paired = paired_metrics(episodes, PAIRS, METRICS)
    _write_rows(directory / "episodes.csv", episodes)
    _write_rows(directory / "means.csv", _means(episodes))
    _write_rows(directory / "paired.csv", paired)
    return episodes, paired


def _assert_reproduction(episodes):
    """The two unchanged arms must return the archived benchmark episodes exactly."""
    archive = {(r["preset"], r["scenario"], int(r["seed"]), r["policy"]): r
               for r in read_csv(REFERENCE / "episodes.csv")}
    rows = []
    for arm, old in ((PUBLISHED, "gp_qc"), (UNGATED, "gp_naive")):
        matched = 0
        for row in episodes:
            if row["policy"] != arm:
                continue
            previous = archive[row["preset"], row["scenario"], row["seed"], old]
            for key in ("discovery_auc", "fraction_discovered", "accepted_artifacts", "artifact_calls",
                        "abstentions", "nominations"):
                if not np.isclose(float(previous[key]), row[key], rtol=0, atol=1e-12):
                    raise RuntimeError(f"{arm} no longer reproduces {key} for {row['preset']} seed {row['seed']}")
            matched += 1
        rows.append({"arm": arm, "archived_policy": old, "matched_episodes": matched})
    return rows


def _panel(scenes, fitted):
    metrics = []
    for name, scene in scenes.items():
        for quality, model in fitted[name].items():
            _, scores = _offline_panel(scene, model, 256, revision=True)
            metrics.extend({"quality_variant": quality, **row} for row in scores)
    return metrics


def _retention_loss(panel):
    index = {(r["quality_variant"], r["preset"], r["family"]): r for r in panel}
    losses = []
    for (quality, preset, family), row in index.items():
        if quality == "amplitude_free":
            old = index["previous", preset, family]
            losses.append(old["valid_reading_retention"] - row["valid_reading_retention"])
            losses.append(old["candidate_retention"] - row["candidate_retention"])
    return max(losses)


def _delta(paired, scenario, method, baseline, metric):
    return next(r for r in paired if (r["scope"], r["scenario"], r["method"], r["baseline"], r["metric"]) ==
                ("pooled", scenario, method, baseline, metric))


def gate(paired, scenarios, retention_loss):
    """Apply the project's existing promotion margins to each candidate."""
    verdicts = {}
    for name in CANDIDATES:
        auc = _delta(paired, "mixed", name, PUBLISHED, "discovery_auc")
        artifacts = _delta(paired, "mixed", name, PUBLISHED, "accepted_artifacts")
        worst = min(_delta(paired, s, name, PUBLISHED, "discovery_auc")["mean_delta"] for s in scenarios)
        criteria = {
            "positive_paired_lower_bound_auc_mixed": auc["ci_low"] is not None and auc["ci_low"] > 0,
            "auc_within_margin_every_scenario": worst >= -AUC_MARGIN,
            "artifacts_within_margin_mixed": artifacts["mean_delta"] <= ARTIFACT_MARGIN,
            "retention_within_margin": name == "spend_rejected" or retention_loss <= RETENTION_MARGIN,
        }
        verdicts[name] = {"promote": all(criteria.values()), "criteria": criteria,
                          "worst_scenario_auc_delta": worst}
    return verdicts


def _interval(row, digits=3):
    if row["ci_low"] is None:
        return f"{row['mean_delta']:+.{digits}f}"
    return f"{row['mean_delta']:+.{digits}f} [{row['ci_low']:+.{digits}f}, {row['ci_high']:+.{digits}f}]"


def _report(output, profile, budget, seeds, scenarios, verdicts, panel, external):
    means = {(r["scope"], r["scenario"], r["policy"]): r for r in read_csv(output / "confirmation/means.csv")}
    paired = [{**r, "mean_delta": float(r["mean_delta"]),
               "ci_low": float(r["ci_low"]) if r["ci_low"] else None,
               "ci_high": float(r["ci_high"]) if r["ci_high"] else None}
              for r in read_csv(output / "confirmation/paired.csv")]
    value = lambda scope, scenario, arm, metric: float(means[scope, scenario, arm][metric])
    promoted = [LABELS[name] for name, verdict in verdicts.items() if verdict["promote"]]
    lines = [
        "# Refinement study · amplitude-free QC and spent rejections", "",
        f"Profile **{profile}** · {budget} calls · confirmation seeds {seeds[0]}–{seeds[-1]} · "
        "leave-one-map-out on the three PTO recordings", "",
        "**Decision.** " + (f"Promotion gate met by: {', '.join(promoted)}." if promoted else
                            "No candidate meets every promotion margin. The published GP + QC stays the default.")
        + " The switches are opt-in and the archived benchmark reproduces exactly with both off.", "",
        "The candidates came from two observations in the archived logs. The published gate abstains on about a "
        "third of the calls on the 1.7 µm map, and it spends more calls on injected faults than the ungated "
        "control. Exploratory runs on the benchmark seeds and on scratch seeds "
        f"{EXPLORATORY_SEEDS[0]}–{EXPLORATORY_SEEDS[-1]} shaped the candidates. "
        "The confirmation seeds were first used here.", "",
        "## Mixed faults", "",
        "| Policy | Discovery AUC | Final regions (%) | Accepted artifacts | Calls on injected faults | "
        "Inconclusive calls | Artifacts nominated |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        get = lambda metric: value("pooled", "mixed", arm.name, metric)
        lines.append(f"| {LABELS[arm.name]} | {get('discovery_auc'):.3f} | {100 * get('fraction_discovered'):.1f} | "
                     f"{get('accepted_artifacts'):.2f} | {get('artifact_calls'):.2f} | {get('abstentions'):.1f} | "
                     f"{get('nominated_artifacts'):.2f} |")
    lines.extend(["", "Paired differences under mixed faults, mean and 95% interval over seeds shared across maps.", "",
                  "| Comparison | Discovery AUC | Final regions | Accepted artifacts | Calls on injected faults |",
                  "|---|---:|---:|---:|---:|"])
    for method, baseline in PAIRS:
        cell = lambda metric, digits=3: _interval(_delta(paired, "mixed", method, baseline, metric), digits)
        lines.append(f"| {LABELS[method]} − {LABELS[baseline]} | {cell('discovery_auc')} | "
                     f"{cell('fraction_discovered')} | {cell('accepted_artifacts', 2)} | {cell('artifact_calls', 2)} |")
    lines.extend(["", "## Every scenario", "",
                  "Means per episode. The last column gives the paired AUC difference from the published policy.",
                  "",
                  "| Scenario | Policy | Discovery AUC | Final regions (%) | Accepted artifacts | "
                  "AUC − published |", "|---|---|---:|---:|---:|---:|"])
    for scenario in scenarios:
        for arm in ARMS:
            get = lambda metric: value("pooled", scenario, arm.name, metric)
            if arm.name == PUBLISHED:
                change = "—"
            elif arm.name == UNGATED:
                reverse = _delta(paired, scenario, PUBLISHED, UNGATED, "discovery_auc")
                change = _interval({"mean_delta": -reverse["mean_delta"],
                                    "ci_low": None if reverse["ci_high"] is None else -reverse["ci_high"],
                                    "ci_high": None if reverse["ci_low"] is None else -reverse["ci_low"]})
            else:
                change = _interval(_delta(paired, scenario, arm.name, PUBLISHED, "discovery_auc"))
            lines.append(f"| {scenario} | {LABELS[arm.name]} | {get('discovery_auc'):.3f} | "
                         f"{100 * get('fraction_discovered'):.1f} | {get('accepted_artifacts'):.2f} | {change} |")
    lines.extend(["", "## Final regions found by map · mixed faults", "",
                  "| Policy | " + " | ".join(p.removeprefix("PTO_BEPS_") for p in PRESETS) + " |",
                  "|---|" + "---:|" * len(PRESETS)])
    for arm in ARMS:
        cells = " | ".join(f"{100 * value(p, 'mixed', arm.name, 'fraction_discovered'):.1f}" for p in PRESETS)
        lines.append(f"| {LABELS[arm.name]} | {cells} |")
    lines.extend(["", "## Quality gate on the held-out panel", "",
                  "Readings without an injected fault that pass the gate, and injected readings that pass it. "
                  "Each map is scored by the model fitted on the other two.", "",
                  "| Map | QC | Clean readings kept | Reference-region readings kept | Spikes | Low SNR | "
                  "Contact loss | Clipping | Step drift |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    index = {(r["quality_variant"], r["preset"], r["family"]): r for r in panel}
    for preset in PRESETS:
        for quality in ("previous", "amplitude_free"):
            first = index[quality, preset, "spikes"]
            accepted = " | ".join(f"{100 * index[quality, preset, family]['artifact_accepted_rate']:.0f}%"
                                  for family in ("spikes", "low_snr", "contact_loss", "clipping", "drift_step"))
            lines.append(f"| {preset.removeprefix('PTO_BEPS_')} | {quality} | "
                         f"{100 * first['valid_reading_retention']:.1f}% | "
                         f"{100 * first['candidate_retention']:.1f}% | {accepted} |")
    lines.extend(["", "## Promotion gate", "",
                  f"Margins from the earlier improvement tests: paired AUC lower bound above zero under mixed faults, "
                  f"AUC loss of at most {AUC_MARGIN} in every scenario, at most {ARTIFACT_MARGIN} additional accepted "
                  f"artifacts per episode under mixed faults, and at most {100 * RETENTION_MARGIN:.0f} points of "
                  "retention loss on the panel.", "",
                  "| Candidate | AUC lower bound > 0 | AUC within margin everywhere | Artifacts within margin | "
                  "Retention within margin | Promote |", "|---|---|---|---|---|---|"])
    mark = lambda flag: "Yes" if flag else "No"
    for name, verdict in verdicts.items():
        c = verdict["criteria"]
        lines.append(f"| {LABELS[name]} | {mark(c['positive_paired_lower_bound_auc_mixed'])} | "
                     f"{mark(c['auc_within_margin_every_scenario'])} | {mark(c['artifacts_within_margin_mixed'])} | "
                     f"{mark(c['retention_within_margin'])} | {mark(verdict['promote'])} |")
    transfer = output / "external/means.csv"
    lines.extend(["", "## PZT transfer", "", external])
    if transfer.is_file():
        lines.extend(["", "| Scenario | Policy | Opening AUC | Final opening regions (%) | Accepted artifacts |",
                      "|---|---|---:|---:|---:|"])
        for r in read_csv(transfer):
            if r["scope"] == "pooled":
                lines.append(f"| {r['scenario']} | {LABELS[r['policy']]} | {float(r['discovery_auc']):.3f} | "
                             f"{100 * float(r['fraction_discovered']):.1f} | {float(r['accepted_artifacts']):.2f} |")
    lines.extend(["", "New seeds vary trajectories and injected faults on the same three PTO recordings, which "
                  "informed all earlier development. Reference regions are operational rarity targets.", ""])
    (output / "results.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def _external(output, path, scenes, workers, profile):
    field, fingerprint = load_external(path)
    development = list(scenes.values())
    fitted = {PZT: {"previous": train_models(development, objective="opening"),
                    "amplitude_free": train_models(development, objective="opening", amplitude_free=True)}}
    seeds = PZT_SEEDS if profile == "full" else PZT_SEEDS[:1]
    cases = [Case(PZT, scenario, seed, 200, 0) for scenario in EXTERNAL_RULES["scenarios"] for seed in seeds]
    _stage(output / "external", cases, workers, fitted, {PZT: (field.regions, field.switch_regions)}, field=field)
    _json(output / "external/protocol.json", {**EXTERNAL_RULES, "external_sha256": fingerprint,
                                             "seeds_evaluated": list(seeds), "arms": [asdict(a) for a in ARMS]})
    return (f"{len(cases)} paired cases on the public PZT field with models fitted on PTO only. The injected "
            "mix includes three drift families, which neither gate detects.")


def run_refinement_study(output, profile="full", workers=4, pzt=None):
    if profile not in {"quick", "full"} or workers < 1:
        raise ValueError("Choose quick or full and at least one worker")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory to preserve previous results")
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    revision = _load(REFERENCE / "manifest.json")
    scenes = {name: load_scene(name) for name in PRESETS}
    if {name: scene.dataset_sha256 for name, scene in scenes.items()} != revision["preset_hashes"]:
        raise ValueError("The simulator recordings differ from the archived benchmark")
    if set(CONFIRMATION_SEEDS) & _recorded_seeds("refinement"):
        raise ValueError("Confirmation seeds overlap a recorded study")
    full = profile == "full"
    budget = revision["budget"] if full else 40
    scenarios = revision["scenarios"] if full else ["mixed"]
    development_seeds = revision["seeds"] if full else revision["seeds"][:1]
    confirmation_seeds = CONFIRMATION_SEEDS if full else CONFIRMATION_SEEDS[:1]
    pzt_path = Path(pzt or Path("data/external") / FILENAME)
    _json(output / "protocol.json", {
        "profile": profile, "budget": budget, "max_repeats": 0, "arms": [asdict(arm) for arm in ARMS],
        "comparisons": PAIRS, "metrics": METRICS, "scenarios": scenarios,
        "development_seeds": development_seeds, "development_scenarios": ["mixed"],
        "exploratory_seeds_outside_archive": list(EXPLORATORY_SEEDS), "confirmation_seeds": list(confirmation_seeds),
        "prior_observations": (
            "Before this protocol, the candidates were run in memory on the benchmark seeds under mixed faults "
            "and on the exploratory seeds in all five scenarios. Amplitude-free QC raised mean discovery AUC in "
            "every scenario and accepted about 0.5 to 0.9 more injected readings per episode under mixed and "
            "transient faults. Spending rejections alone roughly halved calls on injected faults under mixed "
            "faults and lowered AUC under replay and transient faults."),
        "promotion_gate": {"positive_paired_lower_bound_auc_mixed": True, "auc_margin_every_scenario": AUC_MARGIN,
                           "artifact_margin_per_episode_mixed": ARTIFACT_MARGIN,
                           "retention_margin": RETENTION_MARGIN},
        "paired_bootstrap_draws": BOOTSTRAPS, "recordings": revision["preset_hashes"],
        "reference_regions": revision["reference_regions"], "workers": workers,
        "pzt_transfer": pzt_path.is_file(),
        "scope": "New seeds on previously studied PTO recordings. The published GP + QC remains the default.",
    })

    references = {}
    for name, scene in scenes.items():
        center, _ = scene.geometry.switching_reference(scene.cube)
        references[name] = (scene.regions, center)
    with threadpool_limits(limits=1):
        fitted = {}
        for name in scenes:
            development = [scene for other, scene in scenes.items() if other != name]
            fitted[name] = {"previous": train_models(development, not full, "opening"),
                            "amplitude_free": train_models(development, not full, "opening", amplitude_free=True)}
        panel = _panel(scenes, fitted)
    _write_rows(output / "qc_panel.csv", panel)

    cases = lambda seeds, names: [Case(p, s, seed, budget, 0) for p in PRESETS for s in names for seed in seeds]
    development, _ = _stage(output / "development", cases(development_seeds, ["mixed"]), workers, fitted, references)
    if full:
        _write_rows(output / "reproduction.csv", _assert_reproduction(development))
        print("The published and ungated arms reproduce the archived mixed-fault episodes", flush=True)
    _, paired = _stage(output / "confirmation", cases(confirmation_seeds, scenarios), workers, fitted, references,
                       calls=True)
    retention_loss = _retention_loss(panel)
    verdicts = gate(paired, scenarios, retention_loss)
    external = "Skipped because the verified PZT file was unavailable."
    if pzt_path.is_file():
        external = _external(output, pzt_path, scenes, workers, profile)
    _json(output / "verdict.json", {"candidates": verdicts, "default_policy": PUBLISHED,
                                    "worst_panel_retention_loss": retention_loss,
                                    "confirmatory_profile": full})
    _json(output / "manifest.json", {
        "profile": profile, "budget": budget, "scenarios": scenarios, "confirmation_seeds": list(confirmation_seeds),
        "development_seeds": development_seeds, "arms": {arm.name: LABELS[arm.name] for arm in ARMS},
        "preset_hashes": revision["preset_hashes"],
        "packages": {pkg: version(pkg) for pkg in ("mexpsimu", "numpy", "scipy", "scikit-learn")},
        "runtime": {"python": platform.python_version(), "seconds": round(perf_counter() - started, 2)},
    })
    _report(output, profile, budget, confirmation_seeds, scenarios, verdicts, panel, external)
    return {"promoted": [name for name, verdict in verdicts.items() if verdict["promote"]]}
