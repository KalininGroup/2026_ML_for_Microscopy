"""Leave-one-fault-family-out test of the published quality gate, offline and in closed loop.

A gate blind to a family is the published gate refitted without that family's examples.
The burst scenario ties faults to acquisition time and keeps the published gate.
The published policy stays the default; this study only measures it.
"""

from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .benchmark import Case, _offline_panel, _write_rows, run_paired_cases
from .improvement_study import BOOTSTRAPS, Arm, _initialize, _online, paired_metrics
from .models import train_models
from .refinement_study import (
    LABELS, METRICS, PUBLISHED, REFERENCE, UNGATED, _assert_reproduction, _interval, _json, _load, _means,
    _recorded_seeds,
)
from .simulator import BURST_CALLS, FAMILIES, FAMILY_SCENARIOS, PREVALENCE, PRESETS, load_scene


NEW_SEEDS = tuple(range(61001, 61021))
BLIND = "blind_gp_qc"
ARMS = (Arm(PUBLISHED), Arm(UNGATED, policy="gp_naive"))
TIMING = ("transient", "burst")
GATED = ((PUBLISHED, UNGATED),)
BLIND_PAIRS = ((BLIND, PUBLISHED), (BLIND, UNGATED), *GATED)
NAMES = {**LABELS, BLIND: "GP + QC blind to the family"}
REPORTED = (("accepted_artifacts", 2), ("nominated_artifacts", 2), ("discovery_auc", 3), ("fraction_discovered", 3))
PILOT = {
    "spikes": {"seen": (.10, .28), "unseen": (.79, 1.)}, "low_snr": {"seen": (.02, .19), "unseen": (.36, .70)},
    "contact_loss": {"seen": (0., 0.), "unseen": (0., 0.)}, "clipping": {"seen": (0., 0.), "unseen": (.60, .98)},
}


def _blind_arm(family):
    return Arm(BLIND, quality=f"without_{family}")


def _fit(development, quick):
    gates = {ARMS[0].model_key: train_models(development, quick, "opening")}
    for family in FAMILIES:
        gates[_blind_arm(family).model_key] = train_models(
            development, quick, "opening", fault_families=tuple(f for f in FAMILIES if f != family))
    return gates


def _offline(panel, fitted):
    """Pair the gate that saw each family with the gate that did not, on identical readings."""
    rows = []
    for family in FAMILIES:
        for scope in (*PRESETS, "pooled"):
            for exposure, arm in (("seen", ARMS[0]), ("unseen", _blind_arm(family))):
                group = [r for r in panel if r["gate"] == arm.quality and r["family"] == family
                         and scope in {"pooled", r["preset"]}]
                mean = lambda key: float(np.mean([r[key] for r in group]))
                accepted, rejected = mean("artifact_accepted_rate"), mean("artifact_rejected_rate")
                rows.append({
                    "scope": scope, "family": family, "exposure": exposure,
                    "classifier": None if scope == "pooled" else fitted[scope][arm.model_key].report["selected"],
                    "positions": sum(r["positions"] for r in group), "accepted": accepted, "rejected": rejected,
                    "abstained": 1 - accepted - rejected, "clean_retention": mean("valid_reading_retention"),
                    "candidate_retention": mean("candidate_retention"),
                })
    return rows


def _report(output, profile, budget, seeds, offline, means, paired, matched):
    short = lambda scope: scope.removeprefix("PTO_BEPS_")
    gate = {(r["scope"], r["family"], r["exposure"]): r for r in offline}
    average = {(r["scope"], r["scenario"], r["policy"]): r for r in means}
    delta = {(r["scope"], r["scenario"], r["method"], r["baseline"], r["metric"]): r for r in paired}
    differences = lambda *key: " | ".join(_interval(delta[*key, metric], digits) for metric, digits in REPORTED)

    def averages(scenario, arm):
        row = average["pooled", scenario, arm]
        return (f"{row['artifact_calls']:.2f} | {row['accepted_artifacts']:.2f} | {row['nominated_artifacts']:.2f} | "
                f"{row['discovery_auc']:.3f} | {100 * row['fraction_discovered']:.1f}")

    mean_header = "Calls on faults | Accepted artifacts | Artifacts nominated | Discovery AUC | Final regions (%) |"
    delta_header = "Accepted artifacts | Artifacts nominated | Discovery AUC | Final regions (fraction) |"
    lines = [
        "# Unseen-fault study · quality gate without one fault family", "",
        f"Profile **{profile}** · {budget} calls · seeds {seeds[0]}–{seeds[-1]} · leave-one-map-out on the three PTO "
        "recordings", "",
        "The published gate learned all four synthetic families. Each blind gate is the same model refitted without "
        "one of them. \"Unseen\" still means a synthetic fault from this project's generator, not a real instrument "
        "fault. A pilot preceded this protocol, so the offline part is a check of a known effect.", "",
        (f"The published and ungated arms reproduce {matched} archived mixed-fault episodes (`reproduction.csv`)."
         if matched else "The quick profile does not check the archived episodes."), "",
        "## Offline panel", "",
        "Share of faulty readings accepted, rejected and left inconclusive, and share of clean readings kept. Each cell "
        "is seen → unseen, in percent, on identical readings. Pooled is the mean of the maps (`offline.csv`).", "",
        "| Family | Map | Accepted | Rejected | Inconclusive | Clean kept |", "|---|---|---:|---:|---:|---:|",
    ]
    for family in FAMILIES:
        for scope in (*PRESETS, "pooled"):
            pair = [gate[scope, family, exposure] for exposure in ("seen", "unseen")]
            cells = " | ".join(" → ".join(f"{100 * row[key]:.1f}" for row in pair)
                               for key in ("accepted", "rejected", "abstained", "clean_retention"))
            lines.append(f"| {family} | {short(scope)} | {cells} |")
    lines.extend(["", "Accepted share, lowest to highest map, against the pilot ranges recorded in `protocol.json`.", "",
                  "| Family | Pilot seen | Seen | Pilot unseen | Unseen |", "|---|---:|---:|---:|---:|"])
    for family in FAMILIES:
        cells = []
        for exposure in ("seen", "unseen"):
            observed = [gate[p, family, exposure]["accepted"] for p in PRESETS]
            cells.extend(f"{100 * low:.0f}–{100 * high:.0f}%"
                         for low, high in (PILOT[family][exposure], (min(observed), max(observed))))
        lines.append(f"| {family} | {' | '.join(cells)} |")
    lines.extend(["", "## Closed loop with a single fault family", "",
                  f"In each scenario {100 * PREVALENCE:.0f}% of the readings carry that family. Means per episode, pooled "
                  "over maps (`means.csv`).", "",
                  f"| Family | Policy | {mean_header}", "|---|---|" + "---:|" * 5])
    for scenario, family in FAMILY_SCENARIOS.items():
        for arm in (PUBLISHED, BLIND, UNGATED):
            lines.append(f"| {family} | {NAMES[arm]} | {averages(scenario, arm)} |")
    lines.extend(["", "Paired differences, mean and 95% interval over seeds shared across maps (`paired.csv`).", "",
                  f"| Family | Comparison | {delta_header}", "|---|---|" + "---:|" * 4])
    for scenario, family in FAMILY_SCENARIOS.items():
        for method, baseline in BLIND_PAIRS:
            lines.append(f"| {family} | {NAMES[method]} − {NAMES[baseline]} | "
                         f"{differences('pooled', scenario, method, baseline)} |")
    lines.extend(["", "The same cost of blindness by map, blind gate minus published gate.", "",
                  f"| Family | Map | {delta_header}", "|---|---|" + "---:|" * 4])
    for scenario, family in FAMILY_SCENARIOS.items():
        for preset in PRESETS:
            lines.append(f"| {family} | {short(preset)} | {differences(preset, scenario, BLIND, PUBLISHED)} |")
    lines.extend(["", "## Faults in bursts", "",
                  f"Both scenarios use all four families at {100 * PREVALENCE:.0f}% prevalence. In `burst` a run of calls "
                  f"shares one family and lasts {BURST_CALLS} calls on average. Realized prevalence varies between "
                  "episodes, so read accepted artifacts next to calls on faults. Pooled over maps.", "",
                  f"| Scenario | Policy | {mean_header}", "|---|---|" + "---:|" * 5])
    for scenario in TIMING:
        for arm in (PUBLISHED, UNGATED):
            lines.append(f"| {scenario} | {NAMES[arm]} | {averages(scenario, arm)} |")
    lines.extend(["", "Published gate minus ungated GP within each scenario, then burst minus transient within each "
                  "policy.", "",
                  f"| Comparison | Map | {delta_header}", "|---|---|" + "---:|" * 4])
    for scope in (*PRESETS, "pooled"):
        for scenario in TIMING:
            lines.append(f"| Published − ungated, {scenario} | {short(scope)} | "
                         f"{differences(scope, scenario, *GATED[0])} |")
        for arm in (PUBLISHED, UNGATED):
            lines.append(f"| Burst − transient, {NAMES[arm]} | {short(scope)} | "
                         f"{differences(scope, 'burst_minus_transient', f'{arm}_burst', f'{arm}_transient')} |")
    lines.extend([
        "", "## Limits", "",
        "- Intervals resample seeds on three fixed recordings. They describe trajectory and fault variation and are not "
        "evidence of generalization to new samples.",
        "- Outside `burst`, a fault depends on position and attempt, so paired arms meet the same fault at the same "
        "position. In `burst` it depends on the call index: paired arms share the fault timeline and call count, and "
        "meet those faults at different positions.",
        "- Removing a family also gives the remaining ones more training examples, and model selection may pick "
        "another classifier. Both are part of the measured difference; `offline.csv` names the classifier.",
        "- Reference regions are operational rarity targets. Comparisons are not corrected for multiplicity.", "",
    ])
    (output / "results.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def run_unseen_fault_study(output, profile="full", workers=4):
    if profile not in {"quick", "full"} or workers < 1:
        raise ValueError("Choose quick or full and at least one worker")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory to preserve previous results")
    started = perf_counter()
    revision = _load(REFERENCE / "manifest.json")
    scenes = {name: load_scene(name) for name in PRESETS}
    if {name: scene.dataset_sha256 for name, scene in scenes.items()} != revision["preset_hashes"]:
        raise ValueError("The simulator recordings differ from the archived benchmark")
    if set(NEW_SEEDS) & _recorded_seeds("unseen-faults"):
        raise ValueError("The new seeds overlap a recorded study")
    full = profile == "full"
    budget = revision["budget"] if full else 40
    seeds = NEW_SEEDS if full else revision["seeds"][:1]  # A smoke test must not look at the new seeds.
    stages: list[tuple] = [((scenario,), (*ARMS, _blind_arm(family)), BLIND_PAIRS) for scenario, family in FAMILY_SCENARIOS.items()]
    stages.append((TIMING, ARMS, GATED))
    output.mkdir(parents=True, exist_ok=True)
    _json(output / "protocol.json", {
        "profile": profile, "budget": budget, "max_repeats": 0, "metrics": METRICS,
        "stages": [{"scenarios": names, "arms": [asdict(arm) for arm in arms], "comparisons": pairs}
                   for names, arms, pairs in stages],
        "cross_scenario_comparison": "burst minus transient within each arm",
        "reproduction_seeds": revision["seeds"] if full else [], "seeds": list(seeds),
        "fault_prevalence": PREVALENCE,
        "burst": {"chain": "two states over the call index, started from the stationary law",
                  "mean_calls": BURST_CALLS, "exit_probability": 1 / BURST_CALLS,
                  "onset_probability": PREVALENCE / ((1 - PREVALENCE) * BURST_CALLS),
                  "family": "drawn at onset and held for the burst; severity is redrawn for every reading",
                  "pairing": "arms share the timeline of each map and seed, and meet its faults at different positions"},
        "scoring": "Every arm has its own observation scorer, because a burst reading is not identified by position.",
        "prior_observations": {
            "summary": "An exploratory pilot preceded this protocol. It refitted the gate without one family and "
                       "measured offline acceptance on 400 other positions per map. The ranges below span the three "
                       "maps. The pilot did not cover blind gates in closed loop or faults in bursts.",
            "accepted_share": PILOT},
        "paired_bootstrap_draws": BOOTSTRAPS, "recordings": revision["preset_hashes"],
        "reference_regions": revision["reference_regions"], "workers": workers,
        "scope": "Unseen families are synthetic faults on three previously studied recordings. "
                 "The published GP + QC remains the default.",
    })

    references = {name: (scene.regions, scene.geometry.switching_reference(scene.cube)[0])
                  for name, scene in scenes.items()}
    with threadpool_limits(limits=1):
        fitted = {name: _fit([scene for other, scene in scenes.items() if other != name], not full) for name in scenes}
        panel = [{"gate": quality, **row} for name, scene in scenes.items()
                 for (quality, _), model in fitted[name].items() for row in _offline_panel(scene, model, 256)[1]]
    offline = _offline(panel, fitted)
    _write_rows(output / "qc_panel.csv", panel)
    _write_rows(output / "offline.csv", offline)

    def evaluate(scenarios, seeds, arms, path=None):
        print(f"{', '.join(scenarios)}: {len(arms)} arms", flush=True)
        cases = [Case(p, s, seed, budget, 0) for p in PRESETS for s in scenarios for seed in seeds]
        return run_paired_cases(cases, workers, _initialize, (fitted, references, arms, None, False), _online, print,
                                path)

    reproduced = []
    if full:
        reproduced = evaluate(("mixed",), revision["seeds"], ARMS)
        _write_rows(output / "reproduction.csv", _assert_reproduction(reproduced))
        print("The published and ungated arms reproduce the archived mixed-fault episodes", flush=True)
    episodes, paired = [], []
    for names, arms, pairs in stages:
        rows = evaluate(names, seeds, arms, output / f"calls_{'_'.join(names)}.csv.gz")
        episodes.extend(rows)
        paired.extend(paired_metrics(rows, pairs, METRICS))
    timing = [{**r, "scenario": "burst_minus_transient", "policy": f"{r['policy']}_{r['scenario']}"}
              for r in episodes if r["scenario"] in TIMING]
    paired.extend(paired_metrics(timing, [(f"{arm.name}_burst", f"{arm.name}_transient") for arm in ARMS], METRICS))
    means = _means(episodes)
    _write_rows(output / "episodes.csv", episodes)
    _write_rows(output / "means.csv", means)
    _write_rows(output / "paired.csv", paired)
    _json(output / "manifest.json", {
        "profile": profile, "budget": budget, "scenarios": [*FAMILY_SCENARIOS, *TIMING], "seeds": list(seeds),
        "arms": {arm: NAMES[arm] for arm in (PUBLISHED, BLIND, UNGATED)},
        "episodes": {"reproduction": len(reproduced), "new": len(episodes)},
        "folds": {p: {quality: model.report for (quality, _), model in gates.items()} for p, gates in fitted.items()},
        "preset_hashes": revision["preset_hashes"],
        "packages": {pkg: version(pkg) for pkg in ("mexpsimu", "numpy", "scipy", "scikit-learn")},
        "runtime": {"python": platform.python_version(), "seconds": round(perf_counter() - started, 2)},
    })
    _report(output, profile, budget, seeds, offline, means, paired, len(reproduced))
    return {"episodes": len(reproduced) + len(episodes)}
