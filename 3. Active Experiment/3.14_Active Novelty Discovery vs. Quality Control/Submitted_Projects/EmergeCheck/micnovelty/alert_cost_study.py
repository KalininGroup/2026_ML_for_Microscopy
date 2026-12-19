"""Cost-aware re-scoring of archived call logs, with no new acquisition.

Discovery metrics never fall when more readings are nominated, so they cannot reward the novelty score.
This study re-thresholds the logged rarity, ranks it under a fixed alert budget and charges for each nomination.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib.metadata import version
from math import comb
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from .benchmark import Case, REVISION_LABELS, _write_rows, annotate_and_score
from .improvement_study import BOOTSTRAPS, paired_metrics
from .models import NOVELTY
from .refinement_study import LABELS, _interval, _json, _load
from .report import read_csv
from .simulator import PRESETS, load_scene


@dataclass(frozen=True)
class Source:
    directory: Path
    manifest: Path
    published: str
    labels: dict


SOURCES = {
    "benchmark": Source(
        Path("results/full-revision"), Path("results/full-revision/manifest.json"), "gp_qc",
        {name: REVISION_LABELS[name] for name in ("gp_naive", "gp_qc", "gp_revised_qc", "maximin")}),
    "confirmation": Source(
        Path("results/refinement/confirmation"), Path("results/refinement/manifest.json"), "published_gp_qc", LABELS),
}
EXCLUDED = {
    "gp_diverse, gp_diverse_threshold, gp_diverse_selective":
        "A nomination marks its neighbourhood and lowers the acquisition there, so the threshold changes the path.",
    "gp_revised_selective":
        "Nominations enter the exploration value that decides each repeat, so the threshold changes the path.",
    "gp_revised_threshold":
        "Its repeats depend on the artifact score alone, so re-thresholding would be exact. It is left out of scope "
        "because repeats can list one position twice, and every included arm reads each position once.",
}
THRESHOLDS = (0., .5, .7, .8, .85, NOVELTY, .95, .97, .99, 1.)
BUDGETS = (5, 10, 20, 50)
COSTS = (0., .0003, .001, .003, .01, .03, .1)
RARITY, RANDOM_TIES, RANDOM = "rarity_top_k", "rarity_random_ties", "random_k"
HELD_OUT, FIXED, ALL = "leave_one_map_out", f"fixed_{NOVELTY:.2f}", "nominate_all"
SWEEP_METRICS = ("discovery_auc", "fraction_discovered", "regions_discovered", "nominations", "false_nominations")
TOP_METRICS = ("precision", "regions_found", "fraction_found")
UTILITY_METRICS = ("utility", "regions_discovered", "nominations")


def rescore(case, arm, calls, regions, threshold):
    """Score one logged trajectory with another nomination threshold on the accepted readings."""
    records = [{**row, "decision": "novelty" if row["rarity"] >= threshold else "valid"} if row["accepted"] else
               row.copy() for row in calls]
    truth = [(row["row"], row["col"], row["attempt"], row["artifact_family"]) for row in calls]
    return annotate_and_score(case, arm, records, truth, regions)


def expected_alerts(certain, pool, draws):
    """Exact mean precision and distinct regions when `draws` alerts come at random from `pool`.

    Entries are reference region ids, or 0 for a reading that earns no credit.
    """
    found = set(certain) - {0}
    correct = sum(hit > 0 for hit in certain) + draws * sum(hit > 0 for hit in pool) / len(pool)
    subsets = comb(len(pool), draws)
    partial = sum(1 - comb(len(pool) - count, draws) / subsets
                  for region, count in Counter(pool).items() if region and region not in found)
    return correct / (len(certain) + draws), len(found) + partial


def top_alerts(calls, budget):
    """Compare the K rarest accepted readings with K random ones. Ties go to the earliest call."""
    ranked = sorted((row for row in calls if row["accepted"]), key=lambda row: (-row["rarity"], row["call"]))
    hits = [row["reference_region"] if row["artifact_family"] == "none" else 0 for row in ranked]
    alerts = min(budget, len(ranked))
    cut = ranked[alerts - 1]["rarity"]
    above = sum(row["rarity"] > cut for row in ranked)
    tied = sum(row["rarity"] == cut for row in ranked)
    chosen = hits[:alerts]
    scores = {
        RARITY: (sum(hit > 0 for hit in chosen) / alerts, len(set(chosen) - {0})),
        RANDOM_TIES: expected_alerts(hits[:above], hits[above:above + tied], alerts - above),
        RANDOM: expected_alerts([], hits, alerts),
    }
    return [{"k": budget, "selection": selection, "accepted_calls": len(ranked), "alerts": alerts,
             "short_list": len(ranked) < budget, "tie_at_cut": above + tied > alerts, "tied_readings": tied,
             "precision": precision, "regions_found": regions} for selection, (precision, regions) in scores.items()]


def choose_threshold(sweep, held_out, cost):
    """Best mean utility on the other maps. Equal utility goes to the higher threshold, with fewer alerts."""
    utility = defaultdict(list)
    for row in sweep:
        if row["preset"] != held_out:
            utility[row["threshold"]].append(row["regions_discovered"] - cost * row["nominations"])
    return max(utility, key=lambda threshold: (np.mean(utility[threshold]), threshold))


def _utility(sweep):
    groups = defaultdict(list)
    for row in sweep:
        groups[row["source"], row["arm"], row["scenario"]].append(row)
    episodes, chosen = [], []
    for (source, arm, scenario), rows in groups.items():
        for cost in COSTS:
            for preset in PRESETS:
                threshold = choose_threshold(rows, preset, cost)
                chosen.append({"source": source, "arm": arm, "scenario": scenario, "cost": cost,
                               "held_out": preset, "threshold": threshold})
                for selection, value in ((HELD_OUT, threshold), (FIXED, NOVELTY), (ALL, 0.)):
                    episodes.extend({
                        **{key: row[key] for key in ("source", "arm", "preset", "scenario", "seed",
                                                     "regions_discovered", "nominations")},
                        "cost": cost, "selection": selection, "threshold": value,
                        "utility": row["regions_discovered"] - cost * row["nominations"],
                    } for row in rows if row["preset"] == preset and row["threshold"] == value)
    return episodes, chosen


def _means(rows, keys, metrics):
    groups = defaultdict(list)
    for row in rows:
        for scope in ("pooled", row["preset"]):
            groups[(*(row[key] for key in keys), scope, row["scenario"])].append(row)
    return [{**dict(zip((*keys, "scope", "scenario"), group, strict=True)), "episodes": len(members),
             **{metric: float(np.mean([row[metric] for row in members])) for metric in metrics}}
            for group, members in groups.items()]


def _paired(rows, keys, variant, pairs, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append({**row, "policy": row[variant]})
    return [{**dict(zip(keys, group, strict=True)), **result}
            for group, members in groups.items() for result in paired_metrics(members, pairs, metrics)]


def _episodes(source):
    """Group the included calls by episode, keeping only what the scorer and the ranking need."""
    episodes = defaultdict(list)
    for row in read_csv(source.directory / "calls.csv.gz"):
        if row["policy"] in source.labels:
            episodes[row["policy"], row["preset"], row["scenario"], int(row["seed"])].append({
                **{key: int(row[key]) for key in ("call", "row", "col", "attempt", "reference_region")},
                "rarity": float(row["rarity"]) if row["rarity"] else None, "accepted": row["accepted"] == "True",
                "decision": row["decision"], "artifact_family": row["artifact_family"],
            })
    return episodes


def assert_reproduction(archived, scored):
    """The published threshold must return the archived episode exactly."""
    for key in ("discovery_auc", "fraction_discovered", "nominations", "false_nominations"):
        if not np.isclose(float(archived[key]), scored[key], rtol=0, atol=1e-12):
            raise RuntimeError(f"Re-scoring does not reproduce {key} for {archived['policy']}, {archived['preset']}, "
                               f"{archived['scenario']}, seed {archived['seed']}")


def _rescore_source(name, source, regions, budget):
    episodes = _episodes(source)
    archive = {(r["policy"], r["preset"], r["scenario"], int(r["seed"])): r
               for r in read_csv(source.directory / "episodes.csv") if r["policy"] in source.labels}
    if archive.keys() != episodes.keys():
        raise RuntimeError(f"The {name} call log and episode table hold different episodes")
    sweep, top = [], []
    for (arm, preset, scenario, seed), calls in episodes.items():
        if any(regions[preset][row["row"], row["col"]] != row["reference_region"] for row in calls):
            raise RuntimeError(f"The {name} log and the current recording disagree on the reference regions")
        case = Case(preset, scenario, seed, budget, 0)
        identity = {"source": name, "arm": arm, "preset": preset, "scenario": scenario, "seed": seed}
        for threshold in THRESHOLDS:
            scored = rescore(case, arm, calls, regions[preset], threshold)
            if threshold == NOVELTY:
                assert_reproduction(archive[arm, preset, scenario, seed], scored)
            sweep.append({**identity, "threshold": threshold, **{metric: scored[metric] for metric in SWEEP_METRICS}})
        for k in BUDGETS:
            top.extend({**identity, **row, "fraction_found": row["regions_found"] / int(regions[preset].max())}
                       for row in top_alerts(calls, k))
    return sweep, top


def _report(output, tables, seeds):
    def find(table, scenario="mixed", scope="pooled", **keys):
        wanted = {"scenario": scenario, "scope": scope, **keys}
        return next(row for row in tables[table] if all(row[key] == value for key, value in wanted.items()))

    def positive(method, metric, pooled):
        rows = [row for row in tables["top_k_paired"] if row["method"] == method and row["metric"] == metric
                and (row["scope"] == "pooled") == pooled]
        return sum(row["ci_low"] > 0 for row in rows), len(rows)

    short = lambda preset: preset.removeprefix("PTO_BEPS_")
    percent = lambda value: f"{100 * value:.1f}"
    main = [(name, source.published) for name, source in SOURCES.items()]
    arms = [(name, arm, label) for name, source in SOURCES.items() for arm, label in source.labels.items()]
    bench = dict(source="benchmark", arm="gp_qc")
    every, fixed = (find("sweep_means", **bench, threshold=value) for value in (0., NOVELTY))
    strict = find("sweep_means", "mixed", "PTO_BEPS_1d7um", **bench, threshold=.99)
    strict_top = find("top_k_means", "mixed", "PTO_BEPS_1d7um", **bench, k=5, selection=RARITY)
    added = every["nominations"] - fixed["nominations"]
    extra = (every["regions_discovered"] - fixed["regions_discovered"]) / added
    top = lambda k, selection: find("top_k_means", **bench, k=k, selection=selection)
    tuned = [find("utility_paired", source=name, arm=arm, cost=.01, baseline=FIXED, metric="utility")
             for name, arm in main]
    silent = [find("utility_means", source=name, arm=arm, cost=.1, selection=HELD_OUT)["utility"] for name, arm in main]
    wins, cells = positive(RARITY, "precision", True)
    region_wins, _ = positive(RARITY, "regions_found", True)
    tie_wins, _ = positive(RANDOM_TIES, "precision", True)
    map_wins, map_cells = positive(RARITY, "precision", False)
    map_regions, _ = positive(RARITY, "regions_found", False)
    unclear = [row for row in tables["top_k_paired"] if row["method"] == RARITY and row["scope"] != "pooled"
               and row["metric"] in {"precision", "regions_found"} and row["ci_low"] <= 0]
    unclear_arms = Counter((row["arm"], short(row["scope"])) for row in unclear)
    lines = [
        "# Alert-cost study · archived logs re-scored with a price per nomination", "",
        f"{len(tables['reproduction'])} arms · {sum(row['episodes'] for row in tables['reproduction'])} archived "
        f"episodes · benchmark seeds {seeds['benchmark'][0]}–{seeds['benchmark'][-1]} and confirmation seeds "
        f"{seeds['confirmation'][0]}–{seeds['confirmation'][-1]}, never pooled together", "",
        "**This is a post hoc analysis.** Observations on these same logs motivated it, and the threshold and cost "
        "grids were set after seeing them. No acquisition was simulated.", "",
        "## Findings", "",
        f"- **Discovery metrics do not reward the {NOVELTY:.2f} threshold.** Nominating every accepted reading finds "
        f"{percent(every['fraction_discovered'])}% of the regions with {every['nominations']:.1f} nominations per "
        f"episode. The published threshold finds {percent(fixed['fraction_discovered'])}% with "
        f"{fixed['nominations']:.1f}. Lowering the threshold can only add credit, so this holds by construction.",
        f"- **The rarity score does add value.** With {BUDGETS[0]} alerts per episode, "
        f"{percent(top(BUDGETS[0], RARITY)['precision'])}% of the rarest readings earn credit against "
        f"{percent(top(BUDGETS[0], RANDOM)['precision'])}% of random accepted ones. With {BUDGETS[-1]} alerts it is "
        f"{percent(top(BUDGETS[-1], RARITY)['precision'])}% against {percent(top(BUDGETS[-1], RANDOM)['precision'])}%. "
        f"Equal rarities straddle the {BUDGETS[0]}-alert cut in {percent(top(BUDGETS[0], RARITY)['tie_at_cut'])}% of "
        f"episodes. Breaking them at random instead of by call order gives "
        f"{percent(top(BUDGETS[0], RANDOM_TIES)['precision'])}%.",
        f"- **A fixed threshold does not carry the same meaning across maps.** On the 1.7 µm map a threshold of 0.99 "
        f"leaves {strict['nominations']:.2f} nominations and {strict['regions_discovered']:.2f} regions per episode, "
        f"while the {BUDGETS[0]} rarest readings there find {strict_top['regions_found']:.2f} regions.",
        "- **Tuning the threshold on other maps is not a safe replacement for 0.90.** At a cost of 0.01 regions per "
        f"nomination the tuned threshold changes utility by {_interval(tuned[0], 2)} on the benchmark seeds and "
        f"{_interval(tuned[1], 2)} on the confirmation seeds. The whole loss is on the "
        "1.7 µm map, where the threshold chosen on the other two leaves almost no alert. The pooled interval is "
        f"clearly above zero only at a cost of 0.1. There it nominates almost nothing and its utility, {silent[0]:.2f} "
        f"and {silent[1]:.2f}, is still no better than sending no alert.", "",
        "These figures use GP + previous QC under mixed faults on the benchmark seeds, pooled over the three maps, "
        "unless stated otherwise.", "",
        "## What was re-scored", "",
        "Re-thresholding is exact only when the path does not depend on the nomination. In the arms below, a novelty "
        "and a common reading update the model identically. At 0.90 every episode reproduces its archived AUC, "
        "regions, nominations and false nominations (`reproduction.csv`).", "",
        "| Seeds | Arm | Quality gate and policy | Episodes |", "|---|---|---|---:|",
        *(f"| {row['source']} | `{row['arm']}` | {row['label']} | {row['episodes']} |"
          for row in tables["reproduction"]),
        "", "Excluded arms:", "", *(f"- `{names}`: {reason}" for names, reason in EXCLUDED.items()), "",
        "A reading earns credit inside a reference region when no fault was injected. Every other nomination is "
        "**unreviewed, not proven wrong**. The published threshold marks about the top 10% of readings, while the "
        "reference keeps the top 3% that also form connected regions.", "",
        "## Threshold sweep · mixed faults", "",
        "GP + previous QC. Means per episode (`sweep_means.csv`, paired differences in `sweep_paired.csv`).", "",
        "| Seeds | Threshold | Discovery AUC | Final regions (%) | Regions | Nominations | Without credit (%) | "
        "Final regions − 0.90 |", "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, arm in main:
        for threshold in THRESHOLDS:
            row = find("sweep_means", source=name, arm=arm, threshold=threshold)
            change = "—" if threshold == NOVELTY else _interval(find(
                "sweep_paired", source=name, arm=arm, method=threshold, metric="fraction_discovered"))
            lines.append(f"| {name} | {threshold:.2f} | {row['discovery_auc']:.3f} | "
                         f"{percent(row['fraction_discovered'])} | {row['regions_discovered']:.2f} | "
                         f"{row['nominations']:.1f} | {percent(row['false_nominations'] / row['nominations'])} | "
                         f"{change} |")
    lines.extend(["", f"On the benchmark seeds, each nomination added by dropping from 0.90 to 0 brings {extra:.4f} "
                  "regions. Above that cost per nomination, 0.90 beats nominating everything.", "",
                  "| Seeds | Map | Regions at 0 | at 0.90 | at 0.99 | Nominations at 0 | at 0.90 | at 0.99 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for name, arm in main:
        for preset in PRESETS:
            rows = [find("sweep_means", "mixed", preset, source=name, arm=arm, threshold=value)
                    for value in (0., NOVELTY, .99)]
            lines.append(f"| {name} | {short(preset)} | " + " | ".join(f"{r['regions_discovered']:.2f}" for r in rows)
                         + " | " + " | ".join(f"{r['nominations']:.1f}" for r in rows) + " |")
    lines.extend([
        "", "## Fixed alert budget · mixed faults", "",
        "The reviewer receives the K accepted readings of highest rarity once the episode ends. The baseline is K "
        "random accepted readings of the same episode, as an exact expectation. Ties go to the earliest call, which "
        "uses no truth label. The tie column counts episodes where equal rarities straddle the cut, and the next "
        "one shows precision if those ties were broken at random (`top_k_means.csv`, `top_k_paired.csv`).", "",
        "| Seeds | Map | K | Precision, rarity (%) | Random ties (%) | Random K (%) | Difference (points) | "
        "Regions, rarity | Regions, random K | Difference | Ties at cut (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for name, arm in main:
        for scope in ("pooled", *PRESETS):
            for k in BUDGETS:
                keys = dict(source=name, arm=arm, k=k)
                rarity, ties, chance = (find("top_k_means", "mixed", scope, **keys, selection=selection)
                                        for selection in (RARITY, RANDOM_TIES, RANDOM))
                points, count = (find("top_k_paired", "mixed", scope, **keys, method=RARITY, metric=metric)
                                 for metric in ("precision", "regions_found"))
                points = {key: 100 * points[key] for key in ("mean_delta", "ci_low", "ci_high")}
                lines.append(
                    f"| {name} | {short(scope)} | {k} | {percent(rarity['precision'])} | "
                    f"{percent(ties['precision'])} | {percent(chance['precision'])} | "
                    f"{_interval(points, 1)} | {rarity['regions_found']:.2f} | {chance['regions_found']:.2f} | "
                    f"{_interval(count, 2)} | {percent(rarity['tie_at_cut'])} |")
    lines.extend(["", "Every arm, pooled over maps. Each cell is precision with the rarity list / with random K (%).",
                  "",
                  "| Seeds | Arm | " + " | ".join(f"K = {k}" for k in BUDGETS) + " |",
                  "|---|---|" + "---:|" * len(BUDGETS)])
    for name, arm, label in arms:
        lines.append(f"| {name} | {label} | " + " | ".join(" / ".join(
            percent(find("top_k_means", source=name, arm=arm, k=k, selection=selection)["precision"])
            for selection in (RARITY, RANDOM)) for k in BUDGETS) + " |")
    shortest = [row for row in tables["top_k_means"] if row["selection"] == RARITY and row["scope"] != "pooled"
                and row["short_list"]]
    lines.extend([
        "", f"Across all arms, scenarios and budgets, the pooled interval against random K is above zero in {wins} of "
        f"{cells} cells for precision and {region_wins} of {cells} for regions. With ties broken at random it is "
        f"{tie_wins} of {cells} for precision. By map it is {map_wins} of {map_cells} for precision and {map_regions} "
        f"of {map_cells} for regions. These intervals are not adjusted for the number of cells.", "",
        f"The {len(unclear)} map cells whose interval reaches zero are inconclusive, with mean differences from "
        f"{min(row['mean_delta'] for row in unclear):+.4f} up. They are "
        + ", ".join(f"`{arm}` on {scope} ({count})" for (arm, scope), count in unclear_arms.items()) + ".", "",
        f"Precision divides by min(K, accepted readings) on both sides. Fewer than K accepted readings occur only at "
        f"K = {', '.join(str(k) for k in sorted({row['k'] for row in shortest}))}, on the "
        f"{', '.join(sorted({short(row['scope']) for row in shortest}))} map, for "
        f"{', '.join(f'`{arm}`' for arm in sorted({row['arm'] for row in shortest}))}. There the list holds every "
        "accepted reading and the comparison with random K is zero by definition.", "",
        "## Net utility · mixed faults", "",
        "Utility is distinct regions found minus cost times nominations. It uses region counts, so an alert has one "
        "price on every map. Fractions would make a region worth 3.5 times more on the two-region map than on the "
        "seven-region map. The price of counts is that maps with more regions weigh more in the pooled mean. Each "
        "threshold is chosen on two maps and scored on the third (`chosen_thresholds.csv`, `utility_means.csv`, "
        "`utility_paired.csv`). Sending no alert scores 0.", "",
        "| Seeds | Cost | Thresholds for " + ", ".join(short(p) for p in PRESETS) + " | Tuned | Fixed 0.90 | "
        "Nominate all | Tuned − 0.90 | Tuned − all |", "|---|---:|---|---:|---:|---:|---:|---:|"])
    for name, arm in main:
        for cost in COSTS:
            keys = dict(source=name, arm=arm, cost=cost)
            picks = [next(row["threshold"] for row in tables["chosen_thresholds"]
                          if (row["source"], row["arm"], row["scenario"], row["cost"], row["held_out"]) ==
                          (name, arm, "mixed", cost, preset)) for preset in PRESETS]
            lines.append(
                f"| {name} | {cost:g} | {', '.join(f'{pick:.2f}' for pick in picks)} | "
                + " | ".join(f"{find('utility_means', **keys, selection=selection)['utility']:.2f}"
                             for selection in (HELD_OUT, FIXED, ALL))
                + " | " + " | ".join(_interval(find("utility_paired", **keys, baseline=baseline, metric="utility"), 2)
                                     for baseline in (FIXED, ALL)) + " |")
    lines.extend(["", "Tuned minus fixed 0.90 by held-out map:", "",
                  "| Seeds | Cost | " + " | ".join(short(p) for p in PRESETS) + " |", "|---|---:|---:|---:|---:|"])
    for name, arm in main:
        for cost in COSTS:
            keys = dict(source=name, arm=arm, cost=cost, baseline=FIXED, metric="utility")
            lines.append(f"| {name} | {cost:g} | " + " | ".join(
                _interval(find("utility_paired", "mixed", preset, **keys), 2) for preset in PRESETS) + " |")
    lines.extend([
        "", "## Limits", "",
        "- Intervals are 95% bootstraps over seeds shared across maps. They describe new seeds on these three "
        "recordings and are **not evidence of generalisation to new samples**. They also treat each tuned threshold "
        "as fixed, so they leave out the uncertainty of choosing it from two maps.",
        "- The rarity score and the reference regions both derive from loop opening. Beating random shows that the "
        "score recovers this operational target on a held-out map, not that it finds new material behaviour.",
        "- The baseline draws from the readings that each policy acquired. It tests the final ranking, not the "
        "acquisition, and every arm except maximin had already steered its calls towards high rarity.",
        "- The tuned threshold is not fully blind to the held-out map. The rarity models of the other two maps were "
        "fitted with that map among their development data.",
        "- Thresholds are tuned within one fault scenario, as if the fault mix were known.",
        "- The costs are illustrative. No reviewer time was measured. All five scenarios are in the CSV files.", ""])
    (output / "results.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def run_alert_cost_study(output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory to preserve previous results")
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    manifests = {name: _load(source.manifest) for name, source in SOURCES.items()}
    scenes = {name: load_scene(name) for name in PRESETS}
    hashes = {name: scene.dataset_sha256 for name, scene in scenes.items()}
    if any(manifest["preset_hashes"] != hashes for manifest in manifests.values()):
        raise ValueError("The simulator recordings differ from the archived logs")
    regions = {name: scene.regions for name, scene in scenes.items()}
    seeds = {"benchmark": manifests["benchmark"]["seeds"],
             "confirmation": manifests["confirmation"]["confirmation_seeds"]}
    _json(output / "protocol.json", {
        "status": "Post hoc. The questions, the threshold grid and the cost grid were set after seeing these logs.",
        "sources": {name: {"calls": (source.directory / "calls.csv.gz").as_posix(), "seeds": seeds[name],
                           "scenarios": manifests[name]["scenarios"], "arms": source.labels}
                    for name, source in SOURCES.items()},
        "exactness": "In the included arms a novelty and a common reading update the model identically and no later "
                     "choice reads the decision, so the logged path is the path under every nomination threshold.",
        "excluded_arms": EXCLUDED,
        "thresholds": THRESHOLDS, "published_threshold": NOVELTY,
        "credit": "A nomination earns credit inside a reference region when no fault was injected. Any other "
                  "nomination is unreviewed, not proven wrong.",
        "alert_budgets": BUDGETS,
        "alert_list": "The K accepted readings of highest rarity once the episode ends. Ties go to the earliest call.",
        "alert_denominator": "min(K, accepted readings), for the ranked list and for the random baseline.",
        "random_baseline": "K accepted readings of the same episode, drawn without replacement. Exact expectation.",
        "random_ties": "The ranked list with ties at the cut resolved at random. Exact expectation.",
        "costs_in_regions_per_nomination": COSTS,
        "utility": "Distinct regions found minus cost times nominations. Counts keep one price per alert on every "
                   "map. With fractions, a region would be worth 3.5 times more on the two-region map than on the "
                   "seven-region map. The price of counts is that maps with more regions weigh more when pooled.",
        "threshold_choice": "Per source, arm, scenario and cost: best mean utility on two maps, scored on the third. "
                            "Equal utility goes to the higher threshold.",
        "paired_bootstrap_draws": BOOTSTRAPS, "recordings": hashes,
        "reference_regions": {name: int(mask.max()) for name, mask in regions.items()},
    })

    sweep, top = [], []
    for name, source in SOURCES.items():
        rows, alerts = _rescore_source(name, source, regions, manifests[name]["budget"])
        sweep.extend(rows)
        top.extend(alerts)
        print(f"{name}: {len(rows) // len(THRESHOLDS)} archived episodes reproduced and re-scored", flush=True)
    utility, chosen = _utility(sweep)
    arm = ("source", "arm")
    tables = {
        "reproduction": [{"source": name, "arm": policy, "label": label, "threshold": NOVELTY, "episodes": sum(
            (row["source"], row["arm"], row["threshold"]) == (name, policy, NOVELTY) for row in sweep)}
            for name, source in SOURCES.items() for policy, label in source.labels.items()],
        "sweep_means": _means(sweep, (*arm, "threshold"), SWEEP_METRICS),
        "sweep_paired": _paired(sweep, arm, "threshold", [(t, NOVELTY) for t in THRESHOLDS if t != NOVELTY],
                                SWEEP_METRICS),
        "top_k_means": _means(top, (*arm, "k", "selection"),
                              ("alerts", "short_list", "tie_at_cut", "tied_readings", *TOP_METRICS)),
        "top_k_paired": _paired(top, (*arm, "k"), "selection", [(RARITY, RANDOM), (RANDOM_TIES, RANDOM)], TOP_METRICS),
        "chosen_thresholds": chosen,
        "utility_means": _means(utility, (*arm, "cost", "selection"), UTILITY_METRICS),
        "utility_paired": _paired(utility, (*arm, "cost"), "selection", [(HELD_OUT, FIXED), (HELD_OUT, ALL)],
                                  UTILITY_METRICS),
    }
    _write_rows(output / "sweep_episodes.csv.gz", sweep)
    _write_rows(output / "top_k_episodes.csv.gz", top)
    for name, rows in tables.items():
        _write_rows(output / f"{name}.csv", rows)
    count = len(sweep) // len(THRESHOLDS)
    _json(output / "manifest.json", {
        "episodes": count, "seeds": seeds, "preset_hashes": hashes,
        "packages": {pkg: version(pkg) for pkg in ("mexpsimu", "numpy", "scipy", "scikit-learn")},
        "runtime": {"python": platform.python_version(), "seconds": round(perf_counter() - started, 2)},
    })
    _report(output, tables, seeds)
    return {"episodes": count}
