"""Random-upgrade control for seeds 0-19, without rerunning the benchmark.

The "random upgrade" control picks, in each held-out specimen, a random set of
regions that get the slow scan. One run of scripts/run_baseline.py uses one
seed (17 by default), but the rules (docs/evaluation.md, point 10) ask us to
report the spread over several seeds, e.g. 0-19, not one lucky or unlucky seed.

A full benchmark run takes almost 2 minutes, so 20 seeds would take 40.
We do not need that: roi_results.csv already holds every region's error with
the fast scan (policy always_low) and with the slow scan (policy always_high).
A random upgrade only decides which of the two errors each region gets.
So we pick the regions with the starter's own function (budget_matched_random,
used, not changed) and rebuild the score. Seed 17 must give exactly the number
in summary.json; the script stops with an error if it does not.

Run from the repository root:
    python scripts/plots_random_seeds.py
    python scripts/plots_random_seeds.py --results results/public results/public_otsu

Saves figures/random_seeds_table.md.
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
from reliable_sem.benchmark import budget_matched_random

import plots_common as common

SEEDS = list(range(20))  # seeds 0-19, as suggested in docs/evaluation.md


def errors_by_policy(rows, policy):
    """Return {region name: error in pp} for one policy."""
    errors = {}
    for row in rows:
        if row["policy"] == policy:
            errors[row["roi"]] = row["error_pp"]
    return errors


def random_upgrade_error(rows, regions, seed, chooser_policy="quality_gate"):
    """Rebuild the random-upgrade MAE for one seed, the same way the benchmark does.

    For each held-out specimen: take its regions in index.json order, find which
    of them the quality gate upgraded (the random control must spend the same
    budget), let the starter's function pick the random set, then average.
    chooser_policy: the policy whose slow scans the random control copies; the
    benchmark uses the quality gate, our figures also use our own policies.
    """
    fast_errors = errors_by_policy(rows, "always_low")
    slow_errors = errors_by_policy(rows, "always_high")
    gate_rows = {row["roi"]: row for row in rows if row["policy"] == chooser_policy}

    specimen_errors = []
    specimens = sorted({region["specimen"] for region in regions})
    for specimen in specimens:
        test_regions = [r for r in regions if r["specimen"] == specimen]

        # Cost of a slow scan for each region, and which ones the gate upgraded.
        costs = []
        upgraded_by_gate = set()
        for position, region in enumerate(test_regions):
            height, width = region["crop_yxhw"][-2:]
            costs.append(region["views"]["bse_high"]["dwell_s"] * 1e6 * height * width)
            if "bse_high" in gate_rows[region["roi"]]["requested"]:
                upgraded_by_gate.add(position)

        # Same function and same inputs as the benchmark, so the same choice.
        upgraded = budget_matched_random(costs, upgraded_by_gate, seed)

        region_errors = []
        for position, region in enumerate(test_regions):
            if position in upgraded:
                region_errors.append(slow_errors[region["roi"]])
            else:
                region_errors.append(fast_errors[region["roi"]])
        specimen_errors.append(np.mean(region_errors))

    # Average within each specimen first, then over specimens (like the benchmark).
    return float(np.mean(specimen_errors))


def exact_random_result(rows, regions, chooser_policy, tolerance_pp=5.0):
    """Exact average result of the random control over ALL possible random picks.

    In each held-out specimen the random control gives the slow scan to as many
    regions as chooser_policy did (k of n: the quality gate, or our trust rule),
    but picks them at random. With equal slow-scan costs (the standard crop),
    every region then has the same chance k / n of getting the slow scan, so
    every average is exact, without dice:
        error = chance x (error with the slow scan) + (1 - chance) x (error with the fast scan)
    and the same for IoU, wrong stops and cost. This is the same idea as
    random_upgrade_error() in Alexander's trust_rule.py.

    Needs the rows of always_low, always_high and chooser_policy. Returns the same
    keys as the starter's summarize(), plus the number of slow scans per specimen.
    """
    fast = {row["roi"]: row for row in rows if row["policy"] == "always_low"}
    slow = {row["roi"]: row for row in rows if row["policy"] == "always_high"}
    chooser = {row["roi"]: row for row in rows if row["policy"] == chooser_policy}

    per_specimen = []
    for specimen in sorted({region["specimen"] for region in regions}):
        names = [r["roi"] for r in regions if r["specimen"] == specimen]
        extra_costs = [slow[name]["cost_proxy"] - fast[name]["cost_proxy"] for name in names]
        if not np.allclose(extra_costs, extra_costs[0]):
            raise ValueError(f"{specimen}: slow scans cost different amounts, so k / n is not the chance")
        slow_scans = sum("bse_high" in chooser[name]["requested"] for name in names)
        chance = slow_scans / len(names)

        errors, wrong_stops, ious, costs = [], [], [], []
        for name in names:
            errors.append(chance * slow[name]["error_pp"] + (1 - chance) * fast[name]["error_pp"])
            wrong_stops.append(chance * (slow[name]["error_pp"] > tolerance_pp)
                               + (1 - chance) * (fast[name]["error_pp"] > tolerance_pp))
            costs.append(chance * slow[name]["cost_proxy"] + (1 - chance) * fast[name]["cost_proxy"])
            if slow[name]["iou"] is not None and fast[name]["iou"] is not None:
                ious.append(chance * slow[name]["iou"] + (1 - chance) * fast[name]["iou"])
        per_specimen.append({
            "specimen": specimen,
            "n_rois": len(names),
            "slow_scans": slow_scans,
            "coverage": 1.0,  # the random control never gives up
            "mae_pp": float(np.mean(errors)),
            "iou": float(np.mean(ious)) if len(ious) == len(names) else None,
            "wrong_stop_fraction_of_all": float(np.mean(wrong_stops)),
            "wrong_stop_fraction_of_accepted": float(np.mean(wrong_stops)),  # every region is accepted
            "cost_proxy": float(np.mean(costs)),
        })
    return average_over_specimens(per_specimen)


def average_over_specimens(per_specimen):
    """Average per-specimen results over the specimens, like the starter's summarize()."""
    result = {"n_rois": sum(entry["n_rois"] for entry in per_specimen), "per_specimen": per_specimen}
    for key in ["coverage", "mae_pp", "iou", "wrong_stop_fraction_of_all",
                "wrong_stop_fraction_of_accepted", "cost_proxy"]:
        values = [entry[key] for entry in per_specimen if entry[key] is not None]
        result[key] = float(np.mean(values)) if len(values) == len(per_specimen) else None
    return result


def random_seed_range(rows, regions, chooser_policy):
    """MAE of the starter's random procedure for every seed in SEEDS, with chooser_policy's slow scans."""
    errors = [random_upgrade_error(rows, regions, seed, chooser_policy) for seed in SEEDS]
    return {"errors": errors, "min": min(errors), "median": float(np.median(errors)), "max": max(errors),
            "distinct_outcomes": len({round(e, 9) for e in errors})}


def all_random_picks(rows, regions, chooser_policy):
    """The MAE of EVERY possible random pick, not only of the 20 seeds.

    The random control gives the slow scan to as many regions of each held-out
    specimen as chooser_policy did. There are only a few ways to do that: 4 ways
    to pick 1 (or 3) of 4 regions, 6 ways to pick 2. One full random pick is one
    way per specimen, for example 4 x 4 x 4 = 64 full picks. We try them all,
    so nothing depends on dice or seeds.

    Why we need this: the starter's procedure (budget_matched_random) runs with
    the same seed in every fold, so the picks in the three specimens are tied
    together (with the same number of slow scans in every specimen it is the
    same position in each). So the 20 seeds give only a few different outcomes,
    and their range is narrower than the range of all picks.

    Returns the sorted MAEs of all picks, their min and max, chooser_policy's
    own MAE, and how many picks have a lower MAE than chooser_policy.
    """
    fast_errors = errors_by_policy(rows, "always_low")
    slow_errors = errors_by_policy(rows, "always_high")
    chooser = {row["roi"]: row for row in rows if row["policy"] == chooser_policy}

    # Check, region by region: chooser_policy's answer is the slow answer where it
    # bought the slow scan, and the fast answer everywhere else. Only then is its own
    # choice one of the picks below, and counting the picks that beat it is fair.
    for name in chooser:
        if "bse_high" in chooser[name]["requested"]:
            expected_error = slow_errors[name]
        else:
            expected_error = fast_errors[name]
        if not np.isclose(chooser[name]["error_pp"], expected_error, rtol=0, atol=1e-9):
            raise ValueError(f"{chooser_policy}, {name}: its error {chooser[name]['error_pp']} is not the "
                             f"always-fast or always-slow error {expected_error}, so it is not one of the picks")

    own_errors = []         # chooser_policy's own MAE in each specimen
    ways_per_specimen = []  # for each specimen: the MAE of every way to place its slow scans
    for specimen in sorted({region["specimen"] for region in regions}):
        names = [r["roi"] for r in regions if r["specimen"] == specimen]
        slow_scans = sum("bse_high" in chooser[name]["requested"] for name in names)
        own_errors.append(np.mean([chooser[name]["error_pp"] for name in names]))

        ways = []
        for picked in itertools.combinations(names, slow_scans):
            errors = []
            for name in names:
                if name in picked:
                    errors.append(slow_errors[name])
                else:
                    errors.append(fast_errors[name])
            ways.append(np.mean(errors))
        ways_per_specimen.append(ways)

    # One full pick = one way per specimen. itertools.product goes through every
    # combination of one way from each specimen. The MAE of a full pick is the
    # average over the specimens (like the benchmark).
    pick_errors = []
    for one_way_each in itertools.product(*ways_per_specimen):
        pick_errors.append(float(np.mean(one_way_each)))
    pick_errors.sort()  # lowest MAE first: the first is the luckiest pick, the last the unluckiest
    own_error = float(np.mean(own_errors))

    # Check: the average of all picks must be the exact average we already show.
    exact_average = exact_random_result(rows, regions, chooser_policy)["mae_pp"]
    if not np.isclose(np.mean(pick_errors), exact_average, rtol=0, atol=1e-9):
        raise ValueError(f"{chooser_policy}: all picks average {np.mean(pick_errors)}, exact average {exact_average}")

    # Count the picks that beat chooser_policy (a tie does not count as better).
    better = 0
    for error in pick_errors:
        if error < own_error - 1e-9:
            better += 1
    return {"errors": pick_errors, "min": pick_errors[0], "max": pick_errors[-1], "count": len(pick_errors),
            "own_error": own_error, "better_than_own": better}


def best_possible_result(rows, regions, chooser_policy, tolerance_pp=5.0):
    """The best result possible with as many slow scans per specimen as chooser_policy.

    In each held-out specimen the slow scan goes to the k regions where it lowers
    the error most (k = slow scans chooser_policy bought there). This needs the
    answers, so it is not a method: it is the best any warning light could do.
    Same idea as best_possible() in Alexander's scripts/trust_budget_curve.py.
    Returns the same keys as exact_random_result().
    """
    fast = {row["roi"]: row for row in rows if row["policy"] == "always_low"}
    slow = {row["roi"]: row for row in rows if row["policy"] == "always_high"}
    chooser = {row["roi"]: row for row in rows if row["policy"] == chooser_policy}

    per_specimen = []
    for specimen in sorted({region["specimen"] for region in regions}):
        names = [r["roi"] for r in regions if r["specimen"] == specimen]  # index.json order, like Alexander
        slow_scans = sum("bse_high" in chooser[name]["requested"] for name in names)
        helps_most_first = sorted(names, key=lambda name: fast[name]["error_pp"] - slow[name]["error_pp"],
                                  reverse=True)
        picked = set(helps_most_first[:slow_scans])
        used = [slow[name] if name in picked else fast[name] for name in names]
        ious = [row["iou"] for row in used if row["iou"] is not None]
        wrong_stops = float(np.mean([row["error_pp"] > tolerance_pp for row in used]))
        per_specimen.append({
            "specimen": specimen,
            "n_rois": len(names),
            "slow_scans": slow_scans,
            "coverage": 1.0,
            "mae_pp": float(np.mean([row["error_pp"] for row in used])),
            "iou": float(np.mean(ious)) if len(ious) == len(used) else None,
            "wrong_stop_fraction_of_all": wrong_stops,
            "wrong_stop_fraction_of_accepted": wrong_stops,  # every region is accepted
            "cost_proxy": float(np.mean([row["cost_proxy"] for row in used])),
        })
    return average_over_specimens(per_specimen)


def seed_results(results_folder, data_folder):
    """Random-upgrade MAE for every seed in SEEDS, checked against summary.json."""
    rows = common.load_roi_rows(results_folder)
    regions = common.load_regions(data_folder)
    summary = common.load_summary(results_folder)

    # Check: the seed the benchmark used must give exactly its own number.
    benchmark_seed = summary["seed"]
    benchmark_error = summary["policies"]["random_upgrade"]["mae_pp"]
    rebuilt_error = random_upgrade_error(rows, regions, benchmark_seed)
    if not np.isclose(rebuilt_error, benchmark_error, rtol=0, atol=1e-9):
        raise ValueError(
            f"{results_folder}: rebuilt seed {benchmark_seed} gives {rebuilt_error}, "
            f"benchmark says {benchmark_error}. The rebuild is wrong; do not use it."
        )

    errors = [random_upgrade_error(rows, regions, seed) for seed in SEEDS]
    return {
        "benchmark_seed": benchmark_seed,
        "benchmark_error": benchmark_error,
        "exact_average": exact_random_result(rows, regions, "quality_gate")["mae_pp"],
        "errors": errors,
        "min": min(errors),
        "median": float(np.median(errors)),
        "max": max(errors),
        "distinct_outcomes": len({round(e, 9) for e in errors}),
    }


def write_table(results_folders, names, all_results, output_file):
    """Write a small Markdown table: one row per method."""
    lines = [
        f"| Method | Seed used by benchmark | MAE at that seed (pp) | Min | Median | Max | "
        f"Different outcomes in {len(SEEDS)} seeds | Exact average over all random picks |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, result in zip(names, all_results):
        lines.append(
            f"| {name} | {result['benchmark_seed']} | {result['benchmark_error']:.2f} | "
            f"{result['min']:.2f} | {result['median']:.2f} | {result['max']:.2f} | "
            f"{result['distinct_outcomes']} | {result['exact_average']:.2f} |"
        )
    lines.append("")
    lines.append(f"Random-upgrade MAE (pp) for seeds {SEEDS[0]}-{SEEDS[-1]}, per method:")
    lines.append("")
    for name, result in zip(names, all_results):
        values = ", ".join(f"{e:.2f}" for e in result["errors"])
        lines.append(f"- {name}: {values}")
    lines.append("")
    lines.append(
        "Rebuilt from roi_results.csv with the starter's budget_matched_random; "
        "the benchmark's own seed is reproduced exactly (checked by the script)."
    )
    lines.append(
        "Exact average over all random picks: each region gets the slow scan with chance k / n, "
        "k = regions the quality gate upgraded in that specimen (no seed needed)."
    )
    lines.append("Made by scripts/plots_random_seeds.py. Do not edit by hand; rerun the script.")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {output_file}")
    print("\n".join(lines[:2 + len(names)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", nargs="+", type=Path,
                        default=[Path("results/public"), Path("results/public_otsu")])
    parser.add_argument("--names", nargs="+", help="display names, one per results folder")
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("figures"))
    args = parser.parse_args()
    if args.names and len(args.names) != len(args.results):
        parser.error("Give exactly one name per results folder")
    names = args.names or [common.method_name(folder) for folder in args.results]

    all_results = [seed_results(folder, args.data) for folder in args.results]
    write_table(args.results, names, all_results, args.output / "random_seeds_table.md")


if __name__ == "__main__":
    main()
