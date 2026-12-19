"""Step 8b: the budget curve, using a "worry score".

Question: if we can afford k slow photos per sample, how good is our result?

Every region gets ONE worry score = the bigger of its two warning lights
(nudge test, two methods disagree). Both are in percentage points, so we
can compare them directly. For a budget of k, we buy slow photos for the k
most worrying regions of each sample and keep the fast guess for the rest.

We do this for k = 0, 1, 2, 3, 4 (each sample has 4 regions), which gives
exactly 0, 3, 6, 9, 12 slow photos in total: five points on a curve.
For each k we compare with:
  random:  buying k slow photos for random regions (exact average, no dice)
  perfect: the best possible k regions, chosen WITH the answers. This is not
           a real method, just the best any warning light could ever do.

Note: this ranks the 4 regions of a sample after seeing all 4 fast photos
(a "batch" ranking). Our main rule in trust_rule.py decides one region at a
time. Both are allowed; we report which is which.

Run from the repository root:
    python scripts/trust_budget_curve.py
The table is also saved to results/trust_rule/budget_curve.csv
"""

import csv
import json
from pathlib import Path

import numpy as np

import measure_dark_smooth as dark_smooth
from measure_darkness import BAR_TO_BEAT, DATA, load_photo
from trust_rule import choose_measurement_settings, describe_region, random_upgrade_error

OUTPUT = Path("results/trust_rule")


def worry_score(info):
    """One number per region: the bigger of the two warning lights."""
    return max(info["nudge"], info["disagree"])


def error_when_upgrading(infos, regions_to_upgrade):
    """Average error if the given regions get the slow photo and the rest keep the fast guess."""
    errors = []
    for info in infos:
        if info["name"] in regions_to_upgrade:
            errors.append(info["slow_error"])
        else:
            errors.append(info["fast_error"])
    return np.mean(errors)


def most_worrying(infos, k):
    """Names of the k regions with the highest worry score."""
    ordered = sorted(infos, key=worry_score, reverse=True)
    return [info["name"] for info in ordered[:k]]


def best_possible(infos, k):
    """Names of the k regions where the slow photo helps most (uses the answers!)."""
    ordered = sorted(infos, key=lambda i: i["fast_error"] - i["slow_error"], reverse=True)
    return [info["name"] for info in ordered[:k]]


def main():
    regions = json.loads((DATA / "index.json").read_text())["regions"]
    samples = sorted({region["specimen"] for region in regions})

    print("Computing darkness and smoothness scores for 24 photos (fast + slow)...")
    fast_scores, slow_scores = {}, {}
    for region in regions:
        fast_scores[region["roi"]] = dark_smooth.make_scores(load_photo(region["roi"], "bse_low"))
        slow_scores[region["roi"]] = dark_smooth.make_scores(load_photo(region["roi"], "bse_high"))

    # Describe the 4 regions of each hidden sample (settings picked on the other two).
    hidden_infos = []
    for hidden_sample in samples:
        training = [r for r in regions if r["specimen"] != hidden_sample]
        testing = [r for r in regions if r["specimen"] == hidden_sample]
        settings = choose_measurement_settings(training, fast_scores, slow_scores)
        infos = [describe_region(r, settings, fast_scores, slow_scores) for r in testing]
        hidden_infos.append(infos)
        order = ", ".join(f"{i['name']} ({worry_score(i):.1f})"
                          for i in sorted(infos, key=worry_score, reverse=True))
        print(f"  {hidden_sample} worry order: {order}")

    rows = []
    for k in range(5):  # 0, 1, 2, 3, 4 slow photos per sample
        ours, random, perfect = [], [], []
        for infos in hidden_infos:
            ours.append(error_when_upgrading(infos, most_worrying(infos, k)))
            random.append(random_upgrade_error(infos, k))
            perfect.append(error_when_upgrading(infos, best_possible(infos, k)))
        rows.append([k * len(hidden_infos), round(np.mean(ours), 2),
                     round(np.mean(random), 2), round(np.mean(perfect), 2)])

    print(f"\nBudget curve (bar to beat: {BAR_TO_BEAT} pp)\n")
    print(f"  {'slow photos':>11} {'our worry order':>16} {'random':>9} {'perfect (hindsight)':>20}")
    for slow_photos, ours, random, perfect in rows:
        print(f"  {slow_photos:>5} of 12 {ours:>13.2f} pp {random:>6.2f} pp {perfect:>14.2f} pp")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT / "budget_curve.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["slow_photos", "worry_order_mae_pp", "random_mae_pp", "perfect_mae_pp"])
        writer.writerows(rows)
    print(f"\nSaved {OUTPUT / 'budget_curve.csv'}")


if __name__ == "__main__":
    main()
