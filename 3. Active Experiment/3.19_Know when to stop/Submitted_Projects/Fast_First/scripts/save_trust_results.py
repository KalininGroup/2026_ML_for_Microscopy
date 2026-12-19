"""Step 9: save our results in the starter's file format.

Why: Worker 2's figure scripts (scripts/plots_*.py) read the same two files
the starter writes: roi_results.csv (one row per region and policy) and
summary.json (averages per policy). If we write the same format, our method
appears in the figures next to the starter's, with no changes to the figures.

Policies we save (a "policy" = a way of deciding which photos to use):
  always_low   fast photo only, darkness only              (step 2)
  always_high  fast photo + slow photo, darkness+smoothness (step 3)
  trust_rule   fast first, slow if a warning light is on    (step 6, one region at a time)
  worry_top1   slow photo for the 1 most worrying region of each sample (step 8b)
  worry_top2   ... the 2 most worrying regions
  worry_top3   ... the 3 most worrying regions

The starter's own summarize() then computes the averages, including the
wrong-stop rate: how often we ACCEPT an answer that is more than 5 pp off.
Every region is accepted (we decided not to give up), so coverage is 1.0.
We do not save masks here, so IoU is left empty.

Run from the repository root:
    python scripts/save_trust_results.py
Writes results/trust_rule/roi_results.csv and results/trust_rule/summary.json
"""

import csv
import json
from pathlib import Path

import measure_dark_smooth as dark_smooth
from measure_darkness import DATA, load_photo, true_carbide_percent
from reliable_sem.benchmark import summarize
from trust_budget_curve import most_worrying, worry_score
from trust_rule import (
    choose_limits,
    choose_measurement_settings,
    describe_region,
    wants_slow_photo,
)

OUTPUT = Path("results/trust_rule")
TOLERANCE_PP = 5.0  # same tolerance as the starter
PIXELS = 1024 * 1024  # every photo is a 1024 x 1024 crop


def photo_cost(region, view):
    """The starter's cost: dwell time in microseconds x number of pixels."""
    return region["views"][view]["dwell_s"] * 1e6 * PIXELS


def make_row(region, hidden_sample, policy, info, use_slow):
    """One row in the starter's format."""
    guess = info["slow_guess"] if use_slow else info["fast_guess"]
    truth = true_carbide_percent(region["roi"])
    cost = photo_cost(region, "bse_low")  # the fast photo is always paid
    requested = "bse_low"
    if use_slow:
        cost += photo_cost(region, "bse_high")
        requested = "bse_low;bse_high"
    return {
        "held_out_specimen": hidden_sample,
        "specimen": region["specimen"],
        "roi": region["roi"],
        "policy": policy,
        "prediction_fraction": float(guess) / 100,
        "reference_fraction": float(truth) / 100,
        "error_pp": float(abs(guess - truth)),
        "iou": None,
        "accepted": True,
        "cost_proxy": float(cost),
        "requested": requested,
        "low_risk_score_pp": float(worry_score(info)),  # our worry score from the fast photo
    }


def main():
    regions = json.loads((DATA / "index.json").read_text())["regions"]
    samples = sorted({region["specimen"] for region in regions})

    print("Computing darkness and smoothness scores for 24 photos (fast + slow)...")
    fast_scores, slow_scores = {}, {}
    for region in regions:
        fast_scores[region["roi"]] = dark_smooth.make_scores(load_photo(region["roi"], "bse_low"))
        slow_scores[region["roi"]] = dark_smooth.make_scores(load_photo(region["roi"], "bse_high"))

    rows = []
    for hidden_sample in samples:
        training = [r for r in regions if r["specimen"] != hidden_sample]
        testing = [r for r in regions if r["specimen"] == hidden_sample]

        # Everything chosen on the training samples only (same as steps 6 and 8b).
        settings = choose_measurement_settings(training, fast_scores, slow_scores)
        training_infos = [describe_region(r, settings, fast_scores, slow_scores) for r in training]
        n_limit, d_limit = choose_limits(training_infos)
        infos = [describe_region(r, settings, fast_scores, slow_scores) for r in testing]

        top = {k: most_worrying(infos, k) for k in (1, 2, 3)}
        for region, info in zip(testing, infos):
            rows.append(make_row(region, hidden_sample, "always_low", info, use_slow=False))
            rows.append(make_row(region, hidden_sample, "always_high", info, use_slow=True))
            rows.append(make_row(region, hidden_sample, "trust_rule", info,
                                 use_slow=wants_slow_photo(info, n_limit, d_limit)))
            for k in (1, 2, 3):
                rows.append(make_row(region, hidden_sample, f"worry_top{k}", info,
                                     use_slow=info["name"] in top[k]))

    policies = summarize(rows, TOLERANCE_PP)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT / "roi_results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "method": "dark_smooth_trust",
        "tolerance_pp": TOLERANCE_PP,
        "seed": None,
        "cost_units": "dwell_microseconds_times_registered_crop_pixels; not actual time or dose",
        "policies": policies,
        "notes": [
            "trust_rule decides one region at a time; worry_topK ranks the 4 regions of a sample (batch).",
            "Random comparison at the same number of slow photos: results/trust_rule/budget_curve.csv.",
            "No masks saved, so iou is empty.",
        ],
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    print(f"\n  {'policy':<12} {'MAE':>8} {'wrong stops':>12} {'cost (us per pixel)':>20}")
    for name, result in policies.items():
        print(f"  {name:<12} {result['mae_pp']:6.2f} pp {result['wrong_stop_fraction_of_all']:>11.0%}"
              f" {result['cost_proxy'] / PIXELS:>16.2f}")
    print(f"\nSaved {OUTPUT / 'roi_results.csv'} and {OUTPUT / 'summary.json'}")


if __name__ == "__main__":
    main()
