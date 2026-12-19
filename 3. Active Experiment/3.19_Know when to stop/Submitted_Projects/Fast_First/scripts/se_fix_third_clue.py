"""SE fix, idea 1: use the slow SE photo as a third clue.

Step 3 (scripts/measure_dark_smooth.py) measures carbide on the slow BSE photo
with two clues, "dark" and "smooth". Its biggest misses count smooth austenite
as carbide. In Q980_0h_WC, austenite is brighter than carbide in the SE photo
(step 7b). Question: does a third clue, "dark in the SE photo", help?

The mix for every pixel:
    BSE mix = darkness weight x (dark in BSE) + the rest x (smooth)      <- step 3
    mix     = (1 - SE share) x BSE mix + SE share x (dark in SE)         <- new
All three clues are ranks from 0 to 1 inside their own photo, like in step 3.
Otsu then splits the mix into "carbide" and "metal". SE share 0 is step 3 itself.

Fair test: one specimen is hidden at a time. The blur, the darkness weight and
the SE share are picked on the other two specimens only.

What the script prints:
  1. The fair test: step 3, step 3 + SE (share picked on the training
     specimens), and SE forced on at each share (blur and darkness weight are
     still picked on the training specimens).
  2. All 12 regions, before and after.
  3. NOT FAIR lines, for understanding only: settings picked WITH the answers
     of the regions they are scored on. They show the best the SE clue could
     do, so we can tell "the idea is weak" apart from "the fair test is hard".

Run from the repository root (about 2 minutes):
    python scripts/se_fix_third_clue.py            # slow SE photo (default)
    python scripts/se_fix_third_clue.py se_low     # fast SE photo instead
Saves results/se_fix/third_clue_<SE photo>_summary.csv and third_clue_<SE photo>_regions.csv
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from reliable_sem.core import otsu

# Alexander's step 2 and step 3 helpers (same folder, so Python finds them).
# We use them as they are; we do not change them.
from measure_darkness import DATA, load_photo, true_carbide_percent
from measure_dark_smooth import BLUR_STRENGTHS, DARKNESS_WEIGHTS, make_scores, measure_carbide_percent

OUTPUT = Path("results/se_fix")

# How much of the mix is the SE clue. 0 = no SE = step 3 exactly.
# 1.0 is left out: a single rank map has every value equally common, so Otsu
# would have no valley to find (the same reason as in step 3).
SE_SHARES = [0.0, 0.25, 0.5, 0.75]

# What step 3 got on the slow BSE photo (DECISIONS.md).
STEP3_REPORTED = {"AsCast": 5.05, "Q980_0h_WC": 5.31, "Q980_9h_AC": 3.21}


# --- The measurement ------------------------------------------------------------


def measure_with_se(bse_scores, se_darkness, blur_strength, darkness_weight, se_share):
    """Mix the two BSE clues with the SE clue, let Otsu split the mix, count the carbide pixels."""
    darkness, smoothness = bse_scores
    bse_mix = darkness_weight * darkness[blur_strength] + (1 - darkness_weight) * smoothness
    mix = (1 - se_share) * bse_mix + se_share * se_darkness[blur_strength]
    is_carbide = mix > otsu(mix)  # high mix = dark in BSE, smooth, and dark in SE
    return is_carbide.mean() * 100


def measure_every_setting(regions, se_view):
    """Measure every region with every setting once.

    se_view says which SE photo to use: "se_high" (slow) or "se_low" (fast).
    Returns {(region name, blur, darkness weight, SE share): carbide %}.
    The tests below only look numbers up in this table, so they are quick.
    """
    guesses = {}
    for region in regions:
        name = region["roi"]
        # Scores of the slow BSE photo (dark, smooth) and of the SE photo.
        # make_scores also works on an SE photo; we keep only its darkness ranks.
        bse_scores = make_scores(load_photo(name, "bse_high"))
        se_darkness, _ = make_scores(load_photo(name, se_view))

        for blur_strength in BLUR_STRENGTHS:
            for weight in DARKNESS_WEIGHTS:
                for se_share in SE_SHARES:
                    guesses[(name, blur_strength, weight, se_share)] = measure_with_se(
                        bse_scores, se_darkness, blur_strength, weight, se_share)

                # Check: with SE share 0 we must get exactly Alexander's step 3 number.
                step3_guess = measure_carbide_percent(bse_scores, blur_strength, weight)
                if guesses[(name, blur_strength, weight, 0.0)] != step3_guess:
                    raise ValueError(f"{name}: SE share 0 is not the same as step 3. Do not trust this script.")
        print(f"  measured {name}")
    return guesses


# --- Picking settings and scoring -------------------------------------------------


def choose_settings(chosen_on, guesses, truths, allowed_se_shares):
    """Try every setting on the given regions; keep the one with the lowest average error."""
    best_settings = None
    best_error = None
    for se_share in allowed_se_shares:  # 0 comes first, so on a tie we keep "no SE" (simpler)
        for blur_strength in BLUR_STRENGTHS:
            for weight in DARKNESS_WEIGHTS:
                errors = []
                for region in chosen_on:
                    guess = guesses[(region["roi"], blur_strength, weight, se_share)]
                    errors.append(abs(guess - truths[region["roi"]]))
                if best_error is None or np.mean(errors) < best_error:
                    best_settings = (blur_strength, weight, se_share)
                    best_error = np.mean(errors)
    return best_settings


def errors_with(settings, scored_regions, guesses, truths):
    """Error in pp of each given region when it is measured with one setting."""
    blur_strength, weight, se_share = settings
    errors = {}
    for region in scored_regions:
        guess = guesses[(region["roi"], blur_strength, weight, se_share)]
        errors[region["roi"]] = abs(guess - truths[region["roi"]])
    return errors


def fair_test(regions, samples, guesses, truths, allowed_se_shares):
    """Hide one specimen at a time; pick the settings on the other two; measure the hidden one.

    Returns two things:
      errors:   {region name: error in pp}
      settings: {hidden specimen: (blur, darkness weight, SE share) picked on the other two}
    """
    errors = {}
    settings = {}
    for hidden_sample in samples:
        training = [r for r in regions if r["specimen"] != hidden_sample]
        testing = [r for r in regions if r["specimen"] == hidden_sample]
        # Only the training regions (and their answers) are used to pick the settings.
        settings[hidden_sample] = choose_settings(training, guesses, truths, allowed_se_shares)
        errors.update(errors_with(settings[hidden_sample], testing, guesses, truths))
    return errors, settings


def not_fair_own_answers(regions, samples, guesses, truths, allowed_se_shares):
    """NOT FAIR: for each specimen, pick the settings with that specimen's OWN answers.

    This is the best this method could ever do on each specimen. It is not a result.
    """
    errors = {}
    settings = {}
    for sample in samples:
        own_regions = [r for r in regions if r["specimen"] == sample]
        settings[sample] = choose_settings(own_regions, guesses, truths, allowed_se_shares)
        errors.update(errors_with(settings[sample], own_regions, guesses, truths))
    return errors, settings


def average_per_sample(regions, samples, errors):
    """Average error of each specimen's regions: {specimen: average error in pp}."""
    averages = {}
    for sample in samples:
        sample_errors = [errors[r["roi"]] for r in regions if r["specimen"] == sample]
        averages[sample] = np.mean(sample_errors)
    return averages


# --- Everything together -----------------------------------------------------------


def main():
    regions = json.loads((DATA / "index.json").read_text())["regions"]
    samples = sorted({region["specimen"] for region in regions})

    # The correct answers. The fair test only uses the training specimens' answers to pick settings.
    truths = {}
    for region in regions:
        truths[region["roi"]] = true_carbide_percent(region["roi"])

    # Which SE photo to use: the slow one (default) or the fast one ("se_low").
    se_view = sys.argv[1] if len(sys.argv) > 1 else "se_high"

    print(f"Measuring 12 regions with every setting (slow BSE photo + {se_view} photo)...")
    guesses = measure_every_setting(regions, se_view)

    # Every row of the result table: (name, fair or not, errors per region, settings per specimen).
    table = []

    # Fair rows. Step 3 again (SE not allowed), then the SE share also picked on the training specimens.
    errors, settings = fair_test(regions, samples, guesses, truths, [0.0])
    table.append(("step 3 (slow BSE, no SE)", "fair", errors, settings))
    errors, settings = fair_test(regions, samples, guesses, truths, SE_SHARES)
    table.append(("step 3 + SE, share picked", "fair", errors, settings))
    # SE forced on: each share is its own method, decided before looking at any result.
    for se_share in SE_SHARES[1:]:
        errors, settings = fair_test(regions, samples, guesses, truths, [se_share])
        table.append((f"SE share forced to {se_share}", "fair", errors, settings))

    # NOT FAIR rows, for understanding only.
    one_setting = choose_settings(regions, guesses, truths, [0.0])
    table.append(("one setting, all 12 answers, no SE", "NOT FAIR",
                  errors_with(one_setting, regions, guesses, truths), {s: one_setting for s in samples}))
    one_setting = choose_settings(regions, guesses, truths, SE_SHARES)
    table.append(("one setting, all 12 answers, SE", "NOT FAIR",
                  errors_with(one_setting, regions, guesses, truths), {s: one_setting for s in samples}))
    errors, settings = not_fair_own_answers(regions, samples, guesses, truths, [0.0])
    table.append(("own answers per specimen, no SE", "NOT FAIR", errors, settings))
    errors, settings = not_fair_own_answers(regions, samples, guesses, truths, SE_SHARES)
    table.append(("own answers per specimen, SE", "NOT FAIR", errors, settings))

    # Check: our step 3 row must be the numbers Alexander reported.
    step3_averages = average_per_sample(regions, samples, table[0][2])
    for sample in samples:
        if round(step3_averages[sample], 2) != STEP3_REPORTED[sample]:
            print(f"WARNING: step 3 for hidden {sample} is {step3_averages[sample]:.2f}, "
                  f"Alexander reported {STEP3_REPORTED[sample]:.2f}")

    # 1. The result table: average error per specimen, and the settings that were used.
    print("\nAverage error in pp per specimen (lower is better). Settings = (blur, darkness weight, SE share).")
    print(f"  {'method':<36}{'':<9}" + "".join(f"{sample:>12}" for sample in samples) + f"{'average':>10}")
    summary_rows = []
    for name, fairness, errors, settings in table:
        averages = average_per_sample(regions, samples, errors)
        overall = np.mean(list(averages.values()))
        print(f"  {name:<36}{fairness:<9}" + "".join(f"{averages[s]:>12.2f}" for s in samples) + f"{overall:>10.2f}")
        print(f"  {'':<36}{'':<9}" + "".join(f"{str(settings[s]):>17}" for s in samples))
        summary_rows.append([name, fairness] + [round(averages[s], 2) for s in samples] + [round(overall, 2)]
                            + [str(settings[s]) for s in samples])

    # 2. All 12 regions with the fair methods.
    fair_rows = [row for row in table if row[1] == "fair"]
    print("\nAll 12 regions, fair test (pp off):")
    print(f"  {'region':<30}" + "".join(f"{title:>12}" for title in ["step 3", "SE picked", "SE 0.25", "SE 0.5", "SE 0.75"]))
    region_rows = []
    for region in regions:
        name = region["roi"]
        region_errors = [row[2][name] for row in fair_rows]
        print(f"  {name:<30}" + "".join(f"{error:>12.1f}" for error in region_errors))
        region_rows.append([name, region["specimen"], round(truths[name], 2)] + [round(e, 2) for e in region_errors])

    # 3. Save both tables.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary_file = OUTPUT / f"third_clue_{se_view}_summary.csv"
    regions_file = OUTPUT / f"third_clue_{se_view}_regions.csv"
    with open(summary_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "fair"] + [f"mae_{s}" for s in samples] + ["mae_average"]
                        + [f"settings_{s}" for s in samples])
        writer.writerows(summary_rows)
    with open(regions_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["region", "hidden_sample", "true_pct", "step3_error_pp", "se_picked_error_pp",
                         "se_0.25_error_pp", "se_0.5_error_pp", "se_0.75_error_pp"])
        writer.writerows(region_rows)
    print(f"\nSaved {summary_file} and {regions_file}")


if __name__ == "__main__":
    main()
