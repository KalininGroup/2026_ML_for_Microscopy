"""SE fix, idea 2: the SE photo as a veto.

Step 3 (scripts/measure_dark_smooth.py) makes a carbide map from the slow BSE
photo. Its biggest misses count smooth austenite as carbide. In Q980_0h_WC,
austenite is brighter than carbide in the SE photo (step 7b). So here the SE
photo may only say "no":

    1. Make step 3's carbide map, exactly as before.
    2. Find the brightest pixels of the slow SE photo (for example the brightest 10%).
    3. Erase those pixels from the carbide map. Count what is left.

The "veto share" is how many of the brightest SE pixels may say no.
Veto share 0 erases nothing, so it is step 3 itself.
A veto can only make the answer SMALLER than the map it starts from. But the fair
test picks the blur and the darkness weight again together with the veto share,
so the starting map is not always step 3's own map. scripts/se_fix_veto_robust.py
separates the two effects.

Fair test: one specimen is hidden at a time. The blur, the darkness weight and
the veto share are picked on the other two specimens only. The test is the same
code as in scripts/se_fix_third_clue.py (idea 1).

What the script prints:
  1. The fair test: step 3, step 3 + veto (share picked on the training
     specimens), and the veto forced on at each share.
  2. All 12 regions, before and after.
  3. NOT FAIR lines, for understanding only: settings picked WITH the answers
     of the regions they are scored on.

Run from the repository root (about 2 minutes):
    python scripts/se_fix_veto.py            # slow SE photo (default)
    python scripts/se_fix_veto.py se_low     # fast SE photo instead
Saves results/se_fix/veto_<SE photo>_summary.csv and veto_<SE photo>_regions.csv
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from reliable_sem.core import otsu

# Alexander's step 2 and step 3 helpers (same folder, so Python finds them).
from measure_darkness import DATA, load_photo, true_carbide_percent
from measure_dark_smooth import BLUR_STRENGTHS, DARKNESS_WEIGHTS, make_scores, measure_carbide_percent

# The fair test from idea 1. These helpers only look numbers up in a table of
# guesses; they do not care what the third setting means. There it was the
# "SE share", here it is the "veto share".
from se_fix_third_clue import (STEP3_REPORTED, average_per_sample, choose_settings, errors_with,
                               fair_test, not_fair_own_answers)

OUTPUT = Path("results/se_fix")

# How many of the brightest SE pixels may say "not carbide". 0 = no veto = step 3 exactly.
VETO_SHARES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]


# --- The measurement ------------------------------------------------------------


def step3_carbide_map(bse_scores, blur_strength, darkness_weight):
    """Step 3's answer as a map: True where step 3 says "carbide"."""
    darkness, smoothness = bse_scores
    mix = darkness_weight * darkness[blur_strength] + (1 - darkness_weight) * smoothness
    return mix > otsu(mix)  # high mix = dark and smooth = carbide


def apply_veto(is_carbide, se_darkness_rank, veto_share):
    """Erase from the carbide map every pixel that is among the brightest of the SE photo.

    se_darkness_rank goes from 0 (brightest SE pixel) to 1 (darkest SE pixel),
    so "rank below 0.1" means "among the brightest 10%".
    """
    bright_in_se = se_darkness_rank < veto_share
    return is_carbide & ~bright_in_se  # keep carbide only where SE does not say no


def measure_every_setting(regions, se_view):
    """Measure every region with every setting once.

    se_view says which SE photo to use: "se_high" (slow) or "se_low" (fast).
    Returns {(region name, blur, darkness weight, veto share): carbide %}.
    """
    guesses = {}
    for region in regions:
        name = region["roi"]
        # Scores of the slow BSE photo (dark, smooth) and darkness ranks of the SE photo.
        bse_scores = make_scores(load_photo(name, "bse_high"))
        se_darkness, _ = make_scores(load_photo(name, se_view))

        for blur_strength in BLUR_STRENGTHS:
            for weight in DARKNESS_WEIGHTS:
                is_carbide = step3_carbide_map(bse_scores, blur_strength, weight)
                for veto_share in VETO_SHARES:
                    # The SE photo is blurred as much as the BSE photo.
                    kept = apply_veto(is_carbide, se_darkness[blur_strength], veto_share)
                    guesses[(name, blur_strength, weight, veto_share)] = kept.mean() * 100

                # Check: with veto share 0 we must get exactly Alexander's step 3 number.
                step3_guess = measure_carbide_percent(bse_scores, blur_strength, weight)
                if guesses[(name, blur_strength, weight, 0.0)] != step3_guess:
                    raise ValueError(f"{name}: veto share 0 is not the same as step 3. Do not trust this script.")
        print(f"  measured {name}")
    return guesses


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

    # Fair rows. Step 3 again (no veto), then the veto share also picked on the training specimens.
    errors, settings = fair_test(regions, samples, guesses, truths, [0.0])
    table.append(("step 3 (slow BSE, no SE)", "fair", errors, settings))
    step3_settings = settings  # kept for the "too much or too little" column below
    errors, settings = fair_test(regions, samples, guesses, truths, VETO_SHARES)
    table.append(("step 3 + SE veto, share picked", "fair", errors, settings))
    # Veto forced on: each share is its own method, decided before looking at any result.
    for veto_share in VETO_SHARES[1:]:
        errors, settings = fair_test(regions, samples, guesses, truths, [veto_share])
        table.append((f"veto share forced to {veto_share}", "fair", errors, settings))

    # NOT FAIR rows, for understanding only.
    one_setting = choose_settings(regions, guesses, truths, [0.0])
    table.append(("one setting, all 12 answers, no veto", "NOT FAIR",
                  errors_with(one_setting, regions, guesses, truths), {s: one_setting for s in samples}))
    one_setting = choose_settings(regions, guesses, truths, VETO_SHARES)
    table.append(("one setting, all 12 answers, veto", "NOT FAIR",
                  errors_with(one_setting, regions, guesses, truths), {s: one_setting for s in samples}))
    errors, settings = not_fair_own_answers(regions, samples, guesses, truths, [0.0])
    table.append(("own answers per specimen, no veto", "NOT FAIR", errors, settings))
    errors, settings = not_fair_own_answers(regions, samples, guesses, truths, VETO_SHARES)
    table.append(("own answers per specimen, veto", "NOT FAIR", errors, settings))

    # Check: our step 3 row must be the numbers Alexander reported.
    step3_averages = average_per_sample(regions, samples, table[0][2])
    for sample in samples:
        if round(step3_averages[sample], 2) != STEP3_REPORTED[sample]:
            print(f"WARNING: step 3 for hidden {sample} is {step3_averages[sample]:.2f}, "
                  f"Alexander reported {STEP3_REPORTED[sample]:.2f}")

    # 1. The result table: average error per specimen, and the settings that were used.
    print("\nAverage error in pp per specimen (lower is better). Settings = (blur, darkness weight, veto share).")
    print(f"  {'method':<38}{'':<9}" + "".join(f"{sample:>12}" for sample in samples) + f"{'average':>10}")
    summary_rows = []
    for name, fairness, errors, settings in table:
        averages = average_per_sample(regions, samples, errors)
        overall = np.mean(list(averages.values()))
        print(f"  {name:<38}{fairness:<9}" + "".join(f"{averages[s]:>12.2f}" for s in samples) + f"{overall:>10.2f}")
        print(f"  {'':<38}{'':<9}" + "".join(f"{str(settings[s]):>17}" for s in samples))
        summary_rows.append([name, fairness] + [round(averages[s], 2) for s in samples] + [round(overall, 2)]
                            + [str(settings[s]) for s in samples])

    # 2. All 12 regions with the fair methods.
    #    First column: step 3's guess minus the true value. Plus = step 3 guesses too much.
    #    With the same blur and darkness weight, a veto can only help where this is plus.
    fair_rows = [row for row in table if row[1] == "fair"]
    titles = ["step 3", "veto picked"] + [f"veto {share}" for share in VETO_SHARES[1:]]
    print("\nAll 12 regions, fair test. 'guess-true' is step 3's guess minus the true value (plus = too much).")
    print("The other columns are pp off.")
    print(f"  {'region':<30}{'guess-true':>12}" + "".join(f"{title:>12}" for title in titles))
    region_rows = []
    for region in regions:
        name = region["roi"]
        blur_strength, weight, _ = step3_settings[region["specimen"]]
        too_much = guesses[(name, blur_strength, weight, 0.0)] - truths[name]
        region_errors = [row[2][name] for row in fair_rows]
        print(f"  {name:<30}{too_much:>+12.1f}" + "".join(f"{error:>12.1f}" for error in region_errors))
        region_rows.append([name, region["specimen"], round(truths[name], 2), round(too_much, 2)]
                           + [round(e, 2) for e in region_errors])

    # 3. Save both tables.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary_file = OUTPUT / f"veto_{se_view}_summary.csv"
    regions_file = OUTPUT / f"veto_{se_view}_regions.csv"
    with open(summary_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "fair"] + [f"mae_{s}" for s in samples] + ["mae_average"]
                        + [f"settings_{s}" for s in samples])
        writer.writerows(summary_rows)
    with open(regions_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["region", "hidden_sample", "true_pct", "step3_guess_minus_true_pp", "step3_error_pp",
                         "veto_picked_error_pp"] + [f"veto_{share}_error_pp" for share in VETO_SHARES[1:]])
        writer.writerows(region_rows)
    print(f"\nSaved {summary_file} and {regions_file}")


if __name__ == "__main__":
    main()
