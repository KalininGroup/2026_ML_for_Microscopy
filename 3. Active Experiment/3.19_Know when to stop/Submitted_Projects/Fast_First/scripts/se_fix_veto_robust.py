"""SE fix, idea 2, the stress test: how far can we trust the veto's better number?

scripts/se_fix_veto.py found that the SE veto lowers the fair error from 4.52
to 3.06 pp. Three questions before anyone builds on that number.

1. How much of the gain is the veto itself?
   The veto row picks the blur, the darkness weight and the veto share
   TOGETHER on the training specimens. That can also change the blur compared
   with step 3. So we print four rows:
     a. step 3
     b. the veto's blur and darkness weight with the veto switched off
        (only a look: it shows what the changed blur does on its own)
     c. step 3's blur and darkness weight, only the veto share picked on
        training (fair; this is the veto exactly as the SE fix note in DECISIONS.md words it)
     d. the SE veto with everything picked together (the row from se_fix_veto.py)

2. Does the result survive when one training region is missing?
   Each hidden specimen has 8 training regions. We leave one of them out,
   pick the settings on the other 7 and measure the hidden specimen. That
   gives 8 answers per specimen. A result we can trust is almost the same all
   8 times. (Still fair: the hidden specimen's answers pick nothing.)

3. Does it matter WHERE the SE photo is bright?
   We put the SE photo in the wrong place (turned upside down, mirrored,
   shifted by 50 pixels) and run the same fair test. A photo in the wrong
   place erases the same NUMBER of pixels, but no longer the right ones. If
   that works as well as the real photo, the veto is not using what the SE
   photo shows.

Run from the repository root (about 3 minutes):
    python scripts/se_fix_veto_robust.py            # slow SE photo (default)
    python scripts/se_fix_veto_robust.py se_low     # fast SE photo instead
Saves results/se_fix/veto_robust_<SE photo>.csv
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

# Alexander's step 2 and step 3 helpers (same folder, so Python finds them).
from measure_darkness import DATA, load_photo, true_carbide_percent
from measure_dark_smooth import BLUR_STRENGTHS, DARKNESS_WEIGHTS, make_scores, measure_carbide_percent

# Our own helpers from idea 1 (the fair test) and idea 2 (the veto).
from se_fix_third_clue import average_per_sample, choose_settings, errors_with, fair_test
from se_fix_veto import VETO_SHARES, apply_veto, step3_carbide_map

OUTPUT = Path("results/se_fix")

# Question 3: the ways we put the SE photo in the wrong place.
WRONG_PLACES = ["turned upside down", "mirrored left-right", "mirrored top-bottom",
                "shifted 50 px right", "shifted 50 px left", "shifted 50 px down", "shifted 50 px up"]


# --- The measurement ------------------------------------------------------------


def put_in_wrong_place(rank_map, how):
    """Move the SE darkness ranks so that they no longer lie on top of the BSE photo.

    A shift pushes pixels out on one side; they come back in on the other side.
    """
    if how == "turned upside down":
        return rank_map[::-1, ::-1]
    if how == "mirrored left-right":
        return rank_map[:, ::-1]
    if how == "mirrored top-bottom":
        return rank_map[::-1, :]
    if how == "shifted 50 px right":
        return np.roll(rank_map, 50, axis=1)
    if how == "shifted 50 px left":
        return np.roll(rank_map, -50, axis=1)
    if how == "shifted 50 px down":
        return np.roll(rank_map, 50, axis=0)
    if how == "shifted 50 px up":
        return np.roll(rank_map, -50, axis=0)
    raise ValueError(f"unknown wrong place: {how}")


def measure_every_setting(regions, se_view):
    """Measure every region with every setting once, with the SE photo in every place.

    se_view says which SE photo to use: "se_high" (slow) or "se_low" (fast).
    Returns guesses[place][(region name, blur, darkness weight, veto share)] = carbide %,
    where place is "real" or one of WRONG_PLACES.
    """
    guesses = {"real": {}}
    for how in WRONG_PLACES:
        guesses[how] = {}

    for region in regions:
        name = region["roi"]
        bse_scores = make_scores(load_photo(name, "bse_high"))
        se_darkness, _ = make_scores(load_photo(name, se_view))

        for blur_strength in BLUR_STRENGTHS:
            # The SE darkness ranks for this blur: in the right place and in every wrong place.
            placed = {"real": se_darkness[blur_strength]}
            for how in WRONG_PLACES:
                placed[how] = put_in_wrong_place(se_darkness[blur_strength], how)

            for weight in DARKNESS_WEIGHTS:
                is_carbide = step3_carbide_map(bse_scores, blur_strength, weight)
                for veto_share in VETO_SHARES:
                    key = (name, blur_strength, weight, veto_share)
                    for place in placed:
                        kept = apply_veto(is_carbide, placed[place], veto_share)
                        guesses[place][key] = kept.mean() * 100

                # Check: with veto share 0 we must get exactly Alexander's step 3 number.
                step3_guess = measure_carbide_percent(bse_scores, blur_strength, weight)
                if guesses["real"][(name, blur_strength, weight, 0.0)] != step3_guess:
                    raise ValueError(f"{name}: veto share 0 is not the same as step 3. Do not trust this script.")
        print(f"  measured {name}")
    return guesses


# --- Question 1: the veto itself, or the changed blur? ------------------------------


def veto_switched_off(regions, samples, guesses, truths, veto_settings):
    """The veto's blur and darkness weight with the veto share set to 0.

    Only a look. Nobody would pick these settings without the veto, so it is not a method.
    """
    errors = {}
    settings = {}
    for sample in samples:
        blur_strength, weight, _ = veto_settings[sample]
        settings[sample] = (blur_strength, weight, 0.0)
        testing = [r for r in regions if r["specimen"] == sample]
        errors.update(errors_with(settings[sample], testing, guesses, truths))
    return errors, settings


def choose_share_only(training, guesses, truths, blur_strength, weight):
    """Keep the blur and the darkness weight; pick only the veto share on the training regions."""
    best_share = None
    best_error = None
    for veto_share in VETO_SHARES:  # 0 comes first, so on a tie we keep "no veto"
        errors = []
        for region in training:
            guess = guesses[(region["roi"], blur_strength, weight, veto_share)]
            errors.append(abs(guess - truths[region["roi"]]))
        if best_error is None or np.mean(errors) < best_error:
            best_share = veto_share
            best_error = np.mean(errors)
    return best_share


def veto_on_step3_settings(regions, samples, guesses, truths, step3_settings):
    """Fair test of: step 3's blur and darkness weight, plus a veto share picked on training."""
    errors = {}
    settings = {}
    for hidden_sample in samples:
        training = [r for r in regions if r["specimen"] != hidden_sample]
        testing = [r for r in regions if r["specimen"] == hidden_sample]
        blur_strength, weight, _ = step3_settings[hidden_sample]  # picked on training, without any veto
        veto_share = choose_share_only(training, guesses, truths, blur_strength, weight)
        settings[hidden_sample] = (blur_strength, weight, veto_share)
        errors.update(errors_with(settings[hidden_sample], testing, guesses, truths))
    return errors, settings


# --- Question 2: one training region missing ----------------------------------------


def one_training_region_missing(regions, samples, guesses, truths, allowed_shares):
    """Leave one training region out, pick the settings again, measure the hidden specimen.

    Does this in all 8 ways. Returns {hidden specimen: list of 8 average errors in pp}.
    """
    results = {}
    for hidden_sample in samples:
        training = [r for r in regions if r["specimen"] != hidden_sample]
        testing = [r for r in regions if r["specimen"] == hidden_sample]
        results[hidden_sample] = []
        for missing in training:
            smaller_training = [r for r in training if r["roi"] != missing["roi"]]
            settings = choose_settings(smaller_training, guesses, truths, allowed_shares)
            errors = errors_with(settings, testing, guesses, truths)
            results[hidden_sample].append(np.mean(list(errors.values())))
    return results


# --- Everything together -----------------------------------------------------------


def main():
    regions = json.loads((DATA / "index.json").read_text())["regions"]
    samples = sorted({region["specimen"] for region in regions})

    # The correct answers. Only the training specimens' answers are ever used to pick settings.
    truths = {}
    for region in regions:
        truths[region["roi"]] = true_carbide_percent(region["roi"])

    # Which SE photo to use: the slow one (default) or the fast one ("se_low").
    se_view = sys.argv[1] if len(sys.argv) > 1 else "se_high"

    print(f"Measuring 12 regions with every setting (slow BSE photo + {se_view} photo, in 8 places)...")
    guesses = measure_every_setting(regions, se_view)
    real = guesses["real"]
    csv_rows = []

    # Question 1: how much of the gain is the veto itself?
    step3_errors, step3_settings = fair_test(regions, samples, real, truths, [0.0])
    veto_errors, veto_settings = fair_test(regions, samples, real, truths, VETO_SHARES)
    off_errors, off_settings = veto_switched_off(regions, samples, real, truths, veto_settings)
    part_errors, part_settings = veto_on_step3_settings(regions, samples, real, truths, step3_settings)

    print("\n1. How much of the gain is the veto itself? Average error in pp per specimen.")
    print("   Settings = (blur, darkness weight, veto share).")
    print(f"  {'row':<50}" + "".join(f"{sample:>12}" for sample in samples) + f"{'average':>10}")
    question1 = [("a. step 3 (fair)", step3_errors, step3_settings),
                 ("b. veto's blur and weight, veto off (a look)", off_errors, off_settings),
                 ("c. step 3's blur and weight + veto share (fair)", part_errors, part_settings),
                 ("d. SE veto, all picked together (fair)", veto_errors, veto_settings)]
    for name, errors, settings in question1:
        averages = average_per_sample(regions, samples, errors)
        overall = np.mean(list(averages.values()))
        print(f"  {name:<50}" + "".join(f"{averages[s]:>12.2f}" for s in samples) + f"{overall:>10.2f}")
        print(f"  {'':<50}" + "".join(f"{str(settings[s]):>17}" for s in samples))
        csv_rows.append(["1", name] + [round(averages[s], 2) for s in samples] + [round(overall, 2)]
                        + [" ".join(str(settings[s]) for s in samples)])

    # Question 2: one training region missing.
    print("\n2. One training region missing, in all 8 ways. Error of the hidden specimen in pp:")
    print("   lowest to highest (average of the 8).")
    print(f"  {'method':<12}" + "".join(f"{sample:>28}" for sample in samples) + f"{'average':>10}")
    for name, allowed_shares in [("step 3", [0.0]), ("SE veto", VETO_SHARES)]:
        results = one_training_region_missing(regions, samples, real, truths, allowed_shares)
        cells = []
        for sample in samples:
            eight = results[sample]
            cells.append(f"{min(eight):.2f} to {max(eight):.2f} ({np.mean(eight):.2f})")
        overall = np.mean([np.mean(results[s]) for s in samples])
        print(f"  {name:<12}" + "".join(f"{cell:>28}" for cell in cells) + f"{overall:>10.2f}")
        csv_rows.append(["2", name + ", one training region missing: average of the 8"]
                        + [round(np.mean(results[s]), 2) for s in samples] + [round(overall, 2)]
                        + [" | ".join(cells)])

    # Question 3: the SE photo in the wrong place.
    print("\n3. The SE photo in the wrong place, same fair test. Average error in pp per specimen.")
    print(f"  {'SE photo':<30}" + "".join(f"{sample:>12}" for sample in samples) + f"{'average':>10}")
    real_averages = average_per_sample(regions, samples, veto_errors)
    real_overall = np.mean(list(real_averages.values()))
    print(f"  {'in the right place (real)':<30}" + "".join(f"{real_averages[s]:>12.2f}" for s in samples)
          + f"{real_overall:>10.2f}")
    as_good = {sample: 0 for sample in samples}  # wrong places that are at least as good as the real photo
    as_good_overall = 0
    wrong_overalls = []
    for how in WRONG_PLACES:
        errors, settings = fair_test(regions, samples, guesses[how], truths, VETO_SHARES)
        averages = average_per_sample(regions, samples, errors)
        overall = np.mean(list(averages.values()))
        wrong_overalls.append(overall)
        print(f"  {how:<30}" + "".join(f"{averages[s]:>12.2f}" for s in samples) + f"{overall:>10.2f}")
        for sample in samples:
            if averages[sample] <= real_averages[sample]:
                as_good[sample] += 1
        if overall <= real_overall:
            as_good_overall += 1
        csv_rows.append(["3", "SE photo " + how] + [round(averages[s], 2) for s in samples] + [round(overall, 2)]
                        + [" ".join(str(settings[s]) for s in samples)])
    count = len(WRONG_PLACES)
    print(f"  {'wrong places as good as real':<30}" + "".join(f"{f'{as_good[s]} of {count}':>12}" for s in samples)
          + f"{f'{as_good_overall} of {count}':>10}")
    print(f"  Wrong places, average error: lowest {min(wrong_overalls):.2f}, middle one {np.median(wrong_overalls):.2f}, "
          f"highest {max(wrong_overalls):.2f}. Real photo: {real_overall:.2f}. Step 3: "
          f"{np.mean(list(average_per_sample(regions, samples, step3_errors).values())):.2f}.")

    # Save everything in one table.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT / f"veto_robust_{se_view}.csv"
    with open(output_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["question", "row"] + [f"mae_{s}" for s in samples] + ["mae_average", "settings_or_range"])
        writer.writerows(csv_rows)
    print(f"\nSaved {output_file}")


if __name__ == "__main__":
    main()
