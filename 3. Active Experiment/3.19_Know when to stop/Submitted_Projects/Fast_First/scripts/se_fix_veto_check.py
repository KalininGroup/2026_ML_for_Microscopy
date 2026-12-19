"""SE fix, idea 2, the check: WHY does the SE veto help?

scripts/se_fix_veto.py found that the SE veto lowers the fair error. Before we
believe "the SE photo sees the austenite", we test two boring explanations and
then look at the pixels.

  Control A, "BSE veto": the same veto, but the bright pixels come from the slow
      BSE photo itself. No SE photo is needed. If this is just as good, the gain
      comes from the veto RULE, not from the SE photo.
  Control B, "blind shrink": no veto, just make step 3's answer a fixed share
      smaller (for example 10% smaller). No pixel is looked at. If this is just
      as good, the veto only corrects "step 3 guesses too much".

Both controls go through the same fair test as the SE veto: one specimen is
hidden, every setting is picked on the other two.

Then we look at WHICH pixels each veto erased. This part uses the answers (the
answer masks, and the detailed 7-class masks to find austenite). It only
describes what happened. It never picks a setting.

  right erasures:  pixels the veto erased that really are not carbide (good)
  wrong erasures:  pixels the veto erased that really are carbide (bad)
  austenite:       austenite that is counted as carbide, before and after the veto
  overlap (IoU):   how well the carbide map lies on top of the answer mask
                   (1 = perfect). A fix that erases the RIGHT pixels raises it.
  wrongly added:   pixels in a carbide map that really are not carbide
  missed:          real carbide pixels that are not in the carbide map
                   (these two mistakes pull the area in opposite directions,
                   so the area can look right while the map is wrong)

"before" and "veto off" always mean the map with the veto's own blur and
darkness weight, before anything is erased. That is step 3's own map only when
the fair test picked the same blur and weight for both.

Run from the repository root (about 2 minutes):
    python scripts/se_fix_veto_check.py            # slow SE photo (default)
    python scripts/se_fix_veto_check.py se_low     # fast SE photo instead
Saves results/se_fix/veto_check_<SE photo>_summary.csv and veto_check_<SE photo>_regions.csv
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

# Alexander's helpers (same folder, so Python finds them). We do not change them.
from check_austenite_se import AUSTENITE_COLORS, class_pixels, load_detailed_mask
from measure_darkness import DATA, load_photo, true_carbide_percent
from measure_dark_smooth import BLUR_STRENGTHS, DARKNESS_WEIGHTS, make_scores, measure_carbide_percent

# Our own helpers from idea 1 (the fair test) and idea 2 (the veto).
from se_fix_third_clue import average_per_sample, fair_test
from se_fix_veto import VETO_SHARES, apply_veto, step3_carbide_map

OUTPUT = Path("results/se_fix")

# Control B: make step 3's answer this share smaller. 0 = step 3 exactly.
SHRINK_SHARES = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]


# --- Loading the answers (used for describing only) ---------------------------------


def load_answer_map(region_name):
    """The answer mask as a map: True where the pixel really is carbide."""
    return np.load(DATA / "labels" / f"{region_name}.npy").astype(bool)


def load_austenite_map(region):
    """True where the detailed 7-class mask says austenite. For diagnosis only."""
    color_mask = load_detailed_mask(region)
    austenite = np.zeros(color_mask.shape[:2], dtype=bool)
    for color in AUSTENITE_COLORS:
        austenite |= class_pixels(color_mask, color)
    return austenite


# --- Describing a veto ----------------------------------------------------------------


def percent(pixel_map):
    """Share of True pixels, in % of the whole photo."""
    return pixel_map.mean() * 100


def describe_veto(before, after, answer, austenite):
    """Compare the carbide map before and after a veto with the answers.

    All numbers are in % of the whole photo, except the overlap (0 to 1).
    """
    erased = before & ~after
    return {
        "erased_right": percent(erased & ~answer),         # erased, and really not carbide: good
        "erased_wrong": percent(erased & answer),          # erased, but really carbide: bad
        "austenite_before": percent(before & austenite),   # austenite counted as carbide before the veto
        "austenite_after": percent(after & austenite),     # ... and after the veto
        "added_wrong": percent(after & ~answer),           # in the map after the veto, but really not carbide
        "missed": percent(~after & answer),                # really carbide, but not in the map after the veto
        "overlap": (after & answer).sum() / (after | answer).sum(),
    }


def measure_every_setting(regions, se_view):
    """Measure every region with every setting once, for all three methods.

    se_view says which SE photo to use: "se_high" (slow) or "se_low" (fast).

    Returns two dictionaries, both with the keys "se_veto", "bse_veto" and "shrink":
      guesses[method][(region name, blur, darkness weight, share)] = carbide %
      details[method][(region name, blur, darkness weight, share)] = describe_veto(...)
                                                                    (the two vetoes only)
    """
    guesses = {"se_veto": {}, "bse_veto": {}, "shrink": {}}
    details = {"se_veto": {}, "bse_veto": {}}
    for region in regions:
        name = region["roi"]
        bse_scores = make_scores(load_photo(name, "bse_high"))
        bse_darkness, _ = bse_scores
        se_darkness, _ = make_scores(load_photo(name, se_view))
        answer = load_answer_map(name)
        austenite = load_austenite_map(region)

        for blur_strength in BLUR_STRENGTHS:
            for weight in DARKNESS_WEIGHTS:
                is_carbide = step3_carbide_map(bse_scores, blur_strength, weight)

                for veto_share in VETO_SHARES:
                    key = (name, blur_strength, weight, veto_share)
                    # The SE veto, exactly as in se_fix_veto.py.
                    kept = apply_veto(is_carbide, se_darkness[blur_strength], veto_share)
                    guesses["se_veto"][key] = percent(kept)
                    details["se_veto"][key] = describe_veto(is_carbide, kept, answer, austenite)
                    # Control A: the same veto with the BSE photo's own bright pixels.
                    kept = apply_veto(is_carbide, bse_darkness[blur_strength], veto_share)
                    guesses["bse_veto"][key] = percent(kept)
                    details["bse_veto"][key] = describe_veto(is_carbide, kept, answer, austenite)

                # Check: with veto share 0 we must get exactly Alexander's step 3 number.
                step3_guess = measure_carbide_percent(bse_scores, blur_strength, weight)
                if guesses["se_veto"][(name, blur_strength, weight, 0.0)] != step3_guess:
                    raise ValueError(f"{name}: veto share 0 is not the same as step 3. Do not trust this script.")

                # Control B: no pixels, just a smaller answer.
                for shrink_share in SHRINK_SHARES:
                    key = (name, blur_strength, weight, shrink_share)
                    guesses["shrink"][key] = percent(is_carbide) * (1 - shrink_share)
        print(f"  measured {name}")
    return guesses, details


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
    guesses, details = measure_every_setting(regions, se_view)

    # The same fair test for every method: (name, errors per region, settings per hidden specimen).
    table = []
    errors, settings = fair_test(regions, samples, guesses["se_veto"], truths, [0.0])
    table.append(("step 3 (slow BSE, no SE)", errors, settings))
    errors, settings = fair_test(regions, samples, guesses["se_veto"], truths, VETO_SHARES)
    table.append(("SE veto", errors, settings))
    errors, settings = fair_test(regions, samples, guesses["bse_veto"], truths, VETO_SHARES)
    table.append(("control A: BSE veto (no SE photo)", errors, settings))
    errors, settings = fair_test(regions, samples, guesses["shrink"], truths, SHRINK_SHARES)
    table.append(("control B: blind shrink (no pixels)", errors, settings))

    # 1. The fair test.
    print("\nFair test, average error in pp per specimen (lower is better). Settings = (blur, darkness weight, share).")
    print(f"  {'method':<38}" + "".join(f"{sample:>12}" for sample in samples) + f"{'average':>10}")
    summary_rows = []
    for name, errors, settings in table:
        averages = average_per_sample(regions, samples, errors)
        overall = np.mean(list(averages.values()))
        print(f"  {name:<38}" + "".join(f"{averages[s]:>12.2f}" for s in samples) + f"{overall:>10.2f}")
        print(f"  {'':<38}" + "".join(f"{str(settings[s]):>17}" for s in samples))
        summary_rows.append([name] + [round(averages[s], 2) for s in samples] + [round(overall, 2)]
                            + [str(settings[s]) for s in samples])

    # 2. All 12 regions.
    print("\nAll 12 regions, fair test (pp off):")
    print(f"  {'region':<30}" + "".join(f"{title:>12}" for title in ["step 3", "SE veto", "BSE veto", "shrink"]))
    for region in regions:
        name = region["roi"]
        print(f"  {name:<30}" + "".join(f"{errors[name]:>12.1f}" for _, errors, _ in table))

    # 3. Step 3's own carbide maps against the answers. (Uses the answers. Describing only.)
    step3_settings = table[0][2]
    print("\nStep 3's own carbide maps (fair settings), in % of the photo. USES THE ANSWERS to describe.")
    print(f"  {'region':<30}{'wrongly':>10}{'missed':>10}{'austenite':>12}{'area error':>12}")
    print(f"  {'':<30}{'added':>10}{'':>10}{'as carbide':>12}{'(pp off)':>12}")
    for region in regions:
        name = region["roi"]
        step3 = details["se_veto"][(name,) + step3_settings[region["specimen"]]]   # share 0 = step 3's own map
        print(f"  {name:<30}{step3['added_wrong']:>10.1f}{step3['missed']:>10.1f}"
              f"{step3['austenite_after']:>12.1f}{table[0][1][name]:>12.1f}")

    # 4. Which pixels did each veto erase? (Uses the answers. Describing only.)
    region_rows = []
    for method, title, table_row in [("se_veto", "SE veto", table[1]), ("bse_veto", "BSE veto (control A)", table[2])]:
        veto_errors, veto_settings = table_row[1], table_row[2]
        print(f"\nWhat the {title} erased, with the settings from the fair test. In % of the photo; overlap is 0 to 1.")
        print("USES THE ANSWERS (answer masks and 7-class masks) to describe; nothing is picked with them.")
        print("'before' and 'veto off' = the map with the veto's own blur and darkness weight, nothing erased yet.")
        print(f"  {'region':<30}{'erased':>8}{'erased':>8}{'austenite as carbide':>24}"
              f"{'overlap':>10}{'overlap':>10}{'overlap':>10}")
        print(f"  {'':<30}{'right':>8}{'wrong':>8}{'before':>12}{'after':>12}{'step 3':>10}{'veto off':>10}{'veto on':>10}")
        step3_overlaps = []
        off_overlaps = []
        veto_overlaps = []
        for region in regions:
            name = region["roi"]
            sample = region["specimen"]
            blur_strength, weight, _ = veto_settings[sample]
            step3 = details["se_veto"][(name,) + step3_settings[sample]]   # share 0 = step 3's own map
            veto_off = details[method][(name, blur_strength, weight, 0.0)]  # the veto's blur and weight, nothing erased
            veto = details[method][(name,) + veto_settings[sample]]
            step3_overlaps.append(step3["overlap"])
            off_overlaps.append(veto_off["overlap"])
            veto_overlaps.append(veto["overlap"])
            print(f"  {name:<30}{veto['erased_right']:>8.1f}{veto['erased_wrong']:>8.1f}"
                  f"{veto['austenite_before']:>12.1f}{veto['austenite_after']:>12.1f}"
                  f"{step3['overlap']:>10.2f}{veto_off['overlap']:>10.2f}{veto['overlap']:>10.2f}")
            region_rows.append([method, name, sample, round(table[0][1][name], 2), round(veto_errors[name], 2),
                                round(veto["erased_right"], 2), round(veto["erased_wrong"], 2),
                                round(veto["austenite_before"], 2), round(veto["austenite_after"], 2),
                                round(step3["added_wrong"], 2), round(step3["missed"], 2),
                                round(step3["overlap"], 3), round(veto_off["overlap"], 3), round(veto["overlap"], 3)])
        print(f"  {'average of the 12 regions':<30}{'':>40}"
              f"{np.mean(step3_overlaps):>10.2f}{np.mean(off_overlaps):>10.2f}{np.mean(veto_overlaps):>10.2f}")
        for sample in samples:
            rows = [i for i, region in enumerate(regions) if region["specimen"] == sample]
            print(f"  {'average of ' + sample:<30}{'':>40}{np.mean([step3_overlaps[i] for i in rows]):>10.2f}"
                  f"{np.mean([off_overlaps[i] for i in rows]):>10.2f}{np.mean([veto_overlaps[i] for i in rows]):>10.2f}")

    # 5. Save both tables.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary_file = OUTPUT / f"veto_check_{se_view}_summary.csv"
    regions_file = OUTPUT / f"veto_check_{se_view}_regions.csv"
    with open(summary_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method"] + [f"mae_{s}" for s in samples] + ["mae_average"]
                        + [f"settings_{s}" for s in samples])
        writer.writerows(summary_rows)
    with open(regions_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "region", "hidden_sample", "step3_error_pp", "veto_error_pp",
                         "erased_right_pct", "erased_wrong_pct", "austenite_as_carbide_before_pct",
                         "austenite_as_carbide_after_pct", "step3_wrongly_added_pct", "step3_missed_pct",
                         "overlap_step3", "overlap_veto_off", "overlap_veto_on"])
        writer.writerows(region_rows)
    print(f"\nSaved {summary_file} and {regions_file}")


if __name__ == "__main__":
    main()
