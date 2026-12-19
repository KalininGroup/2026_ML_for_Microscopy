"""Step 3: measure carbide with two clues, "dark" AND "smooth", and test it fairly.

Carbide in BSE photos is darker than the metal, and it looks smooth while the
metal looks grainy. For every pixel we make two scores:

  darkness score:   how dark the pixel is (after a blur)
  smoothness score: how little the brightness wiggles around the pixel

Both scores are turned into RANKS inside the photo: the lowest pixel gets 0,
the highest gets 1, everything else in between. Ranks don't care whether a
whole photo is lighter or darker than another photo.

We mix the two ranks (for example 50% darkness + 50% smoothness) and let Otsu
split the mix into "carbide" and "metal".

Run from the repository root:
    python scripts/measure_dark_smooth.py             # fast BSE photos (default)
    python scripts/measure_dark_smooth.py bse_high    # slow BSE photos

The result table is saved in results/dark_smooth/<view>.csv
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

from reliable_sem.core import normalize, otsu

# Reuse the loaders we wrote in step 2 (same folder, so Python finds them).
from measure_darkness import BAR_TO_BEAT, DATA, load_photo, true_carbide_percent

OUTPUT = Path("results/dark_smooth")
BLUR_STRENGTHS = [1, 2, 4, 8]
# How much of the mix is darkness (the rest is smoothness).
# 1.0 and 0.0 are left out: a single rank map has every value equally common,
# so Otsu would have no valley to find. Darkness alone is step 2's script.
DARKNESS_WEIGHTS = [0.75, 0.5, 0.25]


# --- Building blocks ----------------------------------------------------------


def to_ranks(values):
    """Replace every pixel by its rank in this photo: 0 = lowest, 1 = highest."""
    flat = values.ravel()                       # the grid as one long list
    order = np.argsort(flat, kind="stable")     # positions from lowest to highest
    ranks = np.empty(flat.size)
    ranks[order] = np.linspace(0, 1, flat.size)  # lowest gets 0 ... highest gets 1
    return ranks.reshape(values.shape)          # back to a grid


def roughness(photo):
    """How grainy the area around each pixel is (bigger = grainier).

    1. Light blur minus strong blur keeps only small details (the "grain").
    2. Square it, so ups and downs both count.
    3. Average over a 15 x 15 pixel window, then take the square root.
    """
    grain = ndimage.gaussian_filter(photo, 1) - ndimage.gaussian_filter(photo, 4)
    average = ndimage.uniform_filter(grain ** 2, size=15)
    average = np.clip(average, 0, None)  # tiny negative rounding errors -> 0
    return np.sqrt(average)


def make_scores(photo):
    """Compute the darkness ranks (one per blur) and the smoothness rank of a photo.

    This is the slow part, so we do it once per photo and reuse the result.
    """
    stretched = normalize(photo)
    darkness = {}
    for blur_strength in BLUR_STRENGTHS:
        blurred = ndimage.gaussian_filter(stretched, blur_strength)
        darkness[blur_strength] = to_ranks(-blurred)  # minus: darker = higher rank
    smoothness = to_ranks(-roughness(stretched))      # minus: smoother = higher rank
    return darkness, smoothness


# --- The measurement ------------------------------------------------------------


def measure_carbide_percent(scores, blur_strength, darkness_weight):
    """Mix darkness and smoothness, let Otsu split the mix, count the carbide pixels."""
    darkness, smoothness = scores
    mix = darkness_weight * darkness[blur_strength] + (1 - darkness_weight) * smoothness
    is_carbide = mix > otsu(mix)  # high mix = dark and smooth = carbide
    return is_carbide.mean() * 100


# --- Fair test ----------------------------------------------------------------


def choose_settings(training_regions, all_scores):
    """Try every (blur, weight) pair on the training regions; keep the best pair."""
    best_settings = None
    best_error = None
    for blur_strength in BLUR_STRENGTHS:
        for weight in DARKNESS_WEIGHTS:
            errors = []
            for region in training_regions:
                guess = measure_carbide_percent(all_scores[region["roi"]], blur_strength, weight)
                errors.append(abs(guess - true_carbide_percent(region["roi"])))
            if best_error is None or np.mean(errors) < best_error:
                best_settings = (blur_strength, weight)
                best_error = np.mean(errors)
    return best_settings


def main():
    view = sys.argv[1] if len(sys.argv) > 1 else "bse_low"
    regions = json.loads((DATA / "index.json").read_text())["regions"]
    samples = sorted({region["specimen"] for region in regions})

    # Make the scores for every photo once (takes a little while).
    print("Computing darkness and smoothness scores for 12 photos...")
    all_scores = {}
    for region in regions:
        all_scores[region["roi"]] = make_scores(load_photo(region["roi"], view))

    rows = []
    sample_errors = []
    for hidden_sample in samples:
        training = [r for r in regions if r["specimen"] != hidden_sample]
        testing = [r for r in regions if r["specimen"] == hidden_sample]

        blur_strength, weight = choose_settings(training, all_scores)

        errors = []
        for region in testing:
            guess = measure_carbide_percent(all_scores[region["roi"]], blur_strength, weight)
            truth = true_carbide_percent(region["roi"])
            errors.append(abs(guess - truth))
            rows.append([region["roi"], hidden_sample, blur_strength, weight,
                         round(guess, 1), round(truth, 1), round(abs(guess - truth), 1)])

        sample_errors.append(np.mean(errors))
        print(f"Hidden sample {hidden_sample}: blur {blur_strength}, "
              f"darkness weight {weight}, average error {np.mean(errors):.2f} pp")

    overall = np.mean(sample_errors)
    print(f"\n{view}: overall average error {overall:.2f} pp (bar to beat: {BAR_TO_BEAT} pp)\n")
    for row in rows:
        print(f"  {row[0]:<28} guess {row[4]:5.1f}%  true {row[5]:5.1f}%  off by {row[6]:5.1f} pp")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT / f"{view}.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["region", "hidden_sample", "blur", "darkness_weight",
                         "guess_pct", "true_pct", "error_pp"])
        writer.writerows(rows)
    print(f"\nSaved {OUTPUT / (view + '.csv')}")


if __name__ == "__main__":
    main()
