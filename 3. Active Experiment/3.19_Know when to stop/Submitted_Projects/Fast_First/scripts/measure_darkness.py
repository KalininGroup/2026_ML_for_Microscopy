"""Step 2: measure carbide with "darkness only" and test it fairly.

The idea in one line: blur the photo, let Otsu pick a cut-off for THIS photo,
and call every pixel darker than the cut-off carbide.

Run from the repository root:
    python scripts/measure_darkness.py             # fast BSE photos (default)
    python scripts/measure_darkness.py bse_high    # slow BSE photos

The result table is saved in results/darkness/<view>.csv
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

# The starter already has these two helpers, so we reuse them:
#   normalize(photo): stretch brightness so the photo goes from 0 to 1
#   otsu(photo):      find the gray value that best splits the photo into dark and light
from reliable_sem.core import normalize, otsu

DATA = Path("data/processed")
OUTPUT = Path("results/darkness")
BLUR_STRENGTHS = [1, 2, 4, 8]  # how many pixels wide the blur is (roughly)
BAR_TO_BEAT = 14.26  # error of "always guess the training average", in pp


# --- Loading data ----------------------------------------------------------


def load_photo(region_name, view):
    """Load one photo as a grid of gray values."""
    return np.load(DATA / "images" / f"{region_name}__{view}.npy")


def true_carbide_percent(region_name):
    """Load the answer mask and return its carbide percentage."""
    mask = np.load(DATA / "labels" / f"{region_name}.npy").astype(bool)
    return mask.mean() * 100  # mean of True/False = share of True pixels


# --- The measurement --------------------------------------------------------


def measure_carbide_percent(photo, blur_strength):
    """Blur, let Otsu choose the cut-off, count the darker pixels."""
    stretched = normalize(photo)  # brightness from 0 (darkest) to 1 (brightest)
    blurred = ndimage.gaussian_filter(stretched, blur_strength)  # removes speckle
    cut_off = otsu(blurred)  # chosen for this photo only
    is_carbide = blurred < cut_off  # True where darker than the cut-off
    return is_carbide.mean() * 100


# --- Fair test ---------------------------------------------------------------


def average_error(regions, view, blur_strength):
    """Average error (in pp) of one blur strength over a list of regions."""
    errors = []
    for region in regions:
        guess = measure_carbide_percent(load_photo(region["roi"], view), blur_strength)
        errors.append(abs(guess - true_carbide_percent(region["roi"])))
    return np.mean(errors)


def choose_blur(training_regions, view):
    """Try every blur strength on the training regions and keep the best one."""
    best_blur = None
    best_error = None
    for blur_strength in BLUR_STRENGTHS:
        error = average_error(training_regions, view, blur_strength)
        if best_error is None or error < best_error:
            best_blur = blur_strength
            best_error = error
    return best_blur


def main():
    # Which photo type to use: the first word after the script name, or fast BSE.
    view = sys.argv[1] if len(sys.argv) > 1 else "bse_low"

    regions = json.loads((DATA / "index.json").read_text())["regions"]
    samples = sorted({region["specimen"] for region in regions})

    rows = []
    sample_errors = []
    for hidden_sample in samples:
        # Split: two samples to choose the blur, the hidden one to test on.
        training = [r for r in regions if r["specimen"] != hidden_sample]
        testing = [r for r in regions if r["specimen"] == hidden_sample]

        blur_strength = choose_blur(training, view)

        errors = []
        for region in testing:
            guess = measure_carbide_percent(load_photo(region["roi"], view), blur_strength)
            truth = true_carbide_percent(region["roi"])
            error = abs(guess - truth)
            errors.append(error)
            rows.append([region["roi"], hidden_sample, blur_strength,
                         round(guess, 1), round(truth, 1), round(error, 1)])

        sample_errors.append(np.mean(errors))
        print(f"Hidden sample {hidden_sample}: blur {blur_strength}, "
              f"average error {np.mean(errors):.2f} pp")

    overall = np.mean(sample_errors)  # average of the 3 sample averages
    print(f"\n{view}: overall average error {overall:.2f} pp (bar to beat: {BAR_TO_BEAT} pp)\n")

    # Print and save the per-region table.
    header = ["region", "hidden_sample", "blur", "guess_pct", "true_pct", "error_pp"]
    for row in rows:
        print(f"  {row[0]:<28} guess {row[3]:5.1f}%  true {row[4]:5.1f}%  off by {row[5]:5.1f} pp")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT / f"{view}.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"\nSaved {OUTPUT / (view + '.csv')}")


if __name__ == "__main__":
    main()
