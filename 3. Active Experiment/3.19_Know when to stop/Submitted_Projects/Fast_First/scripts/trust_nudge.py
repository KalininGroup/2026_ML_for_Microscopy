"""Step 5a: the "nudge test", a first warning light for the trust rule.

Big idea: if a photo has a clear valley between dark carbide and light metal,
moving the cut-off a little barely changes the carbide %. If there is no clear
valley, a small nudge changes the % a lot, so we should be unsure.

For each fast BSE photo we:
  1. measure carbide % like step 2 (blur + Otsu cut-off),
  2. measure again with the cut-off nudged a bit lower and a bit higher,
  3. warning = how many percentage points the result moved between the two nudges.

We print the warning next to the real error, sorted by warning, so we can see
whether a high warning goes together with a big error.
The real error is only used to CHECK the warning light, never to compute it.

Credit: the starter's quality gate has the same idea as one of its three inputs
("stability" in src/reliable_sem/core.py, also +/- 0.04). Ours differs in two ways:
we blur the photo first, and we use the number directly as a warning in pp.

Run from the repository root:
    python scripts/trust_nudge.py
"""

import json
import sys

from scipy import ndimage

from reliable_sem.core import normalize, otsu

# Reuse step 2: loaders and the fair choice of blur strength.
from measure_darkness import DATA, choose_blur, load_photo, true_carbide_percent

NUDGE = 0.04  # how far we move the cut-off (photo brightness goes from 0 to 1)


def nudge_test(photo, blur_strength):
    """Return (carbide % guess, warning in pp) for one photo."""
    stretched = normalize(photo)
    blurred = ndimage.gaussian_filter(stretched, blur_strength)
    cut_off = otsu(blurred)

    guess = (blurred < cut_off).mean() * 100
    percent_if_lower = (blurred < cut_off - NUDGE).mean() * 100  # stricter: fewer pixels count
    percent_if_higher = (blurred < cut_off + NUDGE).mean() * 100  # looser: more pixels count
    warning = percent_if_higher - percent_if_lower
    return guess, warning


def main():
    view = sys.argv[1] if len(sys.argv) > 1 else "bse_low"
    regions = json.loads((DATA / "index.json").read_text())["regions"]
    samples = sorted({region["specimen"] for region in regions})

    rows = []
    for hidden_sample in samples:
        # Same fair rule as step 2: pick the blur without looking at the hidden sample.
        training = [r for r in regions if r["specimen"] != hidden_sample]
        testing = [r for r in regions if r["specimen"] == hidden_sample]
        blur_strength = choose_blur(training, view)

        for region in testing:
            guess, warning = nudge_test(load_photo(region["roi"], view), blur_strength)
            error = abs(guess - true_carbide_percent(region["roi"]))
            rows.append((region["roi"], guess, warning, error))

    # Sort so the highest warning is at the top.
    rows.sort(key=lambda row: row[2], reverse=True)

    print(f"Nudge test on {view} (cut-off moved by +/- {NUDGE})\n")
    print(f"  {'region':<28} {'guess':>6} {'warning':>8} {'real error':>11}")
    for name, guess, warning, error in rows:
        print(f"  {name:<28} {guess:5.1f}% {warning:6.1f} pp {error:8.1f} pp")


if __name__ == "__main__":
    main()
