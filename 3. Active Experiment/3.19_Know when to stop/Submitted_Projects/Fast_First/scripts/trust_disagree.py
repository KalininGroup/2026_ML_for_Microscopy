"""Step 5c: the "two methods disagree" warning light.

Big idea: measure the SAME fast photo in two different ways:
  method A = darkness only        (step 2)
  method B = darkness + smoothness (step 3)
If both agree, we trust the guess more. If they give very different answers,
at least one of them is fooled, so we should be unsure.
It costs nothing extra: no new photo is needed.

We print the warning (the difference between A and B) next to the real error of
method A (our fast first guess), sorted by warning.
The real error is only used to CHECK the warning light, never to compute it.

Run from the repository root:
    python scripts/trust_disagree.py
"""

import json
import sys

# Reuse step 2 and step 3. We import the two files as modules, so we can say
# darkness.something and dark_smooth.something and never mix them up.
import measure_dark_smooth as dark_smooth
import measure_darkness as darkness
from measure_darkness import DATA, load_photo, true_carbide_percent


def main():
    view = sys.argv[1] if len(sys.argv) > 1 else "bse_low"
    regions = json.loads((DATA / "index.json").read_text())["regions"]
    samples = sorted({region["specimen"] for region in regions})

    # Method B needs its scores computed once per photo (the slow part).
    print("Computing darkness and smoothness scores for 12 photos...")
    scores = {}
    for region in regions:
        scores[region["roi"]] = dark_smooth.make_scores(load_photo(region["roi"], view))

    rows = []
    for hidden_sample in samples:
        training = [r for r in regions if r["specimen"] != hidden_sample]
        testing = [r for r in regions if r["specimen"] == hidden_sample]

        # Pick each method's settings fairly, without the hidden sample.
        blur_a = darkness.choose_blur(training, view)
        blur_b, weight_b = dark_smooth.choose_settings(training, scores)

        for region in testing:
            photo = load_photo(region["roi"], view)
            guess_a = darkness.measure_carbide_percent(photo, blur_a)
            guess_b = dark_smooth.measure_carbide_percent(scores[region["roi"]], blur_b, weight_b)

            warning = abs(guess_a - guess_b)  # how much the two methods disagree
            error_a = abs(guess_a - true_carbide_percent(region["roi"]))
            rows.append((region["roi"], guess_a, guess_b, warning, error_a))

    # Highest warning at the top.
    rows.sort(key=lambda row: row[3], reverse=True)

    print(f"\nTwo methods on {view}: A = darkness only, B = darkness + smoothness\n")
    print(f"  {'region':<28} {'A':>6} {'B':>6} {'warning':>9} {'real error of A':>16}")
    for name, guess_a, guess_b, warning, error_a in rows:
        print(f"  {name:<28} {guess_a:5.1f}% {guess_b:5.1f}% {warning:6.1f} pp {error_a:10.1f} pp")


if __name__ == "__main__":
    main()
