"""Step 7a: warning lights AFTER the slow photo (for "give up").

Big idea: once we have the slow BSE photo, there is no better photo to buy.
If the measurement still looks doubtful, the honest answer is to give up
(abstain) instead of reporting a number. So we need a warning light for the
slow measurement. We look at two candidates:

  slow disagree:  darkness only vs darkness + smoothness, both on the SLOW photo
  fast-slow jump: how far the slow answer is from the fast first guess

We print both next to the real error of the slow answer, sorted by the first.
The real error is only used to CHECK the lights, never to compute them.

Run from the repository root:
    python scripts/trust_after_slow.py
"""

import json

import measure_dark_smooth as dark_smooth
import measure_darkness as darkness
from measure_darkness import DATA, load_photo, true_carbide_percent


def main():
    regions = json.loads((DATA / "index.json").read_text())["regions"]
    samples = sorted({region["specimen"] for region in regions})

    print("Computing darkness and smoothness scores for 12 slow photos...")
    slow_scores = {}
    for region in regions:
        slow_scores[region["roi"]] = dark_smooth.make_scores(load_photo(region["roi"], "bse_high"))

    rows = []
    for hidden_sample in samples:
        training = [r for r in regions if r["specimen"] != hidden_sample]
        testing = [r for r in regions if r["specimen"] == hidden_sample]

        # All settings picked on the training samples only.
        fast_blur = darkness.choose_blur(training, "bse_low")
        slow_dark_blur = darkness.choose_blur(training, "bse_high")
        slow_blur, slow_weight = dark_smooth.choose_settings(training, slow_scores)

        for region in testing:
            name = region["roi"]
            fast_guess = darkness.measure_carbide_percent(load_photo(name, "bse_low"), fast_blur)
            slow_dark_only = darkness.measure_carbide_percent(load_photo(name, "bse_high"), slow_dark_blur)
            slow_guess = dark_smooth.measure_carbide_percent(slow_scores[name], slow_blur, slow_weight)

            slow_disagree = abs(slow_guess - slow_dark_only)
            fast_slow_jump = abs(slow_guess - fast_guess)
            slow_error = abs(slow_guess - true_carbide_percent(name))
            rows.append((name, slow_guess, slow_disagree, fast_slow_jump, slow_error))

    rows.sort(key=lambda row: row[2], reverse=True)  # highest slow disagreement first

    print("\nAfter the slow photo (slow answer = darkness + smoothness)\n")
    print(f"  {'region':<28} {'slow':>6} {'slow disagree':>14} {'fast-slow jump':>15} {'real error':>11}")
    for name, slow_guess, slow_disagree, jump, error in rows:
        print(f"  {name:<28} {slow_guess:5.1f}% {slow_disagree:10.1f} pp {jump:11.1f} pp {error:8.1f} pp")


if __name__ == "__main__":
    main()
