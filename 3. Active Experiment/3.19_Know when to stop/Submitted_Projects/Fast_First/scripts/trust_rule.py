"""Step 6: the trust rule "fast first, slow if unsure", scored fairly.

The rule for one region:
  1. Measure the fast BSE photo with darkness only            (step 2).
  2. Compute two warning lights from that same fast photo:
       nudge warning:    does the % jump when the cut-off moves? (step 5a)
       disagree warning: do darkness-only and darkness+smoothness differ? (step 5c)
  3. If nudge > N  OR  disagree > D: buy the slow BSE photo and measure it
     with darkness + smoothness (step 3). Otherwise accept the fast guess.

Choosing N and D fairly: for each hidden sample, we try many (N, D) pairs on
the two TRAINING samples and keep the pair with the smallest training error
that buys slow photos for at most half of the regions (a fixed budget, like
the starter's default 0.5 upgrade fraction). Without a budget the answer would
be "always buy the slow photo", which is not a decision at all.

To check that the warning lights are smart and not just lucky, we compare with
upgrading RANDOM regions, using exactly the same number of slow photos.
For random choice we can compute the average result exactly, without dice:
each region gets the slow photo with chance k / n.

Run from the repository root:
    python scripts/trust_rule.py
"""

import json

import numpy as np

import measure_dark_smooth as dark_smooth
import measure_darkness as darkness
from measure_darkness import BAR_TO_BEAT, DATA, load_photo, true_carbide_percent
from trust_nudge import nudge_test

N_CHOICES = [5, 7.5, 10, 15, 20, 25, float("inf")]  # inf = this light never fires
D_CHOICES = [5, 10, 15, 20, 25, 30, float("inf")]
MAX_SLOW_SHARE = 0.5  # buy slow photos for at most half of the regions


# --- Step A: everything we need to know about one region -----------------------


def describe_region(region, settings, fast_scores, slow_scores):
    """Fast guess, both warnings, slow guess, and the errors, for one region."""
    name = region["roi"]
    truth = true_carbide_percent(name)
    fast_photo = load_photo(name, "bse_low")

    fast_guess, nudge = nudge_test(fast_photo, settings["fast_blur"])
    fast_b = dark_smooth.measure_carbide_percent(
        fast_scores[name], settings["fast_ds_blur"], settings["fast_ds_weight"])
    slow_guess = dark_smooth.measure_carbide_percent(
        slow_scores[name], settings["slow_blur"], settings["slow_weight"])

    return {
        "name": name,
        "fast_guess": fast_guess,
        "slow_guess": slow_guess,
        "nudge": nudge,
        "disagree": abs(fast_guess - fast_b),
        "fast_error": abs(fast_guess - truth),
        "slow_error": abs(slow_guess - truth),
    }


def choose_measurement_settings(training, fast_scores, slow_scores):
    """Steps 2 and 3: pick blur/weight settings on the training regions only."""
    fast_ds_blur, fast_ds_weight = dark_smooth.choose_settings(training, fast_scores)
    slow_blur, slow_weight = dark_smooth.choose_settings(training, slow_scores)
    return {
        "fast_blur": darkness.choose_blur(training, "bse_low"),
        "fast_ds_blur": fast_ds_blur,
        "fast_ds_weight": fast_ds_weight,
        "slow_blur": slow_blur,
        "slow_weight": slow_weight,
    }


# --- Step B: the rule ------------------------------------------------------------


def wants_slow_photo(info, n_limit, d_limit):
    """The trust rule: True means 'unsure, buy the slow photo'."""
    return info["nudge"] > n_limit or info["disagree"] > d_limit


def result_of_rule(infos, n_limit, d_limit):
    """Average error and number of slow photos when the rule is used on these regions."""
    errors = []
    slow_count = 0
    for info in infos:
        if wants_slow_photo(info, n_limit, d_limit):
            errors.append(info["slow_error"])
            slow_count += 1
        else:
            errors.append(info["fast_error"])
    return np.mean(errors), slow_count


def choose_limits(training_infos, max_slow_share=MAX_SLOW_SHARE):
    """Try every (N, D) pair on training regions; keep the best one within the budget.

    max_slow_share: the largest share of training regions allowed to get a slow photo.
    """
    max_slow = max_slow_share * len(training_infos)
    best = None  # (error, slow_count, N, D)
    for n_limit in N_CHOICES:
        for d_limit in D_CHOICES:
            error, slow_count = result_of_rule(training_infos, n_limit, d_limit)
            if slow_count > max_slow:
                continue  # over budget, not allowed
            candidate = (error, slow_count, n_limit, d_limit)
            if best is None or candidate[:2] < best[:2]:  # lower error, then fewer slow photos
                best = candidate
    return best[2], best[3]


def random_upgrade_error(infos, slow_count):
    """Average error if we bought slow_count slow photos for random regions.

    Every region has the same chance (slow_count / number of regions) of being
    picked, so the expected error is that mix of its slow and fast error.
    """
    chance = slow_count / len(infos)
    return np.mean([chance * i["slow_error"] + (1 - chance) * i["fast_error"] for i in infos])


# --- Step C: the fair test ---------------------------------------------------------


def main():
    regions = json.loads((DATA / "index.json").read_text())["regions"]
    samples = sorted({region["specimen"] for region in regions})

    print("Computing darkness and smoothness scores for 24 photos (fast + slow)...")
    fast_scores, slow_scores = {}, {}
    for region in regions:
        fast_scores[region["roi"]] = dark_smooth.make_scores(load_photo(region["roi"], "bse_low"))
        slow_scores[region["roi"]] = dark_smooth.make_scores(load_photo(region["roi"], "bse_high"))

    summary = {"rule": [], "random": [], "always_fast": [], "always_slow": []}
    total_slow = 0
    for hidden_sample in samples:
        training = [r for r in regions if r["specimen"] != hidden_sample]
        testing = [r for r in regions if r["specimen"] == hidden_sample]

        # Everything is chosen on the training samples only.
        settings = choose_measurement_settings(training, fast_scores, slow_scores)
        training_infos = [describe_region(r, settings, fast_scores, slow_scores) for r in training]
        n_limit, d_limit = choose_limits(training_infos)

        # Now use the rule on the hidden sample.
        testing_infos = [describe_region(r, settings, fast_scores, slow_scores) for r in testing]
        error, slow_count = result_of_rule(testing_infos, n_limit, d_limit)
        total_slow += slow_count

        summary["rule"].append(error)
        summary["random"].append(random_upgrade_error(testing_infos, slow_count))
        summary["always_fast"].append(np.mean([i["fast_error"] for i in testing_infos]))
        summary["always_slow"].append(np.mean([i["slow_error"] for i in testing_infos]))

        print(f"\nHidden sample {hidden_sample}: N = {n_limit}, D = {d_limit}, "
              f"slow photos bought: {slow_count} of {len(testing)}")
        for info in testing_infos:
            choice = "SLOW" if wants_slow_photo(info, n_limit, d_limit) else "fast"
            used_error = info["slow_error"] if choice == "SLOW" else info["fast_error"]
            print(f"  {info['name']:<28} nudge {info['nudge']:5.1f}  disagree {info['disagree']:5.1f}"
                  f"  -> {choice:<4}  error {used_error:5.1f} pp"
                  f"  (fast {info['fast_error']:5.1f}, slow {info['slow_error']:5.1f})")

    print(f"\nAverage error over the 3 hidden samples (bar to beat: {BAR_TO_BEAT} pp):")
    print(f"  always fast (no slow photos)      {np.mean(summary['always_fast']):6.2f} pp")
    print(f"  our trust rule ({total_slow:>2} slow photos)    {np.mean(summary['rule']):6.2f} pp")
    print(f"  random upgrade (same {total_slow:>2} photos)  {np.mean(summary['random']):6.2f} pp")
    print(f"  always slow (12 slow photos)      {np.mean(summary['always_slow']):6.2f} pp")


if __name__ == "__main__":
    main()
