"""Our method's results with masks and per-region details, for the figures.

Why this script exists
----------------------
Alexander's scripts/save_trust_results.py (step 9) saves our method in the
starter's format: one row per region and policy (roi_results.csv) and the
averages (summary.json). It saves no masks, so IoU is empty, and it does not
save why a region got the slow photo. This script runs the very same policies
with Alexander's own functions (imported, not copied or changed) and adds:
  - IoU for every row: the masks are rebuilt and must give exactly his carbide %,
  - decisions.csv: for every region the two warning lights, the worry score,
    the trust rule's limits N and D, what every policy chose, and the settings,
  - the measurement steps without decisions (steps 2 and 3 on both scans),
    for the results table.

The policies (the same names as in save_trust_results.py):
  always_low    fast photo only, darkness only (step 2)
  always_high   fast + slow photo, darkness + smoothness on the slow photo (step 3)
  trust_rule    step 6, one region at a time: buy the slow photo if nudge > N or
                disagree > D. N and D are picked on the two training specimens,
                where at most half of the regions may get the slow photo.
  worry_topK    step 8b: the slow photo for the K regions of each specimen with the
                biggest worry score = max(nudge, disagree); K = 1, 2, 3.
The warning lights come from the fast photo only.

Checks (the script stops if one fails):
  - every rebuilt mask gives exactly the carbide % of Alexander's functions,
  - the trust rule's averages equal trust_rule.py's own result_of_rule(),
  - the random and best-possible comparators equal his random_upgrade_error()
    and best_possible(), specimen by specimen,
  - every row equals Alexander's results/trust_rule/roi_results.csv, and the
    curve equals his results/trust_rule/budget_curve.csv (rounded to 0.01).
    These need his two scripts to have run first. If a file is missing, the
    script says so and skips only that check.

Run from the repository root (each takes about 2 minutes):
    python scripts/trust_budget_curve.py      (Alexander, step 8b)
    python scripts/save_trust_results.py      (Alexander, step 9)
    python scripts/plots_trust_rule.py

Saves in results/trust_rule_full/ (results are not in git):
    roi_results.csv   Alexander's rows, plus IoU
    summary.json      averages by the starter's summarize(), plus the measurement steps
    decisions.csv     one row per region: warning lights, limits, choices, errors, settings
and figures/trust_rule_decisions.md (in git): the same as a readable table.
"""

import csv
import json
from pathlib import Path

import numpy as np
from reliable_sem.benchmark import summarize
from reliable_sem.core import iou, normalize, otsu
from scipy import ndimage

# Alexander's step 2, 3, 6 and 8b code: used, never changed.
import measure_dark_smooth as dark_smooth
import measure_darkness as darkness
import trust_budget_curve
import trust_rule
from measure_darkness import BAR_TO_BEAT, DATA, load_photo
from plots_convert import COLUMNS, beam_cost
from plots_random_seeds import SEEDS, best_possible_result, exact_random_result, random_seed_range

TOLERANCE_PP = 5.0  # an answer more than 5 pp off counts as a "wrong stop" (starter's setting)
WORRY_COUNTS = [1, 2, 3]  # slow photos per specimen for worry_topK (save_trust_results.py)
DECISION_POLICIES = ["trust_rule"] + [f"worry_top{k}" for k in WORRY_COUNTS]
ALEXANDER_FOLDER = Path("results/trust_rule")  # his step 8b and step 9 output
OUTPUT_FOLDER = Path("results/trust_rule_full")
TABLE_FILE = Path("figures/trust_rule_decisions.md")


# --- Step A: masks, so we can also report IoU (did we find the right pixels?) ------


def darkness_mask(photo, blur):
    """Step 2's carbide mask, made exactly like nudge_test() and measure_darkness make their guess."""
    blurred = ndimage.gaussian_filter(normalize(photo), blur)
    return blurred < otsu(blurred)


def dark_smooth_mask(scores, blur, weight):
    """Step 3's carbide mask, made exactly like measure_dark_smooth.measure_carbide_percent()."""
    darkness_scores, smoothness = scores
    mix = weight * darkness_scores[blur] + (1 - weight) * smoothness
    return mix > otsu(mix)


def checked_iou(mask, guess, truth, label):
    """IoU of a rebuilt mask, after checking it gives exactly the carbide % of Alexander's code."""
    if not np.isclose(mask.mean() * 100, guess, rtol=0, atol=1e-9):
        raise ValueError(f"{label}: rebuilt mask gives {mask.mean() * 100:.4f}%, "
                         f"Alexander's code {guess:.4f}%. Do not use these results.")
    return iou(mask, truth)


def load_truth(name):
    """The correct answer mask of one region (used only for scoring)."""
    return np.load(DATA / "labels" / f"{name}.npy").astype(bool)


def add_iou(info, settings, slow_scores):
    """Rebuild the fast and slow masks of one region and add their IoU to its info."""
    name = info["name"]
    truth = load_truth(name)
    fast = darkness_mask(load_photo(name, "bse_low"), settings["fast_blur"])
    slow = dark_smooth_mask(slow_scores[name], settings["slow_blur"], settings["slow_weight"])
    info["true_pct"] = truth.mean() * 100
    info["fast_iou"] = checked_iou(fast, info["fast_guess"], truth, f"{name} fast")
    info["slow_iou"] = checked_iou(slow, info["slow_guess"], truth, f"{name} slow")


# --- Step B: rows in the starter's format -------------------------------------------


def make_row(region, info, policy, bought_slow):
    """One roi_results.csv row (the starter's columns), like save_trust_results.py, plus IoU."""
    if bought_slow:
        guess, error, mask_iou = info["slow_guess"], info["slow_error"], info["slow_iou"]
        views = ["bse_low", "bse_high"]  # the fast photo was taken first, so it is paid for too
    else:
        guess, error, mask_iou = info["fast_guess"], info["fast_error"], info["fast_iou"]
        views = ["bse_low"]
    return {
        "held_out_specimen": region["specimen"],  # every region is tested with its own specimen hidden
        "specimen": region["specimen"],
        "roi": region["roi"],
        "policy": policy,
        "prediction_fraction": float(guess) / 100,
        "reference_fraction": float(info["true_pct"]) / 100,
        "error_pp": float(error),
        "iou": float(mask_iou),
        "accepted": True,  # we decided not to give up (DECISIONS.md, Dec 16)
        "cost_proxy": beam_cost(region, views),
        "requested": ";".join(views),
        "low_risk_score_pp": float(trust_budget_curve.worry_score(info)),  # as in save_trust_results.py
    }


# --- Step C: comparators, checked against Alexander's functions -----------------------


def comparators(rows, regions, folds):
    """For every decision policy: random (exact average + seeds 0-19) and best possible.

    Made from the rows by plots_random_seeds.py (the figures use the same functions),
    then checked against Alexander's random_upgrade_error() and best_possible().
    """
    result = {}
    for policy in DECISION_POLICIES:
        random_result = exact_random_result(rows, regions, policy, TOLERANCE_PP)
        best = best_possible_result(rows, regions, policy, TOLERANCE_PP)
        for fold, random_entry, best_entry in zip(folds, random_result["per_specimen"], best["per_specimen"]):
            slow_count = sum(fold["bought"][policy])
            alexander_random = trust_rule.random_upgrade_error(fold["infos"], slow_count)
            best_names = trust_budget_curve.best_possible(fold["infos"], slow_count)
            alexander_best = trust_budget_curve.error_when_upgrading(fold["infos"], best_names)
            if fold["specimen"] != random_entry["specimen"] or fold["specimen"] != best_entry["specimen"]:
                raise ValueError("Specimens are in a different order")
            if not np.isclose(random_entry["mae_pp"], alexander_random, rtol=0, atol=1e-9):
                raise ValueError(f"{policy}, {fold['specimen']}: random differs from trust_rule.py")
            if not np.isclose(best_entry["mae_pp"], alexander_best, rtol=0, atol=1e-9):
                raise ValueError(f"{policy}, {fold['specimen']}: best possible differs from trust_budget_curve.py")
        result[policy] = {"random": random_result, "seeds": random_seed_range(rows, regions, policy),
                          "best": best}
    return result


def check_against_alexander(rows, policies, compared, n_regions_per_specimen):
    """Compare with Alexander's saved files (step 9 rows, step 8b curve). Returns what was checked."""
    checked = []
    rows_file = ALEXANDER_FOLDER / "roi_results.csv"
    if rows_file.exists():
        with rows_file.open(newline="") as file:
            his = {(row["policy"], row["roi"]): row for row in csv.DictReader(file)}
        mine = {(row["policy"], row["roi"]): row for row in rows}
        if set(his) != set(mine):
            raise ValueError(f"{rows_file} has other policies or regions than this script")
        for key, row in mine.items():
            other = his[key]
            same = (np.isclose(row["error_pp"], float(other["error_pp"]), rtol=0, atol=1e-9)
                    and np.isclose(row["prediction_fraction"], float(other["prediction_fraction"]), rtol=0, atol=1e-12)
                    and np.isclose(row["reference_fraction"], float(other["reference_fraction"]), rtol=0, atol=1e-12)
                    and np.isclose(row["cost_proxy"], float(other["cost_proxy"]), rtol=1e-12, atol=1e-6)
                    and np.isclose(row["low_risk_score_pp"], float(other["low_risk_score_pp"]), rtol=0, atol=1e-9)
                    and row["requested"] == other["requested"])
            if not same:
                raise ValueError(f"{key}: differs from {rows_file}. Rerun Alexander's save_trust_results.py; "
                                 "if it still differs, do not use these figures.")
        checked.append(f"every row equals {rows_file.as_posix()} (Alexander, step 9)")
    else:
        print(f"Warning: {rows_file} not found, rows NOT checked. Run python scripts/save_trust_results.py first.")

    curve_file = ALEXANDER_FOLDER / "budget_curve.csv"
    if curve_file.exists():
        with curve_file.open(newline="") as file:
            curve = list(csv.DictReader(file))
        n_specimens = len(policies["always_low"]["per_specimen"])
        for line in curve:
            per_specimen = int(line["slow_photos"]) // n_specimens
            if per_specimen == 0:
                ours = random_mae = best_mae = policies["always_low"]["mae_pp"]
            elif per_specimen == n_regions_per_specimen:
                ours = random_mae = best_mae = policies["always_high"]["mae_pp"]
            else:
                policy = f"worry_top{per_specimen}"
                ours = policies[policy]["mae_pp"]
                random_mae = compared[policy]["random"]["mae_pp"]
                best_mae = compared[policy]["best"]["mae_pp"]
            for mine_value, column in ((ours, "worry_order_mae_pp"), (random_mae, "random_mae_pp"),
                                       (best_mae, "perfect_mae_pp")):
                if abs(mine_value - float(line[column])) > 0.005 + 1e-9:
                    raise ValueError(f"{curve_file}, {line['slow_photos']} slow photos, {column}: "
                                     f"{line[column]} there, {mine_value:.4f} here")
        checked.append(f"worry order, random and best possible equal {curve_file.as_posix()} "
                       "(Alexander, step 8b; rounded to 0.01)")
    else:
        print(f"Warning: {curve_file} not found, curve NOT checked. Run python scripts/trust_budget_curve.py first.")
    return checked


# --- Step D: saving ----------------------------------------------------------------------


def write_csv(path, rows, columns):
    """Write a list of dictionaries as a CSV file."""
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def limit_text(limit):
    """Show a limit; 'never' means this warning light is switched off."""
    return "never" if limit == float("inf") else f"{limit:g}"


POLICY_TITLES = {
    "always_low": "Always fast",
    "worry_top1": "Worry order, 1 per specimen",
    "worry_top2": "Worry order, 2 per specimen",
    "worry_top3": "Worry order, 3 per specimen",
    "trust_rule": "Trust rule (one region at a time)",
    "always_high": "Always slow",
}


def write_decisions_table(folds, policies, compared, slow_counts, path):
    """A readable Markdown table: what every policy decided for every region."""
    lines = [
        "# Our method: decisions per region",
        "",
        "Alexander's policies (scripts/save_trust_results.py, step 9), run with his own functions by",
        "scripts/plots_trust_rule.py. Every number is from a held-out specimen; all settings, N and D",
        "were picked on the other two specimens. The warning lights come from the fast photo only.",
        "",
        "- Trust rule (step 6): one region at a time; buy the slow photo if nudge > N or disagree > D.",
        "- Worry order (step 8b): worry = max(nudge, disagree); the K most worrying regions of each",
        "  specimen get the slow photo (the 4 regions of a specimen are ranked together).",
        "",
        "Fast = darkness only on the fast BSE photo (step 2). Slow = darkness + smoothness on the slow",
        "BSE photo (step 3). Errors in pp; a decision cell shows the error of the answer that policy kept.",
        "",
        "| Region | Nudge | Disagree | Worry (rank) | Fast error | Slow error | Trust rule | Worry 1 | Worry 2 | Worry 3 |",
        "|---|---:|---:|---:|---:|---:|---|---|---|---|",
    ]
    for fold in folds:
        for position, info in enumerate(fold["infos"]):
            cells = [info["name"], f"{info['nudge']:.1f}", f"{info['disagree']:.1f}",
                     f"{trust_budget_curve.worry_score(info):.1f} ({fold['ranks'][position]})",
                     f"{info['fast_error']:.1f}", f"{info['slow_error']:.1f}"]
            for policy in DECISION_POLICIES:
                if fold["bought"][policy][position]:
                    cells.append(f"**slow** ({info['slow_error']:.1f})")
                else:
                    cells.append(f"fast ({info['fast_error']:.1f})")
            lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "Trust rule limits, picked on the two training specimens (at most half of their regions "
              "may get the slow photo):", "",
              "| Held-out specimen | N (nudge) | D (disagree) | Slow photos |", "|---|---:|---:|---:|"]
    for fold in folds:
        n_limit, d_limit = fold["limits"]
        lines.append(f"| {fold['specimen']} | {limit_text(n_limit)} | {limit_text(d_limit)} | "
                     f"{sum(fold['bought']['trust_rule'])} of {len(fold['infos'])} |")

    lines += ["", "Averages (MAE in pp, per specimen then over the 3 specimens; every region accepted):", "",
              f"| Policy | Slow photos | MAE | Random, same photos: exact average | Random: seeds {SEEDS[0]}-"
              f"{SEEDS[-1]} (min-max) | Best possible (uses the answers) |",
              "|---|---:|---:|---:|---:|---:|"]
    order = ["always_low", "worry_top1", "worry_top2", "trust_rule", "worry_top3", "always_high"]
    for policy in order:
        cells = [POLICY_TITLES[policy], f"{slow_counts[policy]} of 12", f"{policies[policy]['mae_pp']:.2f}"]
        if policy in compared:
            comparison = compared[policy]
            cells += [f"{comparison['random']['mae_pp']:.2f}",
                      f"{comparison['seeds']['min']:.2f}-{comparison['seeds']['max']:.2f}",
                      f"{comparison['best']['mae_pp']:.2f}"]
        else:
            cells += ["–", "–", "–"]  # nothing to choose: no random or best possible choice
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Bar to beat (training-mean guess): {BAR_TO_BEAT} pp.",
        "Made by scripts/plots_trust_rule.py. Do not edit by hand; rerun the script.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {path}")


# --- Step E: everything together -------------------------------------------------------


def main():
    regions = json.loads((DATA / "index.json").read_text())["regions"]
    samples = sorted({region["specimen"] for region in regions})

    print("Computing darkness and smoothness scores for 24 photos (fast + slow), about 2 minutes...")
    fast_scores, slow_scores = {}, {}
    for region in regions:
        fast_scores[region["roi"]] = dark_smooth.make_scores(load_photo(region["roi"], "bse_low"))
        slow_scores[region["roi"]] = dark_smooth.make_scores(load_photo(region["roi"], "bse_high"))

    rows = []  # roi_results.csv
    step_rows = []  # each measurement on each scan, without decisions (for the results table)
    decision_rows = []  # decisions.csv
    folds = []  # per held-out specimen: regions, infos, choices, limits
    rule_errors = []  # trust_rule.py's own result, for the check below

    for hidden_sample in samples:
        training = [r for r in regions if r["specimen"] != hidden_sample]
        testing = [r for r in regions if r["specimen"] == hidden_sample]

        # Everything is chosen on the training samples only (Alexander's functions, as in step 9).
        settings = trust_rule.choose_measurement_settings(training, fast_scores, slow_scores)
        training_infos = [trust_rule.describe_region(r, settings, fast_scores, slow_scores) for r in training]
        n_limit, d_limit = trust_rule.choose_limits(training_infos)  # his main setting: at most half
        infos = [trust_rule.describe_region(r, settings, fast_scores, slow_scores) for r in testing]
        for info in infos:
            add_iou(info, settings, slow_scores)

        # What every policy buys (True = slow photo), in index.json order.
        most_worrying_first = trust_budget_curve.most_worrying(infos, len(infos))
        top = {k: trust_budget_curve.most_worrying(infos, k) for k in WORRY_COUNTS}
        bought = {"trust_rule": [bool(trust_rule.wants_slow_photo(info, n_limit, d_limit)) for info in infos]}
        for k in WORRY_COUNTS:
            bought[f"worry_top{k}"] = [info["name"] in top[k] for info in infos]
        fold = {"specimen": hidden_sample, "regions": testing, "infos": infos, "bought": bought,
                "limits": (n_limit, d_limit), "ranks": [most_worrying_first.index(i["name"]) + 1 for i in infos]}
        folds.append(fold)
        rule_errors.append(trust_rule.result_of_rule(infos, n_limit, d_limit)[0])

        # For the results table: both measurements on both scans (steps 2 and 3), no decisions.
        # The policies use darkness only on the fast scan and darkness + smoothness on the slow scan;
        # these rows show the other two pairings too. Settings again picked on training only.
        slow_darkness_blur = darkness.choose_blur(training, "bse_high")
        for region, info in zip(testing, infos):
            name = region["roi"]
            truth = load_truth(name)
            step3_fast = dark_smooth.measure_carbide_percent(
                fast_scores[name], settings["fast_ds_blur"], settings["fast_ds_weight"])
            step3_fast_iou = checked_iou(
                dark_smooth_mask(fast_scores[name], settings["fast_ds_blur"], settings["fast_ds_weight"]),
                step3_fast, truth, f"{name} step 3 on the fast scan")
            # Check: the disagree light is exactly |step 2 - step 3| on the fast scan (trust_rule.py).
            if not np.isclose(abs(info["fast_guess"] - step3_fast), info["disagree"], rtol=0, atol=1e-9):
                raise ValueError(f"{name}: disagree light differs from |step 2 - step 3| on the fast scan")
            info["fast_ds_guess"] = step3_fast
            slow_photo = load_photo(name, "bse_high")
            step2_slow = darkness.measure_carbide_percent(slow_photo, slow_darkness_blur)
            step2_slow_iou = checked_iou(darkness_mask(slow_photo, slow_darkness_blur), step2_slow, truth,
                                         f"{name} step 2 on the slow scan")
            for step, guess, mask_iou, views in (
                    ("darkness_fast", info["fast_guess"], info["fast_iou"], ["bse_low"]),
                    ("dark_smooth_fast", step3_fast, step3_fast_iou, ["bse_low"]),
                    ("darkness_slow", step2_slow, step2_slow_iou, ["bse_low", "bse_high"]),
                    ("dark_smooth_slow", info["slow_guess"], info["slow_iou"], ["bse_low", "bse_high"])):
                step_rows.append({"specimen": region["specimen"], "policy": step, "accepted": True,
                                  "error_pp": abs(guess - info["true_pct"]), "iou": mask_iou,
                                  "cost_proxy": beam_cost(region, views)})

        for position, (region, info) in enumerate(zip(testing, infos)):
            rows.append(make_row(region, info, "always_low", bought_slow=False))
            rows.append(make_row(region, info, "always_high", bought_slow=True))
            for policy in DECISION_POLICIES:
                rows.append(make_row(region, info, policy, bought[policy][position]))
            decision_rows.append({
                "region": info["name"],
                "hidden_sample": hidden_sample,
                "nudge_pp": info["nudge"],
                "disagree_pp": info["disagree"],
                "worry_pp": trust_budget_curve.worry_score(info),
                "worry_rank": fold["ranks"][position],  # 1 = most worrying region of its specimen
                "n_limit": n_limit,  # the trust rule's limits for this held-out specimen
                "d_limit": d_limit,
                **{f"choice_{policy}": "slow" if bought[policy][position] else "fast"
                   for policy in DECISION_POLICIES},
                "fast_guess_pct": info["fast_guess"],
                "fast_ds_guess_pct": info["fast_ds_guess"],  # step 3 on the fast scan (disagree light)
                "slow_guess_pct": info["slow_guess"],
                "true_pct": info["true_pct"],
                "fast_error_pp": info["fast_error"],
                "slow_error_pp": info["slow_error"],
                "fast_iou": info["fast_iou"],
                "slow_iou": info["slow_iou"],
                # The settings picked on the training specimens, so the masks can be rebuilt.
                "fast_blur": settings["fast_blur"],
                "fast_ds_blur": settings["fast_ds_blur"],
                "fast_ds_weight": settings["fast_ds_weight"],
                "slow_blur": settings["slow_blur"],
                "slow_weight": settings["slow_weight"],
            })

    # Averages of the policies, made by the starter's own function.
    policies = summarize(rows, TOLERANCE_PP)
    if not np.isclose(policies["trust_rule"]["mae_pp"], np.mean(rule_errors), rtol=0, atol=1e-9):
        raise ValueError("summarize() and trust_rule.py disagree about the trust rule")

    slow_counts = {policy: sum("bse_high" in row["requested"] for row in rows if row["policy"] == policy)
                   for policy in policies}
    compared = comparators(rows, regions, folds)
    checked = check_against_alexander(rows, policies, compared, len(folds[0]["infos"]))

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT_FOLDER / "roi_results.csv", rows, COLUMNS)
    write_csv(OUTPUT_FOLDER / "decisions.csv", decision_rows, list(decision_rows[0]))
    summary = {
        "method": "dark_smooth_trust",  # the same method as Alexander's results/trust_rule
        "tolerance_pp": TOLERANCE_PP,
        "seed": None,  # no random choices; the figures compute the random control from the rows
        "cost_units": "dwell_microseconds_times_registered_crop_pixels; not actual time or dose",
        "made_by": "scripts/plots_trust_rule.py: Alexander's save_trust_results.py policies, plus IoU",
        "checked_against": checked,
        "policies": policies,
        # Measurement only (no decisions): step 2 = darkness only, step 3 = darkness + smoothness.
        "measurement_steps": summarize(step_rows, TOLERANCE_PP),
        "notes": [
            "trust_rule decides one region at a time; worry_topK ranks the 4 regions of a specimen together.",
            "Every region is accepted (no give-up rule, DECISIONS.md Dec 16), so coverage is 1.0.",
            "Only 3 specimens: every number here is shaky.",
        ],
    }
    (OUTPUT_FOLDER / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Saved {OUTPUT_FOLDER}/roi_results.csv, decisions.csv and summary.json")
    write_decisions_table(folds, policies, compared, slow_counts, TABLE_FILE)

    # Short report on screen.
    print(f"\nAverage error over the 3 hidden samples (bar to beat: {BAR_TO_BEAT} pp):")
    for policy in ["always_low", "worry_top1", "worry_top2", "trust_rule", "worry_top3", "always_high"]:
        text = f"  {POLICY_TITLES[policy]:<34} {policies[policy]['mae_pp']:6.2f} pp ({slow_counts[policy]:>2} slow)"
        if policy in compared:
            comparison = compared[policy]
            text += (f"  random {comparison['random']['mae_pp']:.2f} (seeds {comparison['seeds']['min']:.2f}-"
                     f"{comparison['seeds']['max']:.2f}), best possible {comparison['best']['mae_pp']:.2f}")
        print(text)
    print("Checked: " + ("; ".join(checked) if checked else "NOT against Alexander's files (see warnings)"))


if __name__ == "__main__":
    main()
