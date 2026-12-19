"""The final results table: every method and policy in one place, for the report.

Blocks, top to bottom:
  - the bar to beat (training-mean guess),
  - the starter (fitted threshold, then Otsu) with its policies,
  - our two measurements on both scans, without decisions (steps 2 and 3),
  - our decisions (Alexander's step 9 policies): the worry order with 1, 2 or 3
    slow scans per specimen and the trust rule, each right above the random
    control that buys the same number of slow scans per held-out specimen and
    the best possible choice of that many (uses the answers: a ceiling).
Columns: slow scans, cost, MAE (all and per specimen), coverage, wrong stops with
both denominators (docs/evaluation.md point 9), IoU, and for the random control:
its range over seeds 0-19 (point 10) with the number of different outcomes, its
range over ALL possible random picks, and how many of those picks have a lower
MAE than the choice they are compared with.

Every number is read from the results folders, never typed in:
    results/public, results/public_otsu   made by scripts/run_baseline.py
    results/trust_rule_full                made by scripts/plots_trust_rule.py
                                           (= Alexander's results/trust_rule, plus IoU)
The starter's random control is shown like ours: the exact average over all
random picks. Its single benchmark seed is given in a note.

Run from the repository root:
    python scripts/plots_results_table.py

Saves figures/results_table.md (to read) and figures/results_table.csv (to paste
into a document or spreadsheet).
"""

import argparse
import csv
from pathlib import Path

import plots_common as common
from plots_random_seeds import (SEEDS, all_random_picks, best_possible_result, exact_random_result, random_seed_range,
                                seed_results)

STEP_NAMES = {
    "darkness_fast": "Darkness only (step 2) on the fast scan",
    "dark_smooth_fast": "Darkness + smoothness (step 3) on the fast scan",
    "darkness_slow": "Darkness only (step 2) on the slow scan",
    "dark_smooth_slow": "Darkness + smoothness (step 3) on the slow scan",
}
STARTERS = [("results/public", "Starter: fitted threshold"), ("results/public_otsu", "Starter: Otsu threshold")]
OURS = "results/trust_rule_full"
# Our policies in the order of cost; the choosing ones get a random and a best-possible row.
OUR_POLICIES = ["always_low", "worry_top1", "worry_top2", "trust_rule", "worry_top3", "always_high"]


def table_row(group, name, result, pixels, slow_scans, seeds=None, all_picks=None):
    """One line of the table: the numbers we show for one policy.

    seeds and all_picks are only given for a random row: the starter's random
    procedure for seeds 0-19, and every possible random pick.
    """
    return {
        "group": group,
        "name": name,
        "result": result,
        "slow_scans": slow_scans,
        "cost": result["cost_proxy"] / pixels,  # µs of beam time per pixel
        "seeds": seeds,
        "all_picks": all_picks,
    }


def starter_rows(folder, group, pixels, data_folder):
    """The starter's policies; returns (rows, training-mean result, note about the seed)."""
    summary = common.load_summary(folder)
    rows = common.load_roi_rows(folder)
    regions = common.load_regions(data_folder)
    slow = common.slow_scan_counts(rows)
    policies = summary["policies"]
    seeds = seed_results(folder, data_folder)

    lines = [
        table_row(group, "Always fast scan", policies["always_low"], pixels, slow["always_low"]),
        table_row(group, "Quality gate", policies["quality_gate"], pixels, slow["quality_gate"]),
        table_row(group, "Random, same slow scans as the gate *",
                  exact_random_result(rows, regions, "quality_gate"), pixels, slow["quality_gate"],
                  seeds, all_random_picks(rows, regions, "quality_gate")),
        table_row(group, "Always slow scan", policies["always_high"], pixels, slow["always_high"]),
    ]
    if "quality_gate_abstain" in policies:
        lines.append(table_row(group, "Quality gate + abstain", policies["quality_gate_abstain"], pixels,
                               slow["quality_gate_abstain"]))
    note = (f"{group}: the benchmark's own random run (seed {seeds['benchmark_seed']}) gives "
            f"{seeds['benchmark_error']:.2f} pp.")
    return lines, policies["training_mean"], note


def our_rows(folder, pixels, data_folder):
    """Our measurements without decisions, then our policies with their random and best-possible rows."""
    summary = common.load_summary(folder)
    rows = common.load_roi_rows(folder)
    regions = common.load_regions(data_folder)
    slow = common.slow_scan_counts(rows)
    policies = summary["policies"]

    lines = []
    if "measurement_steps" in summary:  # only in plots_trust_rule.py's folder
        group = "Ours: measurement only (no decisions)"
        for code, name in STEP_NAMES.items():
            slow_scans = 0 if code.endswith("_fast") else 12
            lines.append(table_row(group, name, summary["measurement_steps"][code], pixels, slow_scans))

    group = "Ours: decisions (fast scan: darkness only; slow scan: darkness + smoothness)"
    for code in OUR_POLICIES:
        lines.append(table_row(group, common.policy_label(code), policies[code], pixels, slow[code]))
        if code in ("always_low", "always_high"):
            continue  # nothing to choose, so no random or best-possible row
        seeds = random_seed_range(rows, regions, code)
        lines.append(table_row(group, "↳ random, same slow scans", exact_random_result(rows, regions, code),
                               pixels, slow[code], seeds, all_random_picks(rows, regions, code)))
        lines.append(table_row(group, "↳ best possible, same slow scans (uses the answers)",
                               best_possible_result(rows, regions, code), pixels, slow[code]))
    return lines


def number(value, decimals=2, scale=1):
    """A number with fixed decimals, or a dash if there is no value."""
    if value is None:
        return "–"
    return f"{value * scale:.{decimals}f}"


def cells(line, specimens):
    """The table cells of one line, in the order of the header."""
    result = line["result"]
    by_specimen = {entry["specimen"]: entry["mae_pp"] for entry in result["per_specimen"]}

    # The three random-control cells: a dash on every row that is not a random row.
    seeds = line["seeds"]
    all_picks = line["all_picks"]
    seeds_cell = "–"
    all_picks_cell = "–"
    better_cell = "–"
    if seeds:
        seeds_cell = f"{seeds['min']:.2f}–{seeds['max']:.2f} ({seeds['distinct_outcomes']})"
    if all_picks:
        all_picks_cell = f"{all_picks['min']:.2f}–{all_picks['max']:.2f}"
        better_cell = f"{all_picks['better_than_own']} of {all_picks['count']}"
    return [
        line["name"],
        number(line["slow_scans"], 0),
        number(line["cost"]),
        number(result["mae_pp"]),
        *[number(by_specimen.get(name)) for name in specimens],
        number(result["coverage"], 0, 100),
        number(result["wrong_stop_fraction_of_all"], 0, 100),
        number(result["wrong_stop_fraction_of_accepted"], 0, 100),
        number(result["iou"]),
        seeds_cell,
        all_picks_cell,
        better_cell,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("figures"))
    args = parser.parse_args()

    pixels = common.pixels_per_region(args.data)
    lines = []
    seed_notes = []
    training_mean = None
    for folder, group in STARTERS:
        folder = common.ready_results_folder(folder, args.data)  # clear message if it is missing
        starter_lines, training_mean, note = starter_rows(folder, group, pixels, args.data)
        lines += starter_lines
        seed_notes.append(note)
    lines += our_rows(common.ready_results_folder(OURS, args.data), pixels, args.data)
    lines.insert(0, table_row("Bar to beat", "Training-mean guess", training_mean, pixels, 0))

    # Check: the notes below say that the seeds range is narrower than the range of all
    # possible picks. Stop if that is not true for a random row (for example with new data).
    for line in lines:
        seeds = line["seeds"]
        all_picks = line["all_picks"]
        if not seeds or not all_picks:
            continue  # not a random row
        if seeds["min"] < all_picks["min"] - 1e-9 or seeds["max"] > all_picks["max"] + 1e-9:
            raise ValueError(f"{line['group']}, {line['name']}: a seed gives an MAE outside the range of all picks")
        if seeds["min"] <= all_picks["min"] + 1e-9 and seeds["max"] >= all_picks["max"] - 1e-9:
            raise ValueError(f"{line['group']}, {line['name']}: the seeds range is as wide as the range of all "
                             "picks, so the note 'narrower' below the table is wrong. Reword the note.")

    specimens =[entry["specimen"] for entry in training_mean["per_specimen"]]
    header = ["Policy", "Slow scans (of 12)", "Cost (µs/pixel)", "MAE (pp)",
              *[f"MAE {name}" for name in specimens], "Coverage (%)",
              "Wrong stops (% of all)", "Wrong stops (% of accepted)", "IoU",
              f"Random: seeds {SEEDS[0]}-{SEEDS[-1]}, min–max MAE (different outcomes)",
              "Random: all possible picks, min–max MAE",
              "Random picks with a lower MAE than the choice in the row above"]

    # Markdown: a bold line starts every block.
    markdown = ["# Results: all methods and policies (each specimen held out in turn)", "",
                "| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    group = None
    for line in lines:
        if line["group"] != group:
            group = line["group"]
            markdown.append(f"| **{group}** |" + " |" * (len(header) - 1))
        markdown.append("| " + " | ".join(cells(line, specimens)) + " |")
    markdown += [
        "",
        "- MAE: |measured − correct| carbide area fraction in percentage points, over the regions that got an "
        "answer; averaged within each held-out specimen, then over the 3 specimens. Lower is better.",
        "- Cost: dwell time × pixels for every scan taken (the fast scan is always taken first), divided by "
        "the pixels: µs of beam time per pixel. Fast scan 0.3 or 0.5 µs, slow scan 10 µs.",
        "- Wrong stops: answers more than 5 pp off, as a share of all regions and of the regions that got an answer.",
        "- \\* and ↳ random rows: exact average over all random picks with the same number of slow scans per "
        "held-out specimen (so wrong stops can be fractions of a region).",
        f"- Random, seeds column: the starter's random procedure (budget_matched_random) for seeds {SEEDS[0]}-"
        f"{SEEDS[-1]}, same seed in every fold. So the picks in the three specimens are tied together (with the "
        "same number of slow scans in every specimen, it is the same position in each), and the "
        f"{len(SEEDS)} seeds give only a few different outcomes (the number in brackets). Their range is "
        "narrower than what random picks can really give.",
        "- Random, all possible picks: every way to place the same number of slow scans in each held-out specimen "
        "is tried by the script (for one slow scan per specimen: 4 × 4 × 4 = 64 picks). The columns give the lowest and the "
        "highest MAE among them, and how many picks have a lower MAE than the choice in the row above "
        "(the quality gate, the worry order or the trust rule). For our rows the lowest is the 'best possible' "
        "row.",
        *[f"- {note}" for note in seed_notes],
        "- ↳ best possible rows: the same number of slow scans per held-out specimen, given to the regions where "
        "the slow scan lowers the error most. This needs the answers, so it is a ceiling, not a method.",
        "- Worry order (Alexander's step 8b): worry = max(nudge, disagree), both from the fast scan; the 1, 2 or 3 "
        "most worrying regions of each held-out specimen get the slow scan (its 4 regions are ranked together).",
        "- Trust rule (step 6): one region at a time; slow scan if nudge > N or disagree > D. N and D are picked "
        "on the two training specimens, where at most half of the regions may get the slow scan.",
        "- Our always fast / always slow rows are the measurement rows 'darkness only on the fast scan' / "
        "'darkness + smoothness on the slow scan'. Our policy rows equal Alexander's results/trust_rule "
        "(scripts/save_trust_results.py), row by row (checked by scripts/plots_trust_rule.py), plus IoU.",
        "- Our method never gives up (coverage 100%), by decision on Dec 16 (DECISIONS.md).",
        "- Only 3 specimens: differences of a few pp between rows are within the spread of random luck.",
        "- Made by scripts/plots_results_table.py from results/public, results/public_otsu and "
        "results/trust_rule_full. Do not edit by hand; rerun the script.",
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results_table.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(f"Saved {args.output / 'results_table.md'}")

    # CSV: one line per policy, with the block name in the first column.
    with (args.output / "results_table.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Block"] + header)
        for line in lines:
            writer.writerow([line["group"]] + cells(line, specimens))
    print(f"Saved {args.output / 'results_table.csv'}")


if __name__ == "__main__":
    main()
