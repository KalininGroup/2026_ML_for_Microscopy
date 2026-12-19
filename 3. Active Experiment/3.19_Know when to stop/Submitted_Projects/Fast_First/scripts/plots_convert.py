"""Translate a measure_*.py results folder into the starter's result format.

Alexander's measurement scripts (scripts/measure_darkness.py and
scripts/measure_dark_smooth.py) save one small table per photo type:
    results/dark_smooth/bse_low.csv    (measured on the fast BSE photo)
    results/dark_smooth/bse_high.csv   (measured on the slow BSE photo)
Our plot scripts read the starter's format instead (roi_results.csv + summary.json).
This script translates one into the other, so the plots work on Alexander's
results without changing his scripts.

Two policies come out, the same two the starter calls:
    always_low:  measure on the fast photo. Cost: the fast photo only.
    always_high: also take the slow photo and measure on that. Cost: fast + slow
                 photo, because the starter charges both (docs/evaluation.md point 6).
There is no trust rule yet, so every region counts as accepted.

The averages are made by the starter's own summarize() function (used, not changed),
so they are computed exactly like the starter's numbers.

You normally do not run this yourself: plots_tradeoff.py and plots_regions.py call it
when you give them a measure_*.py folder. To run it by hand, from the repository root:
    python scripts/plots_convert.py results/dark_smooth

Saves <folder>/starter_format/roi_results.csv and summary.json.
"""

import csv
import json
import sys
from pathlib import Path

from reliable_sem.benchmark import summarize

TOLERANCE_PP = 5.0  # same error tolerance as the starter
VIEWS_AND_POLICIES = [("bse_low", "always_low"), ("bse_high", "always_high")]
COLUMNS = [
    "held_out_specimen", "specimen", "roi", "policy", "prediction_fraction",
    "reference_fraction", "error_pp", "iou", "accepted", "cost_proxy",
    "requested", "low_risk_score_pp",
]


def is_measurement_folder(folder):
    """True if the folder looks like the output of a measure_*.py script."""
    return (Path(folder) / "bse_low.csv").exists()


def read_measurement_table(path):
    """Read one measure_*.py table into {region name: row}."""
    if not path.exists():
        view = path.stem
        raise FileNotFoundError(
            f"{path} is missing. Make it with the measurement script, e.g. "
            f"python scripts/measure_dark_smooth.py {view}"
        )
    table = {}
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            table[row["region"]] = row
    return table


def beam_cost(region, views):
    """Cost proxy of taking these photos: dwell in µs x number of pixels, summed."""
    height, width = region["crop_yxhw"][-2:]
    total = 0.0
    for view in views:
        total += region["views"][view]["dwell_s"] * 1e6 * height * width
    return total


def build_rows(folder, regions):
    """One row per (region, policy), with the same columns as the starter's roi_results.csv."""
    rows = []
    views_taken = []
    for view, policy in VIEWS_AND_POLICIES:
        views_taken.append(view)  # always_high also pays for the fast photo taken first
        table = read_measurement_table(Path(folder) / f"{view}.csv")
        for region in regions:
            name = region["roi"]
            if name not in table:
                raise ValueError(f"{folder}/{view}.csv has no row for region {name}")
            measured = table[name]
            # Safety check: each region must be tested while its own specimen is hidden.
            if measured["hidden_sample"] != region["specimen"]:
                raise ValueError(f"{name} was not tested with its own specimen held out")
            rows.append({
                "held_out_specimen": measured["hidden_sample"],
                "specimen": region["specimen"],
                "roi": name,
                "policy": policy,
                "prediction_fraction": float(measured["guess_pct"]) / 100,
                "reference_fraction": float(measured["true_pct"]) / 100,
                "error_pp": float(measured["error_pp"]),
                "iou": None,  # the measure scripts do not save masks
                "accepted": True,  # no trust rule yet
                "cost_proxy": beam_cost(region, views_taken),
                "requested": ";".join(views_taken),
                "low_risk_score_pp": None,  # no risk score yet
            })
    return rows


def convert(folder, data_folder=Path("data/processed")):
    """Translate one measure_*.py folder. Returns the new folder's path."""
    folder = Path(folder)
    regions = json.loads((Path(data_folder) / "index.json").read_text())["regions"]
    rows = build_rows(folder, regions)

    output = folder / "starter_format"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "roi_results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "method": folder.name,  # e.g. "dark_smooth"; plots_common turns it into a nice name
        "seed": None,  # no random policy here
        "tolerance_pp": TOLERANCE_PP,
        "converted_from": [str(folder / f"{view}.csv") for view, _ in VIEWS_AND_POLICIES],
        "policies": summarize(rows, TOLERANCE_PP),
        "cautions": [
            "Converted from a measure_*.py table, which rounds to 0.1, so MAE can differ "
            "from the script's printed value by a few hundredths of a pp.",
            "No trust rule yet: every region is accepted. No masks saved, so no IoU.",
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Converted {folder} -> {output}")
    return output


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    for folder in sys.argv[1:]:
        convert(folder)


if __name__ == "__main__":
    main()
