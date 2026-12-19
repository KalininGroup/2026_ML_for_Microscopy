"""Shared helpers for the plots_*.py scripts (worker 2).

Two jobs:
1. Read results the same way everywhere (summary.json, roi_results.csv, index.json).
2. Give every figure the same quiet look (colors, thin grid, no top/right border).

Any results folder written by scripts/run_baseline.py works. Our own method
works too, as long as it writes the same two files (see figures/README.md).
"""

import csv
import json
from pathlib import Path

import plots_convert

# ---------------------------------------------------------------------------
# Colors. Checked with a colorblind-safety tool (no guessing).
# One color per METHOD, always in this order. At most 3 methods per figure,
# because more colors are hard to tell apart for colorblind readers.
# ---------------------------------------------------------------------------
METHOD_COLORS = ["#257de0", "#f47230", "#00b894"]  # blue, orange, aqua

# Two shades of one blue for "before -> after" pictures (fast scan -> slow scan).
FAST_SCAN_COLOR = "#84b9f3"  # light blue
SLOW_SCAN_COLOR = "#1757ac"  # dark blue

TEXT_COLOR = "#191919"  # titles, labels, numbers
SECONDARY_TEXT_COLOR = "#666666"  # axis titles, reference lines, notes
GRID_COLOR = "#e7e7e7"  # very light, so the data stands out
AXIS_COLOR = "#c2c2c2"

# Nicer names for the starter's policy codes. Unknown names are shown as-is.
POLICY_NAMES = {
    "training_mean": "Training-mean guess",
    "always_low": "Always fast scan",
    "always_high": "Always slow scan",
    "random_upgrade": "Random upgrade",
    "quality_gate": "Quality gate",
    "quality_gate_abstain": "Quality gate + abstain",
    # Our policies (Alexander's scripts/save_trust_results.py, step 9).
    "trust_rule": "Trust rule (one region at a time)",
}

# Nicer names for the measurement methods (starter and ours).
METHOD_NAMES = {
    "fitted": "Starter fitted threshold",
    "otsu": "Starter Otsu",
    "darkness": "Darkness only (step 2)",
    "dark_smooth": "Darkness + smoothness (step 3)",
    "dark_smooth_trust": "Ours",  # Alexander's step 9 folder and plots_trust_rule.py's copy with IoU
}


def worry_count(policy_code):
    """worry_top2 -> 2 (slow scans per specimen); None for every other policy."""
    if policy_code.startswith("worry_top") and policy_code.removeprefix("worry_top").isdigit():
        return int(policy_code.removeprefix("worry_top"))
    return None


def policy_label(policy_code):
    """Return a readable name for a policy code like 'always_low' or 'worry_top2'.

    worry_topK (Alexander's step 8b): the slow scan for the K regions of each
    specimen with the biggest worry score, max(nudge, disagree).
    """
    if policy_code in POLICY_NAMES:
        return POLICY_NAMES[policy_code]
    count = worry_count(policy_code)
    if count is not None:
        return f"Worry order, {count} slow scan{'s' if count > 1 else ''} per specimen"
    return policy_code.replace("_", " ")


def ready_results_folder(folder, data_folder):
    """Return a folder that has roi_results.csv + summary.json for this method.

    - A starter-style folder (made by run_baseline.py) is used as it is.
    - A measure_*.py folder (has bse_low.csv) is translated first, every time,
      so the plots never show old numbers after the measurement is rerun.
    """
    folder = Path(folder)
    if plots_convert.is_measurement_folder(folder):
        return plots_convert.convert(folder, data_folder)
    if not (folder / "summary.json").exists():
        raise FileNotFoundError(
            f"No results in {folder}. Run the method first, e.g. "
            "python scripts/measure_dark_smooth.py (and again with bse_high), "
            "or python scripts/run_baseline.py --method otsu --output results/public_otsu --abstain"
        )
    return folder


def load_summary(results_folder):
    """Read summary.json from a results folder."""
    path = Path(results_folder) / "summary.json"
    return json.loads(path.read_text())


def load_roi_rows(results_folder):
    """Read roi_results.csv: one row per (region, policy).

    The csv module gives every value as text, so we turn the numbers
    and True/False values back into Python numbers and booleans here.
    """
    path = Path(results_folder) / "roi_results.csv"
    rows = []
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            row["prediction_fraction"] = float(row["prediction_fraction"])
            row["reference_fraction"] = float(row["reference_fraction"])
            row["error_pp"] = float(row["error_pp"])
            row["cost_proxy"] = float(row["cost_proxy"])
            row["accepted"] = row["accepted"] == "True"
            # IoU is empty when there is no mask (for example the training-mean guess).
            row["iou"] = float(row["iou"]) if row["iou"] not in ("", "None") else None
            rows.append(row)
    return rows


def slow_scan_counts(rows):
    """How many regions got the slow BSE scan, per policy: {policy code: count}."""
    counts = {}
    for row in rows:
        counts.setdefault(row["policy"], 0)
        if "bse_high" in row["requested"]:
            counts[row["policy"]] += 1
    return counts


def method_name(results_folder):
    """Pick a readable name for the method that made a results folder."""
    summary = load_summary(results_folder)
    code = summary.get("method", "")
    if code in METHOD_NAMES:
        return METHOD_NAMES[code]
    return Path(results_folder).name


def load_regions(data_folder):
    """Read index.json: the list of 12 regions with crop size and dwell times."""
    path = Path(data_folder) / "index.json"
    return json.loads(path.read_text())["regions"]


def pixels_per_region(data_folder):
    """Number of pixels in one region's photo (1024 x 1024 for the standard crop).

    The cost proxy is "dwell time in microseconds x number of pixels".
    Dividing by the pixel count gives "microseconds of beam time per pixel",
    which is easier to explain. This only works if every region has the
    same size, so we check that first.
    """
    sizes = set()
    for region in load_regions(data_folder):
        height, width = region["crop_yxhw"][-2:]
        sizes.add(height * width)
    if len(sizes) != 1:
        raise ValueError(f"Regions have different sizes {sizes}; cost per pixel is unclear")
    return sizes.pop()


def style_axes(ax):
    """Quiet chart style: light solid grid, no top/right border, gray axes."""
    ax.grid(True, color=GRID_COLOR, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)  # grid behind the data
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS_COLOR)
    ax.spines["bottom"].set_color(AXIS_COLOR)
    ax.tick_params(colors=SECONDARY_TEXT_COLOR, labelcolor=TEXT_COLOR)
    ax.xaxis.label.set_color(SECONDARY_TEXT_COLOR)
    ax.yaxis.label.set_color(SECONDARY_TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
