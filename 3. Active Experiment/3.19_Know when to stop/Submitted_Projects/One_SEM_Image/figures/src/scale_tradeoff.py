"""Compare measured area error with charged dwell, accepted coverage and wrong reports."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common import PAPER, dump, read_csv, require, sha, table

SOURCE = PAPER / "study/scale-v1"
INK = "#142F40"
GREY = "#405A69"
HAIR = "#D3DFDF"
GOOD = "#137367"
MISS = "#BA480C"
COST = "#5A6681"
BLUE = "#005B91"
NAMES = (
    ("low_128", "Short BSE at 128"),
    ("low_256", "Short BSE at 256"),
    ("low_512", "Short BSE at 512"),
    ("locate_256", "256 count, 256 ranking"),
    ("locate_512", "256 count, 512 ranking"),
    ("both_256", "Both short at 256"),
    ("both_512", "Both short at 512"),
    ("long_256", "Long BSE at 256"),
    ("long_512", "Long BSE at 512"),
    ("first_forced", "First image, report all"),
    ("first_selective", "First image, may abstain"),
    ("both_forced", "Both short, report all"),
    ("both_selective", "Both short, may abstain"),
    ("conflict_forced", "Buy on conflict, report all"),
    ("conflict_selective", "Buy on conflict, may abstain"),
)
Row = dict[str, Any]


def extract(source: Path, *, starter: bool) -> list[Row]:
    """Pair fixed-area and conflict outcomes with their actual invoices."""
    dataset = "starter" if starter else "stress"
    n = 12 if starter else 121
    data = {}
    for prefix in ("", "stop-"):
        for record in read_csv(source / (prefix + dataset) / "metrics.csv"):
            if (
                record["specimen"] == "macro"
                and record.get("seed", "0") == "0"
                and record.get("roi", "aggregate") == "aggregate"
            ):
                data[record["policy"]] = record
    rows = []
    for policy, name in NAMES:
        if not starter and policy == "low_128":
            continue
        row = data[policy]
        fixed = "issued" not in row
        attempts = int(row.get("attempts", row.get("regions", row.get("episodes", "0"))))
        issued = n if fixed else int(row["issued"])
        missed = int(row["miss_count"] if fixed else row["misses_issued"])
        error = float(row["mae_pp"]) if row["mae_pp"] else None
        price = float(row["cost_proxy"]) / 1024**2
        require(
            attempts == n and 0 <= missed <= issued <= n and 0 < price <= 21,
            "Inconsistent report counts",
        )
        require((error is None) == (issued == 0), "Undefined score")
        rows.append(
            {
                "cohort": dataset,
                "name": name,
                "policy": policy,
                "fixed": fixed,
                "dwell_us": price,
                "area_mae_pp": error,
                "attempts": n,
                "correct": issued - missed,
                "misses": missed,
                "withheld": n - issued,
                "issued": issued,
                "coverage_raw": issued / n,
                "wrong_per_attempt_raw": missed / n,
                "wrong_per_report_raw": missed / issued if issued else None,
                "coverage_macro": row["coverage"],
                "wrong_per_attempt_macro": row["wrong_stop_fraction_of_all"],
                "wrong_per_report_macro": row["wrong_stop_fraction_of_accepted"],
            }
        )
    return rows


def paint(rows: list[Row]) -> Any:
    """Give every incident the same visual weight and keep the two cost axes linear."""
    h = 132.0
    fig = plt.figure(figsize=(174 / 25.4, h / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 174), ylim=(h, 0))
    ax.axis("off")

    def label(
        x: float,
        y: float,
        s: str,
        *,
        size: float = 7.6,
        colour: str = INK,
        align: str = "left",
        bold: bool = False,
    ) -> None:
        """Align a label to the corresponding observation or column."""
        ax.text(
            x,
            y,
            s,
            color=colour,
            ha=align,
            va="center",
            fontsize=size,
            fontweight="bold" if bold else "normal",
        )

    def box(x: float, y: float, w: float, c: str, height: float = 2.65) -> None:
        """Draw the background rectangle for a chart element."""
        ax.add_patch(Rectangle((x, y - height / 2), w, height, lw=0, fc=c))

    starter = rows[0]["cohort"] == "starter"
    title = "12 starter fields" if starter else "121 other conditions on the same 12 fields"
    label(1, 3, title, bold=True, size=9)
    for x, c, s in [(99, GOOD, "Within 5 pp ↑"), (125, MISS, "Wrong ↓"), (145, HAIR, "Withheld")]:
        box(x, 3, 3, c)
        label(x + 4.4, 3, s, size=7)
    for x, s in [
        (1, "Measurement"),
        (48, "Dwell (µs/pixel) ↓"),
        (84, "Area MAE (pp) ↓"),
        (120, "Reports"),
        (150, "Issued ↑"),
        (163, "Wrong ↓"),
    ]:
        label(x, 11, s, bold=True, size=7.3)

    def rule(y: float) -> None:
        """Separate adjacent sections of the chart."""
        ax.plot([1, 173], [y, y], color=HAIR, lw=0.6)

    rule(14.1)
    label(1, 18, "Fixed imaging schedules", size=7.5, bold=True, colour=GREY)
    error_scale = math.ceil(max(r["area_mae_pp"] or 0 for r in rows))
    dwell_scale = math.ceil(max(r["dwell_us"] for r in rows))
    k = 0
    for start, last, stop in [(48, 71, dwell_scale), (84, 107, error_scale)]:
        label(start, 18, "0", size=6.9, colour=GREY)
        label(last, 18, str(stop), size=6.9, colour=GREY, align="right")
        ax.plot([start + 3, last - 4], [18, 18], lw=0.6, c=HAIR)
    y = 24.0
    cut = False
    for r in rows:
        if not r["fixed"] and not cut:
            rule(y - 2.6)
            label(
                1,
                y + 1.3,
                "Midpoint of the 256 and 512 estimates",
                size=7.5,
                bold=True,
                colour=GREY,
            )
            y += 7.3
            cut = True
        label(1, y, r["name"], size=7.3)
        for start, col, number, limit in (
            (48, COST, r["dwell_us"], dwell_scale),
            (84, BLUE, r["area_mae_pp"], error_scale),
        ):
            box(start, y, 23, "#EFF3F5")
            if number is not None:
                box(start, y, 23 * number / limit, col)
            label(
                start + 33,
                y,
                "—" if number is None else f"{number:.2f}",
                size=7.4,
                colour=col,
                align="right",
            )
        left = 120.0
        for key, c in (("correct", GOOD), ("misses", MISS), ("withheld", HAIR)):
            w = 27 * r[key] / r["attempts"]
            if w:
                box(left, y, w, c, height=3.15)
            left += w
        label(157, y, str(r["issued"]), align="right")
        label(
            171,
            y,
            str(r["misses"]),
            align="right",
            colour=MISS if r["misses"] else GOOD,
            bold=r["misses"] == 0,
        )
        k += 1
        y += 5.84 if starter else 6.26
    require(k == (15 if starter else 14) and 117 < y < 120, "Inconsistent row layout")
    rule(116.1)
    label(
        1,
        120.8,
        "Error averages issued reports. Cost includes all views, even for withheld reports.",
        size=7.25,
        colour=GREY,
    )
    label(
        1,
        125.0,
        "A conflict means the grids differ by over ten percentage points. It triggers short SE.",
        size=7.25,
        colour=GREY,
    )
    label(
        1,
        129.2,
        (
            "Every specimen has four fields. The long BSE schedule pays for both BSE exposures."
            if starter
            else "Means weight fields equally. The right bars count all attempted reports."
        ),
        size=7.25,
        colour=GREY,
    )
    return fig


def draw(out: Path, source: Path = SOURCE) -> None:
    """Create both charts, source tables and input hashes in one reproducible directory."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "svg.hashsalt": "carbide-report-cost-v1",
            "figure.dpi": 125,
            "savefig.dpi": 320,
        }
    )
    out.mkdir(exist_ok=False, parents=True)
    for name in ("starter", "stress"):
        rows = extract(source, starter=name == "starter")
        fig = paint(rows)
        table(out / f"{name}.csv", rows)
        for ext in ("svg", "pdf", "png"):
            fig.savefig(out / f"{name}.{ext}", facecolor="white", transparent=False)
        plt.close(fig)
    pins = {
        f"{k}/metrics.csv": sha(source / k / "metrics.csv")
        for k in ("starter", "stress", "stop-starter", "stop-stress")
    }
    dump(
        out / "manifest.json",
        {
            "inputs": pins,
            "script": sha(Path(__file__)),
            "outputs": {f.name: sha(f) for f in out.iterdir()},
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    draw(cli.parse_args().out)
