"""Plot the pre-specified candidate endpoints from the two saved summary tables."""

import argparse
import csv
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent / "validation"
BLUE, INK, MUTED, ORANGE = "#2449ed", "#172035", "#59667b", "#ad460a"
NAMES = {
    "artificial_defect_cAFM": "Original cAFM",
    "Raeder_cAFM": "Ræder cAFM",
    "PTO_BEPS_1d3um": "PTO 1.3 µm",
    "PTO_BEPS_1d7um": "PTO 1.7 µm",
    "PTO_BEPS_3um": "PTO 3 µm",
}


def graphic():
    data = {}
    for path in [OUT, OUT / "raeder"]:
        with (path / "summary.csv").open() as file:
            for row in csv.DictReader(file):
                data[row["dataset"]] = row
    n = sum(int(r["scans"]) for r in data.values())
    calls = sum(int(r["calls"]) for r in data.values())
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="708" viewBox="0 0 1200 708" role="img" aria-labelledby="title desc">',
        '<title id="title">How often did Claude flag a possible discovery?</title>',
        '<desc id="desc">Blue shows the fraction of injected candidates flagged. Orange shows the fraction of unmodified candidates flagged. Both conductive AFM recordings have lower false flag rates than the three PTO recordings.</desc>',
        "<style>text{font-family:Inter,Helvetica Neue,Arial,sans-serif;font-variant-numeric:tabular-nums}</style>",
        '<rect width="1200" height="708" fill="#f5f6f9"/>',
    ]

    def text(x, y, s, size=17, color=INK, weight=400, anchor="start"):
        items.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(s)}</text>'
        )

    def rect(x, y, w, h, color, r=0):
        items.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>'
        )

    def line(x1, y1, x2, y2, color, w=1):
        items.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}" stroke-linecap="round"/>'
        )

    rect(45, 32, 17, 17, BLUE, 4)
    text(74, 47, "TIP OR SAMPLE   /   3.14", 16, BLUE, 700)
    text(
        1150,
        47,
        f"{n} simulated scans    ·    {calls:,} readings",
        17,
        MUTED,
        500,
        "end",
    )
    text(44, 107, "Which possible discoveries did Claude flag?", 42, INK, 700)
    text(
        46,
        145,
        "The rules found candidates first. Claude reviewed each full scan without seeing the labels.",
        21,
        MUTED,
    )
    rect(38, 179, 1124, 405, "white", 20)
    text(62, 222, "Recording", 19, INK, 700)
    text(260, 222, "Scans", 17, MUTED, 500, "middle")
    axes = [
        (331, "injected", BLUE, "With an injected fault"),
        (758, "clean", ORANGE, "Without an injected fault"),
    ]
    width = 207
    for origin, _, color, heading in axes:
        text(origin, 222, heading, 19, color, 700)
        for fraction, label in [(0, "0%"), (0.5, "50%"), (1, "100%")]:
            x = origin + width * fraction
            text(x, 254, label, 14, MUTED, 400, "middle")
            line(x, 266, x, 556, "#e4e8ef")
    line(60, 374, 1136, 374, "#dce0eb")
    for i, (key, name) in enumerate(NAMES.items()):
        r = data[key]
        y = 292 + 54 * i + (12 if i >= 2 else 0)
        text(62, y + 7, name, 19, INK, 600)
        text(260, y + 7, r["scans"], 18, MUTED, 500, "middle")
        for origin, category, color, _heading in axes:
            k = "flag_rate_" + category
            denom = int(r["candidate_" + category])
            hits = int(r["candidate_flag_" + category])
            line(origin, y, origin + width, y, "#e4e8ef", 3)
            if not denom:
                text(origin + 230, y + 6, "No cases", 17, MUTED)
                continue
            rate, lo, hi = [float(r[k + suffix]) for suffix in ["", "_lo", "_hi"]]
            if hi > lo:
                line(origin + width * lo, y, origin + width * hi, y, color, 4)
            items.append(
                f'<circle cx="{origin + width * rate}" cy="{y}" r="8" stroke="white" stroke-width="2" fill="{color}"/>'
            )
            text(origin + 286, y + 6, f"{hits}/{denom}", 18, INK, 600, "end")
            text(
                origin + 368,
                y + 6,
                f"{rate:.0%}" if denom > 1 else "—",
                17,
                color,
                600,
                "end",
            )
    text(
        46,
        625,
        "Each dot shows the share of candidate readings flagged. Lines show 95% intervals from resampling whole scans.",
        18,
        INK,
        500,
    )
    text(
        46,
        658,
        "PTO 1.7 µm had only one injected candidate. The curves are recorded measurements with simulated faults.",
        17,
        MUTED,
    )
    items.append("</svg>")
    return "\n".join(items) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path = OUT / "validation.svg"
    if args.verify:
        if path.read_text() != graphic():
            raise ValueError("Figure changed")
    else:
        path.write_text(graphic())
