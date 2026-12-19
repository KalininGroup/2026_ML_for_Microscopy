"""Draw every holdout novelty reading flagged by Claude, using the same inputs it received."""

import csv
import sys
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import paired_review as study

FOLDER = study.OUT / "holdout"
INK = "#172035"
BLUE = "#2449ed"
GRAY = "#535f77"
NAMES = {
    "telegraph": "Telegraph noise",
    "contact lost midway": "Contact lost midway",
    "none": "Unmodified reading",
}


def chart():
    with (FOLDER / "readings.csv").open() as f:
        rows = list(csv.DictReader(f))
    candidates = [
        r for r in rows if r["rules_label"] == "novelty" and r["eligible"] == "1"
    ]
    flagged = [r for r in candidates if r["claude_flag"] == "1"]
    records = {}
    for row, _, _, prompt in study.verified(FOLDER, study.HOLDOUT):
        for line in prompt.removeprefix(study.TASK).splitlines():
            records[row["seed"], int(line.split()[0])] = line
    positives = sum(r["injection"] != "none" for r in flagged)
    nbad = sum(r["injection"] != "none" for r in candidates)
    if (len(candidates), len(flagged), positives, nbad) != (49, 6, 5, 5):
        raise ValueError("Expected the complete frozen holdout")
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="788" viewBox="0 0 1320 788" role="img">',
        "<title>Five artifacts and one unmodified reading flagged in twelve held-out cAFM simulations</title>",
        '<rect width="1320" height="788" fill="#f5f6f9" rx="26"/>',
        '<g font-family="Inter, Helvetica Neue, Arial, sans-serif">',
    ]

    def text(x, y, t, n, weight=400, color=INK, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{n}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(t)}</text>'
        )

    text(42, 49, "TIP OR SAMPLE?    /    CHALLENGE 3.14", 16, 700, BLUE)
    text(
        1278, 49, "12 held-out scans   ·   49 candidate readings", 18, 500, GRAY, "end"
    )
    text(40, 108, "Which possible discoveries did Claude flag?", 43, 600)
    text(
        42,
        150,
        "The rules marked 49 readings as possible discoveries. Claude flagged all 5 injected artifacts and 1 of the 44 others.",
        21,
        400,
        GRAY,
    )
    for i, r in enumerate(flagged):
        x = 42 + i % 3 * 418
        y = 184 + i // 3 * 253
        fault = r["injection"]
        color = BLUE if fault != "none" else "#a23e05"
        seed, k = int(r["seed"]), int(r["reading"])
        line = records[seed, k]
        curve = study.decode(line) * 1e12
        peak = float(line.split()[3])
        low = min(0, float(curve.min()))
        high = max(0, float(curve.max()))
        parts.append(f'<g transform="translate({x},{y})">')
        parts.append(
            '<rect x="0" y="0" width="400" height="236" rx="18" fill="#fff" stroke="#dfe3ed" stroke-width="1.25"/>'
        )
        text(22, 36, NAMES[fault], 22, 600, color)
        text(
            22,
            64,
            f"Scan {seed}   ·   Reading {k}   ·   ({r['row']}, {r['col']})",
            16,
            400,
            GRAY,
        )

        def yy(v, low=low, high=high):
            return 191 - 96 * (v - low) / (high - low)

        for val in [low, high]:
            z = yy(val)
            parts.append(
                f'<path d="M86 {z}H375" stroke="#dfe3ed" stroke-dasharray="5 4"/>'
            )
            text(
                79,
                z + 5,
                "0"
                if val == 0
                else (f"{val:,.0f}" if abs(val) >= 1000 else f"{val:.3g}"),
                14,
                400,
                GRAY,
                "end",
            )
        if low < 0 < high:
            parts.append(f'<path d="M86 {yy(0)}H375" stroke="#e4e8f1"/>')
        points = " ".join(
            f"{86 + j * 289 / 127:.2f},{yy(v):.2f}" for j, v in enumerate(curve)
        )
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        text(86, 216, "0 V", 14, 400, GRAY)
        text(375, 216, "1.25 V", 14, 400, GRAY, "end")
        text(22, 216, "pA", 14, 500, GRAY)
        parts.append("</g>")
        assert abs(max(abs(curve)) - peak) < 1e-8
    text(
        42,
        727,
        "The five artifacts came from three scans. The unmodified reading was a neighbor inside the planted conducting region.",
        19,
        500,
    )
    text(
        42,
        759,
        "Each panel shows all 128 measured currents in pA. Vertical scales vary. The simulator supplied the labels after review.",
        17,
        400,
        GRAY,
    )
    return "\n".join([*parts, "</g></svg>", ""])


if __name__ == "__main__":
    (FOLDER / "flagged.svg").write_text(chart())
