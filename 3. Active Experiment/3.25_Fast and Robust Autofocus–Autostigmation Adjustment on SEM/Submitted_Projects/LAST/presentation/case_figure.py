"""Micrograph lattice and matched-episode figure from the verified demonstration assets.

    python presentation/case_figure.py presentation/assets presentation/figures

Reads ``cases.json`` and its frames (see export_cases.py) and writes matched-case.{svg,pdf,png}
plus matched-case.json with the plotted values.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

COLORS = {"L+E": "#3a7dbf", "L+E+F": "#d4561c"}
LABELS = {"L+E": "Learned + Reserve", "L+E+F": "LAST"}
OUTCOME = {
    "success": "exact stop",
    "wrong_stop": "wrong stop",
    "truncated": "cap reached",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads((args.assets / "cases.json").read_bytes())
    case = next(c for c in data["cases"] if c["id"] == "case-a")
    image = lambda file: np.asarray(Image.open(args.assets / file))  # noqa: E731

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "svg.fonttype": "none",
            "svg.hashsalt": "last",
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(7.2, 3.3), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.05, 1])
    steps = [-4, -2, 0, 2, 4]
    grid = left.subplots(3, len(steps))
    for row, (axis, name) in enumerate(
        (("focus", "Focus"), ("stig_x", "Stig X"), ("stig_y", "Stig Y"))
    ):
        for col, step in enumerate(steps):
            ax = grid[row, col]
            ax.imshow(
                image(data["lattice"][axis][step + 4]), cmap="gray", vmin=0, vmax=255
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"{step:+d}" if step else "expert", fontsize=7)
            if col == 0:
                ax.set_ylabel(name, fontsize=7)
    left.suptitle(
        f"Recorded micrographs, {case['volume']}: one setting changed by lattice steps",
        fontsize=8,
        x=0.02,
        ha="left",
    )

    plotted = {}
    top, bottom = right.subfigures(2, 1, height_ratios=[1.1, 1])
    ax = top.subplots()
    for arm, width, size, order in (("L+E+F", 1.0, 2.5, 2), ("L+E", 1.8, 3.5, 3)):
        episode = case["arms"][arm]
        frames = [e for e in episode["events"] if "frame_file" in e]
        scans = [e["charged"] for e in frames]
        scores = [e["steer_lmin_log"] for e in frames]
        ax.plot(
            scans,
            scores,
            "-o",
            color=COLORS[arm],
            markersize=size,
            linewidth=width,
            label=LABELS[arm],
            zorder=order,
        )
        ax.axvline(episode["charges"], color=COLORS[arm], linewidth=0.6, linestyle=":")
        plotted[arm] = dict(
            paid_scans=scans,
            steer_lmin_log=scores,
            outcome=episode["outcome"],
            charges=episode["charges"],
        )
    ax.axvline(case["cap"] - 1, color="#999999", linewidth=0.6)
    ax.text(
        case["cap"] - 1.2,
        0.04,
        "cap−1",
        ha="right",
        va="bottom",
        fontsize=6,
        color="#666666",
        transform=ax.get_xaxis_transform(),
    )
    ax.set_xlabel("Paid scans")
    ax.set_ylabel("steer_lmin (log)")
    ax.set_xlim(0.5, case["cap"] + 0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        frameon=False, fontsize=6.5, loc="lower right", bbox_to_anchor=(0.86, 0.06)
    )
    ax.set_title(
        "Same start, cap 25: score of each acquired frame", fontsize=8, loc="left"
    )
    finals = bottom.subplots(1, 2)
    for ax, arm in zip(finals, ("L+E", "L+E+F")):
        episode = case["arms"][arm]
        last_frame = [e for e in episode["events"] if "frame_file" in e][-1]
        ax.imshow(image(last_frame["frame_file"]), cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(COLORS[arm])
            spine.set_linewidth(1.5)
        ax.set_title(
            f"{LABELS[arm]}\nSTOP at scan {episode['charges']}, {OUTCOME[episode['outcome']]}",
            fontsize=6.5,
        )
    fig.text(
        0.01,
        0.005,
        "SEM-FASTGym v1.0 (CC BY 4.0). Offline replay of frozen evidence; frames match saved trace hashes.",
        fontsize=5.5,
        color="#555555",
    )

    for suffix in ("svg", "pdf"):
        fig.savefig(
            args.output / f"matched-case.{suffix}",
            metadata={"Date": None} if suffix == "svg" else {"CreationDate": None},
        )
    fig.savefig(args.output / "matched-case.png", dpi=300, facecolor="white")
    with (args.output / "matched-case.json").open("w", encoding="utf-8") as target:
        json.dump(
            dict(
                case=case["id"],
                volume=case["volume"],
                cap=case["cap"],
                start=case["start"],
                arms=plotted,
            ),
            target,
            indent=1,
        )
    print("Wrote matched-case figure")


if __name__ == "__main__":
    main()
