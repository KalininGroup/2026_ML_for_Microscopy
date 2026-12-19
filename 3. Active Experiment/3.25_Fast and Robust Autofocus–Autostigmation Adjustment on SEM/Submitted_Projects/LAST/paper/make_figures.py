"""Build publication figures from LAST's saved episode records and feature tables."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image

HERE = Path(__file__).resolve().parent
LAST_COLOR = "#d4561c"
EARLY_COLOR = "#3a7dbf"
GRAY = "#8c8c8c"
INK = "#252b31"
GREEN = "#488067"
COLORS = {
    "history": GRAY,
    "verified": "#5f5f5f",
    "L": "#9ecae1",
    "L+E": EARLY_COLOR,
    "L+E+F": LAST_COLOR,
}
LABELS = {
    "history": "Classical",
    "verified": "Classical + Reserve",
    "L": "Learned",
    "L+E": "Learned + Reserve",
    "L+E+F": "LAST",
}
MARKERS = {"history": "s", "verified": "D", "L": "^", "L+E": "o", "L+E+F": "o"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "regular",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#89929a",
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "grid.color": "#e0e3e6",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def rows(path: Path) -> Iterable:
    with gzip.open(path, "rt") as file:
        for line in file:
            yield json.loads(line)


def save(fig, name):
    # PDF for LaTeX, PNG for reusable video and documentation.
    fig.savefig(
        HERE / "figures" / (name + ".pdf"), bbox_inches="tight", pad_inches=0.06
    )
    fig.savefig(
        HERE / "figures" / (name + ".png"),
        dpi=220,
        bbox_inches="tight",
        pad_inches=0.06,
    )
    plt.close(fig)


def read_frame(frame_id, source):
    path = HERE / "frames" / f"{frame_id}.png"
    if not path.exists():
        if source is None:
            raise FileNotFoundError(f"Supply --replay-zip to recover {frame_id}")
        with ZipFile(source) as archive:
            filename = f"afas-candidate-v2/site/frames/{path.name}"
            path.write_bytes(archive.read(filename))
    image = np.array(Image.open(path))
    assert image.shape == (388, 388) and image.dtype == np.uint8
    assert hashlib.sha256(image.tobytes()).hexdigest()[:16] == frame_id
    return image


def case_figure(assets, replay_zip):
    # First lexicographic moderate-distance example (L1 in {4,5,6}) from vol_20
    # with early wrong-stop charge 5..15 and an actual successful reserve return.
    trace_pairs = defaultdict(dict)
    for ep in rows(assets / "vol_20-traces.jsonl.gz"):
        if ep["cap"] == 25 and ep["arm"] in ("L+E", "L+E+F"):
            trace_pairs[tuple(ep["start"])][ep["arm"]] = ep
    for start, pair in sorted(trace_pairs.items()):
        early, full = pair["L+E"], pair["L+E+F"]
        if (
            4 <= sum(map(abs, start)) <= 6
            and early["outcome"] == "wrong_stop"
            and 5 <= early["charges"] <= 15
            and full["outcome"] == "success"
            and any(e["kind"] == "return_requested" for e in full["events"])
        ):
            break
    assert start == (0, 0, -4) and early["charges"] == 7 and full["charges"] == 25
    with np.load(assets / "tables" / "vol_20.npz") as z:
        lookup = {
            tuple(p): (f[0], h) for p, f, h in zip(z["pos"], z["feats"], z["hashes"])
        }
    series = {}
    for ep in (early, full):
        acquired = [e for e in ep["events"] if "frame" in e]
        positions = np.array([np.array(e["acquired"]) + start for e in acquired])
        score = []
        for e, p in zip(acquired, positions):
            value, frame_id = lookup[tuple(p)]
            assert frame_id == e["frame"]
            score.append(float(value))
        series[ep["arm"]] = (acquired, positions, np.array(score))
    a, p, score = series["L+E+F"]
    assert a[16]["charged"] == 17 and np.all(p[16] == 0)
    assert a[24]["charged"] == 25 and np.all(p[24] == 0)

    fig = plt.figure(figsize=(6.65, 4.85), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.2])
    for col, (scan, name) in enumerate(
        [(11, "Approach"), (17, "First expert visit"), (24, "Before reserve")]
    ):
        ax = fig.add_subplot(gs[0, col])
        event = a[scan - 1]
        ax.imshow(read_frame(event["frame"], replay_zip), cmap="gray", vmin=0, vmax=255)
        position = tuple(int(x) for x in p[scan - 1])
        ax.set_title(
            f"{chr(97 + col)}   Scan {scan}: {name}\n{position}",
            loc="left",
            fontsize=8.9,
        )
        ax.set_axis_off()
    inner = gs[1, :].subgridspec(1, 2, wspace=0.18)
    ax1, ax2 = fig.add_subplot(inner[0, 0]), fig.add_subplot(inner[0, 1])
    for key in ("L+E+F", "L+E"):
        events, positions, scores = series[key]
        x = [e["charged"] for e in events]
        kw = dict(
            color=COLORS[key],
            lw=1.6,
            marker="o",
            ms=2.6,
            ls="--" if key == "L+E" else "-",
            label=LABELS[key],
        )
        ax1.plot(x, np.abs(positions).sum(axis=1), **kw)
        ax2.plot(x, scores, **kw)
    for ax in (ax1, ax2):
        ax.axvline(7, color=EARLY_COLOR, lw=0.8, ls=":")
        ax.axvline(17, color=GRAY, lw=0.8, ls=":")
        ax.axvspan(24, 25, color=LAST_COLOR, alpha=0.09, linewidth=0)
        ax.set(xlim=(1, 25.4), xticks=[1, 7, 12, 17, 25], xlabel="Paid scans")
        ax.grid(axis="y")
    ax1.set(ylabel="Distance to expert (lattice steps)", ylim=(-0.4, None))
    ax2.set(ylabel="Log weakest-direction sharpness")
    ax1.annotate(
        "Early stop",
        (7, np.abs(series["L+E"][1][-1]).sum()),
        xytext=(9, 8.4),
        fontsize=8,
        color=EARLY_COLOR,
        arrowprops=dict(arrowstyle="-", color=EARLY_COLOR, lw=0.8),
    )
    ax2.legend(loc="lower right", fontsize=7.6, handlelength=1.8)
    ax1.text(0, 1.025, "d", transform=ax1.transAxes, weight="bold")
    ax2.text(0, 1.025, "e", transform=ax2.transAxes, weight="bold")
    save(fig, "case")
    return {
        "volume": "vol_20",
        "start": start,
        "cap": 25,
        "early_stop": early["charges"],
        "expert_first_visit": 17,
        "paid_return": 25,
        "frames": {str(n): a[n - 1]["frame"] for n in (11, 17, 24)},
    }


def performance_figure(assets, stats, evidence):
    counts = defaultdict(lambda: [0, 0])
    for v, cap, start, arm, outcome, charges, *_ in evidence:
        counts[cap, arm, v][0] += outcome == "success"
        counts[cap, arm, v][1] += 1
    vols = sorted({v for v, cap, start, arm, *rest in evidence})
    fig = plt.figure(figsize=(6.65, 4.45), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1])
    for i, cap in enumerate((25, 50)):
        ax = fig.add_subplot(gs[0, i])
        for arm, label in LABELS.items():
            item = stats["caps"][str(cap)][arm]
            x, y = item["mean_scans"], item["exact_volume_percent"]
            ax.scatter(
                x,
                y,
                c=COLORS[arm],
                s=40 if arm == "L+E+F" else 31,
                marker=MARKERS[arm],
                zorder=3,
                edgecolors="white",
                linewidths=0.5,
            )
            assert (
                abs(
                    y
                    - 100
                    * np.mean(
                        [counts[cap, arm, v][0] / counts[cap, arm, v][1] for v in vols]
                    )
                )
                < 0.006
            )
        x0 = stats["caps"][str(cap)]["L+E"]["mean_scans"]
        y0 = stats["caps"][str(cap)]["L+E"]["exact_volume_percent"]
        x1 = stats["caps"][str(cap)]["L+E+F"]["mean_scans"]
        y1 = stats["caps"][str(cap)]["L+E+F"]["exact_volume_percent"]
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="->", color=LAST_COLOR, lw=1, shrinkA=5, shrinkB=5
            ),
        )
        ax.annotate(
            f"{y1:.1f}%",
            (x1, y1),
            xytext=(-5, 7),
            textcoords="offset points",
            ha="right",
            color=LAST_COLOR,
            fontsize=8.9,
            weight="bold",
        )
        ax.set(
            title=f"{'a' if i == 0 else 'b'}   Cap {cap}",
            xlim=(16, cap + 1.2),
            ylim=(0, 80),
            yticks=[0, 20, 40, 60, 80],
            xlabel="Mean paid scans",
        )
        if i == 0:
            ax.set_ylabel("Volume-mean exact stop (%)")
        ax.grid(axis="y")
    ax = fig.add_subplot(gs[1, :])
    for i, v in enumerate(vols):
        x0 = 100 * counts[25, "L+E", v][0] / counts[25, "L+E", v][1]
        x1 = 100 * counts[25, "L+E+F", v][0] / counts[25, "L+E+F", v][1]
        ax.plot([i, i], [x0, x1], color="#a9b6be", lw=1.8, zorder=1)
        ax.scatter(i, x0, s=28, color=EARLY_COLOR, zorder=2, marker="o")
        ax.scatter(
            i, x1, s=28, color=LAST_COLOR, zorder=3, facecolors="none", linewidths=1.4
        )
    ax.set(
        title="c   Paired performance by volume, cap 25",
        xticks=range(len(vols)),
        xticklabels=[v.replace("vol_", "") for v in vols],
        xlabel="Validation volume",
        ylabel="Exact stop (%)",
        ylim=(0, 105),
        yticks=[0, 25, 50, 75, 100],
    )
    ax.grid(axis="y")
    handles = [
        Line2D(
            [0],
            [0],
            marker=MARKERS[a],
            color=COLORS[a],
            linestyle="none",
            markersize=5,
            label=LABELS[a],
        )
        for a in LABELS
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=3,
        fontsize=8.2,
        columnspacing=1.3,
        handletextpad=0.45,
    )
    save(fig, "performance")
    with (HERE / "figures" / "per-volume.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["volume", "cap", "arm", "successes", "starts", "exact_percent"])
        for (cap, arm, v), (k, n) in sorted(counts.items()):
            out.writerow([v, cap, arm, k, n, k / n * 100])


def diagnostics_figure(repo, assets, evidence):
    fig, (ax, bx) = plt.subplots(
        1,
        2,
        figsize=(6.65, 2.55),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.42]},
    )
    arms = ["history", "verified", "L", "L+E", "L+E+F"]
    visits, stops = [], []
    for arm in arms:
        selection = [q for q in evidence if q[1] == 25 and q[3] == arm]
        visits.append(sum(q[6] is not None for q in selection))
        stops.append(sum(q[4] == "success" for q in selection))
    y = np.arange(len(arms))
    ax.barh(y, visits, color="#dce3e7", height=0.6, label="Ever acquired expert")
    ax.barh(y, stops, color=[COLORS[k] for k in arms], height=0.6, label="Exact stop")
    ax.set(
        yticks=y,
        yticklabels=[
            "Classical",
            "Class. + Reserve",
            "Learned",
            "Learned + Res.",
            "LAST",
        ],
        xlim=(0, 2750),
        xlabel="Starts (of 4,288)",
        title="a   Exact stops / expert visits",
    )
    ax.invert_yaxis()
    ax.grid(axis="x")
    for i, (n, k) in enumerate(zip(visits, stops)):
        ax.text(
            n + 35, i, f"{k:,}" if n == k else f"{k:,}/{n:,}", fontsize=7, va="center"
        )
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    gaps = []
    for folder in (repo / "experiments" / "tables", assets / "tables"):
        for path in sorted(folder.glob("vol_*.npz")):
            with np.load(path) as z:
                mask = z["recorded"]
                p = z["pos"][mask]
                f = z["feats"][mask, 0]
                center = np.all(p == 0, axis=1)
                assert np.sum(center) == 1
                gaps.append(
                    (
                        path.stem,
                        float(f[center][0] - f[~center].max()),
                        folder == assets / "tables",
                    )
                )
    assert len(gaps) == 40 and sum(g[1] > 0 for g in gaps) == 39
    gaps.sort(key=lambda g: g[1])
    for i, (v, gap, held) in enumerate(gaps):
        bx.scatter(
            i + 1,
            gap,
            s=15,
            marker="D" if held else "o",
            color=LAST_COLOR if held else GRAY,
        )
    bx.axhline(0, color=EARLY_COLOR, lw=0.8, ls="--")
    bx.annotate(
        "vol_35",
        (1, gaps[0][1]),
        xytext=(6, 0.14),
        fontsize=8,
        arrowprops=dict(arrowstyle="-", color=EARLY_COLOR, lw=0.8),
    )
    bx.set(
        title="b   Expert score vs. strongest alternative",
        xlabel="Recorded volumes (sorted)",
        ylabel="Log sharpness difference",
        xlim=(0, 41),
        xticks=[1, 10, 20, 30, 40],
    )
    bx.grid(axis="y")
    bx.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color=GRAY,
                ls="none",
                label="Development",
                markersize=4,
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color=LAST_COLOR,
                ls="none",
                label="Fold 0",
                markersize=4,
            ),
        ],
        loc="upper left",
        fontsize=7.5,
    )
    save(fig, "diagnostics")
    with (HERE / "figures" / "sharpness-gaps.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["volume", "log_score_gap", "outer_fold"])
        writer.writerows(gaps)


def development_figure(repo):
    dev = json.loads((repo / "evidence/development/stopping.json").read_text())[
        "per_group"
    ]
    trans = json.loads((repo / "evidence/transfer/report-d.json").read_text())[
        "per_group"
    ]
    gr = ["G1", "G2", "G3"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.65, 2.6), layout="constrained")
    for i, g in enumerate(gr):
        x0, x1 = dev[g]["A"]["exact"], dev[g]["F"]["exact"]
        ax.plot([i, i], [x0, x1], color="#9fabaf", lw=2)
        ax.scatter(i, x0, color=EARLY_COLOR, s=29)
        ax.scatter(i, x1, color=LAST_COLOR, s=29)
        ax.text(i + 0.09, x0, f"{x0:.1f}", color=EARLY_COLOR, va="center", fontsize=8)
        ax.text(
            i + 0.09, x1 + 1.4, f"{x1:.1f}", color=LAST_COLOR, va="bottom", fontsize=8
        )
    ax.set(
        title="a   Suppress early STOP",
        xticks=range(3),
        xticklabels=gr,
        xlim=(-0.4, 2.55),
        ylim=(0, 60),
        yticks=[0, 20, 40, 60],
        ylabel="Exact stop (%)",
    )
    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                ls="none",
                color=EARLY_COLOR,
                label="Learned + Reserve",
            ),
            Line2D(
                [0], [0], marker="o", ls="none", color=LAST_COLOR, label="Full budget"
            ),
        ],
        fontsize=7.4,
        loc="lower right",
    )
    for i, g in enumerate(gr):
        for key, offset, clr, mark in [
            ("A", -0.18, EARLY_COLOR, "o"),
            ("B", 0, GRAY, "s"),
            ("C", 0.18, GREEN, "D"),
        ]:
            bx.scatter(i + offset, trans[g][key]["exact"], color=clr, marker=mark, s=25)
    bx.set(
        title="b   One CNN correction jump",
        xticks=range(3),
        xticklabels=gr,
        xlim=(-0.45, 2.45),
        ylim=(0, 60),
        yticks=[0, 20, 40, 60],
    )
    bx.legend(
        handles=[
            Line2D([0], [0], marker=m, color=c, ls="none", label=name, markersize=5)
            for m, c, name in [
                ("o", EARLY_COLOR, "Learned + Reserve"),
                ("s", GRAY, "Scratch CNN"),
                ("D", GREEN, "DeepFocus initialized"),
            ]
        ],
        fontsize=7.3,
        loc="lower right",
    )
    for a in (ax, bx):
        a.grid(axis="y")
        a.set_xlabel("Held-out acquisition-date group")
    save(fig, "development")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True, help="Extracted LAST repository")
    p.add_argument(
        "--replay-zip",
        type=Path,
        help="Original AFAS-candidate-v2.1.zip, only if missing frames",
    )
    a = p.parse_args()
    repo = a.repo.resolve()
    assets = repo / "src/last/assets"
    (HERE / "figures").mkdir(exist_ok=True)
    (HERE / "frames").mkdir(exist_ok=True)
    evidence = list(rows(assets / "episodes.jsonl.gz"))
    assert len(evidence) == 77184
    stats = json.loads((assets / "results.json").read_text())
    case = case_figure(assets, a.replay_zip)
    performance_figure(assets, stats, evidence)
    diagnostics_figure(repo, assets, evidence)
    development_figure(repo)
    files = [
        assets / "episodes.jsonl.gz",
        assets / "vol_20-traces.jsonl.gz",
        assets / "results.json",
        repo / "evidence/development/stopping.json",
        repo / "evidence/transfer/report-d.json",
    ]
    files.extend(sorted((repo / "experiments" / "tables").glob("vol_*.npz")))
    files.extend(sorted((assets / "tables").glob("vol_*.npz")))
    manifests = {
        str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }
    frame_files = {}
    for frame_id in case["frames"].values():
        path = HERE / "frames" / f"{frame_id}.png"
        frame_files[str(path.relative_to(HERE))] = {
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "pixel_sha256": hashlib.sha256(
                np.array(Image.open(path)).tobytes()
            ).hexdigest(),
        }
    (HERE / "figures" / "data-provenance.json").write_text(
        json.dumps({"inputs": manifests, "case": case, "frames": frame_files}, indent=2)
        + "\n"
    )
    print(
        "Generated four figures; frame pixels and per-volume success matched frozen evidence."
    )


if __name__ == "__main__":
    main()
