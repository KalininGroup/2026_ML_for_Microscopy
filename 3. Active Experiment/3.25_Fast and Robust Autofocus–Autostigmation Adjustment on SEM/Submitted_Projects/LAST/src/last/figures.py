"""Shared presentation figures computed from the packaged evidence.

Every plotted value is derived here from ``episodes.jsonl.gz`` (through ``last.reporting``)
or from the saved development reports; nothing is typed in by hand. Data functions use only
the standard library, so the notebook can call them on any recent Python. Drawing needs
matplotlib. Run ``python -m last.figures OUTPUT_DIR`` to write SVG, PDF, PNG, the plotted
values as JSON/CSV and a manifest. The development panel reads ``evidence/`` from a repository
checkout, so run this module from the checkout (``PYTHONPATH=src``), not from an installed wheel.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from .evidence import BASELINE, read_records
from .protocol import ASSETS, sha256
from .reporting import check_summary, summarize

REPOSITORY = ASSETS.parents[2]
DEVELOPMENT_STOPPING = REPOSITORY / "evidence/development/stopping.json"
TRANSFER_REPORT = REPOSITORY / "evidence/transfer/report-d.json"

PRIMARY_ARMS = ("history", "verified", "L", "L+E", "L+E+F")
LABELS = {
    "history": "Classical",
    "verified": "Classical + Reserve",
    "L": "Learned",
    "L+E": "Learned + Reserve",
    "L+E+F": "LAST",
}
COLORS = {
    "history": "#8c8c8c",
    "verified": "#5f5f5f",
    "L": "#9ecae1",
    "L+E": "#3a7dbf",
    "L+E+F": "#d4561c",
}
CAPS = (25, 50)


def percent(numerator: int, denominator: int) -> float:
    return round(float(Fraction(100 * numerator, denominator)), 2)


def primary_arms(summary: dict) -> list[dict]:
    """Exact stop (volume-weighted), pooled counts and mean paid scans per arm and cap."""
    rows = []
    for cap in CAPS:
        for arm in PRIMARY_ARMS:
            entry = summary["caps"][str(cap)][arm]
            rows.append(
                dict(
                    cap=cap,
                    arm=arm,
                    label=LABELS[arm],
                    exact_volume_percent=entry["exact_volume_percent"],
                    exact_pooled_percent=entry["exact_pooled_percent"],
                    successes=entry["outcomes"].get("success", 0),
                    starts=entry["starts"],
                    mean_scans=round(entry["mean_scans"], 2),
                    target_visited=entry["ever"],
                )
            )
    return rows


def paired_volumes(records: dict, cap: int = 25) -> list[dict]:
    """Learned + Reserve versus LAST on each validation volume, matched by start."""
    by_volume = defaultdict(list)
    for (volume, record_cap, start, arm), record in records.items():
        if record_cap == cap and arm == "L+E":
            by_volume[volume].append((record, records[volume, cap, start, "L+E+F"]))
    rows = []
    for volume, pairs in sorted(by_volume.items()):
        early = sum(e.outcome == "success" for e, _ in pairs)
        full = sum(f.outcome == "success" for _, f in pairs)
        rows.append(
            dict(
                volume=volume,
                cap=cap,
                starts=len(pairs),
                early_percent=percent(early, len(pairs)),
                last_percent=percent(full, len(pairs)),
                gains=sum(
                    f.outcome == "success" and e.outcome != "success" for e, f in pairs
                ),
                losses=sum(
                    e.outcome == "success" and f.outcome != "success" for e, f in pairs
                ),
                extra_mean_scans=round(
                    sum(f.charges - e.charges for e, f in pairs) / len(pairs), 2
                ),
            )
        )
    return rows


def visits_and_stops(records: dict) -> list[dict]:
    """Each arm's own path: stopped at the target, visited it without stopping, or never."""
    counts = defaultdict(lambda: defaultdict(int))
    for (_, cap, _, arm), record in records.items():
        if arm not in PRIMARY_ARMS:
            continue
        if record.outcome == "success":
            kind = "stopped_at_target"
        elif record.first_visit is not None:
            kind = "visited_not_stopped"
        else:
            kind = "never_visited"
        counts[cap, arm][kind] += 1
    rows = []
    for cap in CAPS:
        for arm in PRIMARY_ARMS:
            found = counts[cap, arm]
            starts = sum(found.values())
            rows.append(
                dict(
                    cap=cap,
                    arm=arm,
                    label=LABELS[arm],
                    starts=starts,
                    **{
                        kind: found[kind]
                        for kind in (
                            "stopped_at_target",
                            "visited_not_stopped",
                            "never_visited",
                        )
                    },
                )
            )
    return rows


def development_groups() -> dict:
    """Date-group table replays: early versus full budget, and the CNN jump comparison."""
    if not DEVELOPMENT_STOPPING.is_file():
        raise FileNotFoundError(
            f"{DEVELOPMENT_STOPPING} not found: the figures need a repository checkout "
            "with evidence/, not an installed wheel"
        )
    stopping = json.loads(DEVELOPMENT_STOPPING.read_bytes())
    transfer = json.loads(TRANSFER_REPORT.read_bytes())
    groups = sorted(stopping["per_group"])
    return dict(
        cap=25,
        groups=groups,
        early_percent=[stopping["per_group"][g]["A"]["exact"] for g in groups],
        full_percent=[stopping["per_group"][g]["F"]["exact"] for g in groups],
        early_group_mean=stopping["means"]["A"]["exact"],
        full_group_mean=stopping["means"]["F"]["exact"],
        transfer_reference_percent=[
            transfer["per_group"][g]["A"]["exact"] for g in groups
        ],
        transfer_scratch_percent=[
            transfer["per_group"][g]["B"]["exact"] for g in groups
        ],
        transfer_pretrained_percent=[
            transfer["per_group"][g]["C"]["exact"] for g in groups
        ],
        transfer_means={
            name: transfer["means"][arm]["exact"]
            for name, arm in (("reference", "A"), ("scratch", "B"), ("pretrained", "C"))
        },
        promoted=transfer["promoted"],
    )


def figure_data() -> dict:
    """All plotted values, after checking the recomputed summary against results.json."""
    records = read_records()
    summary = summarize()
    check_summary(summary)
    return dict(
        primary_arms=primary_arms(summary),
        paired=summary["paired"],
        paired_volumes=paired_volumes(records),
        visits_and_stops=visits_and_stops(records),
        development=development_groups(),
    )


def _style():
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "last",
            "pdf.fonttype": 42,
            "figure.dpi": 100,
        }
    )


def plot_primary_arms(data: dict):
    """Exact stop and mean paid scans for the five primary arms at both caps."""
    import matplotlib.pyplot as plt

    _style()
    rows = data["primary_arms"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained")
    width = 0.38
    for panel, (key, title, unit) in zip(
        axes,
        (
            ("exact_volume_percent", "Exact stop at expert setting", "%"),
            ("mean_scans", "Mean paid scans per start", "scans"),
        ),
    ):
        for offset, cap in zip((-width / 2, width / 2), CAPS):
            values = [row[key] for row in rows if row["cap"] == cap]
            positions = [i + offset for i in range(len(PRIMARY_ARMS))]
            bars = panel.bar(
                positions,
                values,
                width,
                color=[COLORS[a] for a in PRIMARY_ARMS],
                alpha=1.0 if cap == 25 else 0.45,
                edgecolor="white",
                linewidth=0.5,
                label=f"cap {cap}",
            )
            for bar, value in zip(bars, values):
                panel.text(
                    bar.get_x() + bar.get_width() / 2,
                    value,
                    f"{value:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.5,
                )
        panel.set_xticks(range(len(PRIMARY_ARMS)))
        panel.set_xticklabels(
            [LABELS[a].replace(" + ", "\n+ ") for a in PRIMARY_ARMS], fontsize=7
        )
        panel.set_title(title, loc="left")
        panel.set_ylabel(unit)
    fig.supxlabel(
        "Solid: cap 25. Light: cap 50. Exact stop weights the eight fold-0 volumes equally; "
        "scans pool 4,288 starts per cap.",
        fontsize=6.5,
        color="#444444",
    )
    return fig


def plot_success_cost(data: dict):
    """Exact stop against mean paid scans, with the matched early-to-full-budget step."""
    import matplotlib.pyplot as plt

    _style()
    rows = {(r["cap"], r["arm"]): r for r in data["primary_arms"]}
    fig, ax = plt.subplots(figsize=(4.6, 3.3), layout="constrained")
    for arm in PRIMARY_ARMS:
        points = [rows[cap, arm] for cap in CAPS]
        ax.plot(
            [p["mean_scans"] for p in points],
            [p["exact_volume_percent"] for p in points],
            color=COLORS[arm],
            linewidth=0.8,
            alpha=0.6,
        )
        for point, filled in zip(points, (True, False)):
            ax.scatter(
                point["mean_scans"],
                point["exact_volume_percent"],
                s=30,
                color=COLORS[arm] if filled else "white",
                edgecolor=COLORS[arm],
                linewidth=1.2,
                zorder=3,
            )
        right = arm == "L+E+F"
        ax.annotate(
            LABELS[arm],
            (points[0]["mean_scans"], points[0]["exact_volume_percent"]),
            xytext=(6 if right else -6, 0),
            textcoords="offset points",
            ha="left" if right else "right",
            va="center",
            fontsize=7,
            color=COLORS[arm],
        )
    pair = data["paired"]["25:L+E+F:L+E"]
    early, full = rows[25, "L+E"], rows[25, "L+E+F"]
    ax.annotate(
        "",
        (full["mean_scans"], full["exact_volume_percent"]),
        (early["mean_scans"], early["exact_volume_percent"]),
        arrowprops=dict(arrowstyle="->", color="#222222", linewidth=0.8),
    )
    ax.text(
        early["mean_scans"] - 0.5,
        full["exact_volume_percent"],
        f"Same starts, cap 25:\n+{pair['exact_delta_points']:.2f} points\n"
        f"+{pair['extra_scans']:.2f} scans\n{pair['gains']} gains, {pair['losses']} losses",
        fontsize=6.5,
        ha="right",
        va="center",
    )
    ax.set_xlabel("Mean paid scans per start")
    ax.set_ylabel("Exact stop (%)")
    ax.set_title("Success and its scan cost (filled: cap 25, open: cap 50)", loc="left")
    ax.set_xlim(6, 52)
    ax.set_ylim(0, 78)
    return fig


def plot_paired_volumes(data: dict):
    """Per-volume exact stop for Learned + Reserve and LAST on the same starts."""
    import matplotlib.pyplot as plt

    _style()
    rows = data["paired_volumes"]
    fig, ax = plt.subplots(figsize=(4.6, 3.0), layout="constrained")
    for i, row in enumerate(rows):
        ax.plot(
            [row["early_percent"], row["last_percent"]],
            [i, i],
            color="#bbbbbb",
            linewidth=1.5,
            zorder=1,
        )
        ax.scatter(row["early_percent"], i, color=COLORS["L+E"], s=24, zorder=2)
        ax.scatter(row["last_percent"], i, color=COLORS["L+E+F"], s=24, zorder=2)
        ax.text(
            101,
            i,
            f"+{row['gains']} / -{row['losses']}   +{row['extra_mean_scans']:.2f}",
            va="center",
            fontsize=6.5,
        )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row["volume"] for row in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Exact stop on the volume's starts (%)")
    ax.text(101, -0.9, "gains / losses   extra scans", fontsize=6.5, color="#444444")
    ax.scatter([], [], color=COLORS["L+E"], s=24, label="Learned + Reserve")
    ax.scatter([], [], color=COLORS["L+E+F"], s=24, label="LAST")
    fig.legend(loc="outside lower center", ncols=2, fontsize=7, frameon=False)
    ax.set_title("Same starts per volume, cap 25", loc="left")
    return fig


def plot_visits_and_stops(data: dict):
    """Whether each arm's own path reached the expert setting, and whether it stopped there."""
    import matplotlib.pyplot as plt

    _style()
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 2.4), sharey=True, layout="constrained"
    )
    kinds = (
        ("stopped_at_target", "Stopped at target", "#2b2b2b"),
        ("visited_not_stopped", "Visited, did not stop there", "#a6a6a6"),
        ("never_visited", "Never acquired target", "#e3e3e3"),
    )
    for ax, cap in zip(axes, CAPS):
        rows = [r for r in data["visits_and_stops"] if r["cap"] == cap]
        left = [0.0] * len(rows)
        for kind, label, color in kinds:
            values = [100 * r[kind] / r["starts"] for r in rows]
            ax.barh(
                range(len(rows)),
                values,
                left=left,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                label=label,
            )
            left = [a + b for a, b in zip(left, values)]
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r["label"] for r in rows])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of 4,288 starts (pooled, %)")
        ax.set_title(f"Cap {cap}", loc="left")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncol=3,
        fontsize=6.5,
    )
    return fig


def plot_development(data: dict):
    """Development date groups: stopping rule effect and the CNN jump comparison."""
    import matplotlib.pyplot as plt

    _style()
    dev = data["development"]
    groups = dev["groups"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), layout="constrained")
    width = 0.36
    ax = axes[0]
    for offset, key, arm, label in (
        (
            -width / 2,
            "early_percent",
            "L+E",
            f"Early stop (mean {dev['early_group_mean']:.2f})",
        ),
        (
            width / 2,
            "full_percent",
            "L+E+F",
            f"Full budget (mean {dev['full_group_mean']:.2f})",
        ),
    ):
        ax.bar(
            [i + offset for i in range(len(groups))],
            dev[key],
            width,
            color=COLORS[arm],
            label=label,
        )
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylabel("Exact stop (%)")
    ax.set_title("Development date groups: stopping rule, cap 25", loc="left")
    ax.set_ylim(0, 62)
    ax.legend(fontsize=7)
    ax = axes[1]
    width = 0.26
    means = dev["transfer_means"]
    for offset, key, color, label in (
        (
            -width,
            "transfer_reference_percent",
            COLORS["L+E"],
            f"Early-stop reference (mean {means['reference']:.2f})",
        ),
        (
            0.0,
            "transfer_scratch_percent",
            "#b9b9b9",
            f"CNN jump, scratch (mean {means['scratch']:.2f})",
        ),
        (
            width,
            "transfer_pretrained_percent",
            "#6e6e6e",
            f"CNN jump, DeepFocus (mean {means['pretrained']:.2f})",
        ),
    ):
        ax.bar(
            [i + offset for i in range(len(groups))],
            dev[key],
            width,
            color=color,
            label=label,
        )
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_title("CNN jump at scan 3, cap 25 (not promoted)", loc="left")
    ax.set_ylim(0, 62)
    ax.legend(fontsize=6.5)
    return fig


FIGURES = {
    "primary-arms": plot_primary_arms,
    "success-cost": plot_success_cost,
    "paired-volumes": plot_paired_volumes,
    "visits-and-stops": plot_visits_and_stops,
    "development": plot_development,
}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render_all(output: Path) -> dict:
    """Write every figure in SVG, PDF and PNG plus the plotted data and a manifest."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True)
    data = figure_data()
    for name, plot in FIGURES.items():
        fig = plot(data)
        fig.savefig(output / f"{name}.svg", metadata={"Date": None})
        fig.savefig(output / f"{name}.pdf", metadata={"CreationDate": None})
        fig.savefig(output / f"{name}.png", dpi=300, facecolor="white")
        plt.close(fig)
    with (output / "figure-data.json").open("x", encoding="utf-8") as target:
        json.dump(data, target, indent=2)
        target.write("\n")
    for key in ("primary_arms", "paired_volumes", "visits_and_stops"):
        write_csv(output / f"{key.replace('_', '-')}.csv", data[key])
    sources = [BASELINE, ASSETS / "results.json", DEVELOPMENT_STOPPING, TRANSFER_REPORT]
    manifest = dict(
        generator="python -m last.figures",
        sources={
            path.relative_to(REPOSITORY).as_posix(): sha256(path) for path in sources
        },
        aggregation={
            "exact_volume_percent": "success share per volume, averaged over the eight fold-0 volumes",
            "exact_pooled_percent": "successes over all 4,288 starts of a cap",
            "mean_scans": "paid scans (charges) averaged over all starts of a cap",
            "paired_volumes": "Learned + Reserve (L+E) and LAST (L+E+F) on identical starts, cap 25",
            "visits_and_stops": "target visit from each arm's own recorded path (first_visit), not the original classical path",
            "development": "table-twin replays on development date groups (evidence/development, evidence/transfer)",
        },
        arm_labels=LABELS,
        figures=sorted(FIGURES),
    )
    with (output / "manifest.json").open("x", encoding="utf-8") as target:
        json.dump(manifest, target, indent=2)
        target.write("\n")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="New directory for the figures")
    args = parser.parse_args(argv)
    render_all(args.output)
    print(f"Wrote {len(FIGURES)} figures to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
