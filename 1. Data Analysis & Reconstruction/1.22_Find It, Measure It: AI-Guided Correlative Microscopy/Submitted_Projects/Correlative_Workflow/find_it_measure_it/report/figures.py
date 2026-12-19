"""Report figures in PNG and SVG, with identical bytes on every run."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter

from find_it_measure_it.core import Channel, format_number
from find_it_measure_it.report.json_output import STATES

# For annotations only: importing the report at runtime would create a cycle.
if TYPE_CHECKING:
    from find_it_measure_it.features import Feature
    from find_it_measure_it.pipeline import Context

# Validated reference palette: the first three categorical colors pass in all pairs, including color blindness.
SERIES = "#257de0"
CATEGORICAL = ("#257de0", "#f47230", "#00b894")
TEXT, TEXT2, GRID, EMPTY = "#191919", "#666666", "#e6e6e6", "#ffffff"
# Pits and disks, scratches, and the regions of a class: never more than three groups in a panel.
KIND_COLOR = {"pit": 0, "disk": 0, "scratch": 1, "region": 2, "domain": 2, "filament": 2}
# No time, no version and with fixed ids: the bytes only change if the data changes.
RC = {
    "svg.hashsalt": "find_it_measure_it",
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "text.color": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
}


class AxisNumberFormatter(ScalarFormatter):
    """Axis numbers via format_number, with the decimals that ScalarFormatter chooses for the ticks."""

    def __call__(self, x, pos=None):
        s = super().__call__(x, pos)
        return format_number(x, len(s.split(".")[1]) if "." in s else 0) if s else s


def _save(fig: Figure, folder: Path, name: str, section: str, caption: str) -> dict:
    for axis in (e for ax in fig.axes for e in (ax.xaxis, ax.yaxis)):
        if type(axis.get_major_formatter()) is ScalarFormatter:  # fixed labels (states, bands) remain
            axis.set_major_formatter(AxisNumberFormatter())
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=150, metadata={"Software": None})
    fig.savefig(folder / f"{name}.svg", metadata={"Date": None, "Creator": None})
    return {
        "name": name,
        "section": section,
        "png": f"figures/{name}.png",
        "svg": f"figures/{name}.svg",
        "caption": caption,
    }


def states(by_state: dict[str, int]) -> Figure:
    """Count of conclusions per state: one series, horizontal bars with the number at the tip."""
    n = [by_state[s] for s in STATES]
    fig = Figure(figsize=(4.5, 1.8), layout="constrained")
    ax = fig.add_subplot()
    y = np.arange(len(n))[::-1]
    ax.barh(y, n, color=SERIES, height=0.6)
    for yi, ni in zip(y, n):
        ax.text(ni, yi, f" {ni}", va="center", color=TEXT)
    ax.set_yticks(y, STATES)
    ax.set_xlabel("conclusions in the ledger")
    ax.set_xlim(0, max(n) * 1.15 + 1)
    return fig


def materials(mat: dict, px_um: tuple[float, float]) -> Figure:
    """One panel per class: the class in the series color, the others in gray, no data in white."""
    label_map = np.asarray(mat["labels"])
    ext = (0, label_map.shape[1] * px_um[1], label_map.shape[0] * px_um[0], 0)
    k = len(mat["classes"])
    fig = Figure(figsize=(2.2 * k, 2.4), layout="constrained")
    for i, class_name in enumerate(mat["classes"]):
        ax = fig.add_subplot(1, k, i + 1)
        img = np.where(label_map < 0, 0, np.where(label_map == i, 2, 1))
        colors = np.array([[1.0, 1.0, 1.0], [0.9, 0.9, 0.9], [0x25 / 255, 0x7D / 255, 0xE0 / 255]])
        ax.imshow(colors[img], extent=ext, interpolation="nearest")
        ax.set_title(
            f"{class_name}: {format_number(100 * (label_map == i).sum() / max((label_map >= 0).sum(), 1), 1)}%",
            color=TEXT,
        )
        ax.set_xlabel("x (µm)")
        if i == 0:
            ax.set_ylabel("y (µm)")
    return fig


def features(fs: list[Feature], channels: dict[str, Channel]) -> Figure:
    """One panel per channel with features: the channel image in gray and the contour of each feature, color by type."""
    by_channel = {}
    for f in fs:
        by_channel.setdefault(f.channel, []).append(f)
    k = len(by_channel)
    fig = Figure(figsize=(2.6 * k, 2.8), layout="constrained")
    for i, (name, items) in enumerate(sorted(by_channel.items())):
        c = channels[name]
        img = c.data if c.data.ndim == 2 else c.data.sum(axis=2)
        v = img[np.isfinite(img)]
        lo, hi = np.percentile(v, (2, 98)) if v.size else (0.0, 1.0)
        ext = (0, img.shape[1] * c.px_um[1], img.shape[0] * c.px_um[0], 0)
        ax = fig.add_subplot(1, k, i + 1)
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, extent=ext, interpolation="nearest")
        kinds = sorted({f.kind for f in items}, key=lambda t: (KIND_COLOR[t], t))  # the name breaks ties: fixed order
        for t in kinds:
            color = CATEGORICAL[KIND_COLOR[t]]
            for f in items:
                if f.kind == t:
                    ax.contour(
                        f.mask.astype(float), levels=[0.5], colors=color, linewidths=1.0, extent=ext, origin="upper"
                    )
            ax.plot([], [], color=color, lw=1.5, label=f"{t} ({sum(1 for f in items if f.kind == t)})")
        ax.set_title(name, color=TEXT)
        ax.set_xlabel("x (µm)")
        ax.legend(loc="lower left", fontsize=7, frameon=True, framealpha=0.85)
    return fig


def geometry(bands: list[dict]) -> Figure:
    """Ratio r ÷ ceiling per band, with the interval, for our height and the saved one: single axis."""
    ap = [f for f in bands if f["applies"]]
    x = np.arange(len(ap))
    fig = Figure(figsize=(4.5, 2.6), layout="constrained")
    ax = fig.add_subplot()
    for j, (key, name) in enumerate((("ours", "quadrant height"), ("saved", "saved height"))):
        y = [f[f"ratio_{key}"] for f in ap]
        lo = [f[f"ratio_{key}"] - f[f"interval_{key}"][0] for f in ap]
        hi = [f[f"interval_{key}"][1] - f[f"ratio_{key}"] for f in ap]
        ax.errorbar(
            x + (j - 0.5) * 0.15, y, yerr=[lo, hi], fmt="o", ms=5, color=CATEGORICAL[j], lw=1.5, capsize=0, label=name
        )
    ax.set_xticks(x, [f"{format_number(f['band_um'][0])} to {format_number(f['band_um'][1])} µm" for f in ap])
    ax.set_ylim(0, 1)
    ax.axhline(1, color=GRID, lw=1)
    ax.set_ylabel("r ÷ ceiling")
    ax.set_xlabel("band")
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    return fig


def plan(steps: list[dict]) -> Figure | None:
    """Cumulative cost of the plan at each step; without finite cost, no figure."""
    c = [p["cumulative_cost_s"] for p in steps]
    if not c or not np.isfinite(c).any():
        return None
    fig = Figure(figsize=(4.5, 2.4), layout="constrained")
    ax = fig.add_subplot()
    ax.step(np.arange(1, len(c) + 1), c, where="post", color=SERIES, lw=2)
    ax.set_xlabel("plan step")
    ax.set_ylabel("cumulative cost (s)")
    ax.set_ylim(bottom=0)
    return fig


def contrast(bands: list[dict]) -> Figure | None:
    """Proportions of R² per response and band: composition only, relief only, and shared, stacked."""
    ap = [f for f in bands if f["applies"] is not False]
    if not ap:
        return None
    parts = (("unique_composition", "composition only"), ("unique_relief", "relief only"), ("shared", "shared"))
    fig = Figure(figsize=(5.0, 0.5 * len(ap) + 1.2), layout="constrained")
    ax = fig.add_subplot()
    y = np.arange(len(ap))[::-1]
    base = np.zeros(len(ap))
    for j, (key, name) in enumerate(parts):
        v = np.array([max(f[key], 0.0) for f in ap])
        ax.barh(y, v, left=base, color=CATEGORICAL[j], height=0.6, label=name, edgecolor=EMPTY, linewidth=1)
        base += v
    ax.set_yticks(
        y,
        [f"{f['response']}, {format_number(f['band_um'][0])} to {format_number(f['band_um'][1])} µm" for f in ap],
    )
    ax.set_xlabel("R² share")
    fig.legend(loc="outside upper left", ncol=3, fontsize=7, frameon=False)
    return fig


def generate(ctx: Context, rel: dict, folder: Path) -> list[dict]:
    """Figures of each section that has data, from the maps in ctx and the count in rel; relative paths."""
    res = ctx.results
    done = []
    with rc_context(RC):
        done.append(
            _save(
                states(rel["summary"]["by_state"]),
                folder,
                "states",
                "uncertainty",
                "Conclusions in the ledger by state.",
            )
        )
        mat = res["materials"]
        done.append(
            _save(
                materials(mat, ctx.scene.channels[mat["channel"]].px_um),
                folder,
                "materials",
                "materials",
                f"Classes in {mat['channel']}: the class in blue, the others in gray, no data in white.",
            )
        )
        estimates, grid = res["state"], ctx.cfg.state.grid
        done.append(
            _save(
                materials(
                    {"labels": estimates["class_name"], "classes": estimates["classes"]}, ctx.scene.channels[grid].px_um
                ),
                folder,
                "state",
                "materials",
                f"Class per pixel on the {grid} grid, after channel fusion; each pixel state has the ceiling "
                f'"{estimates["ceiling"]}".',
            )
        )
        if res["feature_objects"]:
            done.append(
                _save(
                    features(res["feature_objects"], ctx.scene.channels),
                    folder,
                    "features",
                    "features",
                    "Features detected on each channel; the color indicates the type and the legend, the count.",
                )
            )
        if "bands" in res["geometry"]:
            done.append(
                _save(
                    geometry(res["geometry"]["bands"]),
                    folder,
                    "geometry",
                    "geometry",
                    "Agreement with AFM by band (r ÷ ceiling), with interval, for both heights.",
                )
            )
        for name, fig, section, caption_text in (
            ("plan", plan(res["plan"]["plan"]), "plan", "Cumulative cost of the measurement plan, step by step."),
            ("contrast", contrast(res["contrast"]["bands"]), "contrast", "R² shares for each response, by scale band."),
        ):
            if fig is not None:
                done.append(_save(fig, folder, name, section, caption_text))
    return done
