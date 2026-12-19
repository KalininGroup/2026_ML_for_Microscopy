import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile as tif
from skimage.segmentation import find_boundaries

root = Path(__file__).resolve().parent
project = Path(sys.argv[1]).resolve()
tables = root / "tables"
figs = root / "figures"
figs.mkdir(exist_ok=True)
df = pd.read_csv(tables / "images.csv")
channels = ["Z Height", "Aux4", "Aux5"]
materials = ["HZO", "HfO2", "ZrO2"]
colors = ["#17628c", "#b95927", "#187e69"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": "#152b41",
    }
)


def save(fig, name):
    fig.savefig(figs / (name + ".png"), dpi=170, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def read(r, kind):
    if kind == "signal":
        path = (
            project.parents[1]
            / "2026_SKKU_Hackathon"
            / "Hackathon"
            / r.material
            / f"Position {r.position}"
            / "SDM"
            / r.source
        )
        return tif.imread(path)
    return tif.imread(root / "maps" / r.image / (kind + ".tif"))


def overlay(r, kind="boundaries"):
    signal = read(r, "signal").astype(float)
    lo, hi = np.percentile(signal, [1, 99])
    rgb = np.repeat(np.clip((signal - lo) / (hi - lo), 0, 1)[:, :, None], 3, axis=2)
    mask = read(r, kind)
    edge = find_boundaries(mask) if kind == "legacy" else mask > 0
    rgb[edge] = 0.25 * rgb[edge] + 0.75 * np.array([1, 0.34, 0.06])
    return rgb


for kind, title, note in [
    (
        "overlay",
        "Candidate partitions",
        "Orange contours over each independently scaled signal  •  numbers give region counts",
    ),
    (
        "frequency",
        "Boundary stability",
        "Near-boundary votes within 1 px across seven settings  •  dark = 0/7, yellow = 7/7",
    ),
    (
        "uncertainty",
        "Flagged pixels",
        "Pink = partial votes or area below 16 px²  •  numbers give flagged pixel fractions",
    ),
]:
    fig, axes = plt.subplots(3, 9, figsize=(20, 7.8))
    fig.subplots_adjust(
        wspace=0.055, hspace=0.22, top=0.81, bottom=0.03, left=0.055, right=0.99
    )
    fig.text(0.055, 0.95, title, weight="bold", size=19)
    fig.text(0.055, 0.902, note, size=12)
    for i, r in enumerate(df.itertuples()):
        ax = axes.flat[i]
        if kind == "overlay":
            ax.imshow(overlay(r), interpolation="nearest")
        elif kind == "frequency":
            ax.imshow(read(r, kind), cmap="viridis", vmin=0, vmax=1)
        else:
            ax.imshow(
                np.where(
                    (read(r, kind) > 0)[:, :, None], [239, 85, 129], [17, 33, 53]
                ).astype("uint8")
            )
        ax.set_xticks([])
        ax.set_yticks([])
        if i % 9 == 0:
            ax.set_ylabel(r.material, weight="bold", size=14)
        suffix = (
            f"  {r.uncertain_fraction:.1%}"
            if kind == "uncertainty"
            else f"  {r.regions}"
            if kind == "overlay"
            else ""
        )
        ax.set_title(f"P{r.position}  {r.channel}" + suffix, size=10, weight="bold")
    save(fig, kind)

regions = pd.read_csv(tables / "regions.csv").merge(
    df[["image", "material", "channel", "position"]]
)
fig, axes = plt.subplots(
    3, 3, figsize=(12, 8), sharex=True, sharey=True, layout="constrained"
)
bins = np.geomspace(1, regions.area_px2.max() + 1, 31)
for i, m in enumerate(materials):
    for j, c in enumerate(channels):
        ax = axes[i, j]
        for p in (1, 2, 3):
            values = regions[
                (regions.material == m)
                & (regions.channel == c)
                & (regions.position == p)
            ].area_px2
            ax.hist(
                values,
                bins=bins,
                weights=np.ones(len(values)) / len(values),
                histtype="step",
                lw=1.6,
                color=colors[p - 1],
                label=f"P{p}",
            )
        ax.set_xscale("log")
        ax.set_title(m + "   /   " + c, loc="left", weight="bold")
axes[0, 0].legend(frameon=False)
fig.supxlabel("Candidate area (px²)  •  logarithmic bins")
fig.supylabel("Fraction of regions per bin")
fig.suptitle("Area distributions including frame contacts", weight="bold")
save(fig, "areas")

fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
for ax, (col, title) in zip(
    axes.flat,
    [
        ("regions", "Candidate regions"),
        ("area_px2_median", "Median area (px²)"),
        ("uncertain_fraction", "Flagged fraction"),
        ("iou_min", "Lowest exact boundary IoU"),
    ],
):
    for i, m in enumerate(materials):
        for j, c in enumerate(channels):
            y = df[(df.material == m) & (df.channel == c)][col].to_numpy()
            x = i * 4 + j
            box = ax.boxplot(
                y,
                positions=[x],
                widths=0.65,
                patch_artist=True,
                medianprops={"color": "black"},
            )
            box["boxes"][0].set_facecolor(colors[j])
            box["boxes"][0].set_alpha(0.35)
            ax.scatter(
                x + np.array([-0.12, 0, 0.12]), y, color=colors[j], s=22, zorder=4
            )
    ax.set_xticks([1, 5, 9], materials)
    ax.set_title(title, loc="left", weight="bold")
    ax.grid(axis="y", alpha=0.15)
fig.suptitle(
    "Within each folder, left to right: Z Height  /  Aux4  /  Aux5     •     Each dot is one field",
    weight="bold",
)
save(fig, "boxplots")

fig, axes = plt.subplots(3, 4, figsize=(12, 9.5), layout="constrained")
for i, col in enumerate(["uncertain_fraction", "border_fraction", "removed_fraction"]):
    pool = df[df.channel == "Aux4"] if i == 2 else df
    r = pool.loc[pool[col].idxmax()]
    flags = read(r, "uncertainty") > 0
    candidates = [
        (flags[y : y + 64, x : x + 64].sum(), y, x)
        for y in range(0, 193, 16)
        for x in range(0, 193, 16)
        if i != 1 or y == 0
    ]
    _, y, x = max(candidates)
    for ax, arr in zip(
        axes[i], [read(r, "signal"), overlay(r, "legacy"), overlay(r), flags]
    ):
        ax.imshow(arr[y : y + 64, x : x + 64], cmap="gray", interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[i, 0].set_ylabel(
        f"{r.material} P{r.position}  {r.channel}\nrow {y}, col {x}", weight="bold"
    )
    axes[i, 1].set_xlabel(
        ["Most flagged pixels", "Highest border fraction", "Strongest Aux4 thinning"][i]
        + " (field)"
    )
for ax, t in zip(
    axes[0], ["Signal", "Legacy boundaries", "Refined boundaries", "Flagged pixels"]
):
    ax.set_title(t, weight="bold")
fig.suptitle("Review cases  •  64 × 64 px crops  •  zero-based origins", weight="bold")
save(fig, "cases")

cols = [
    "legacy_regions",
    "raw_markers",
    "regions",
    "nearest_px_median",
    "area_px2_median",
    "diameter_px_median",
    "border_fraction",
    "uncertain_fraction",
    "removed_fraction",
    "iou_min",
    "iou_median",
    "distance_span",
    "depth_span",
    "sigma_span",
]
for group in [["channel"], ["material", "channel"], ["position", "channel"]]:
    df.groupby(group)[cols].median().to_csv(tables / ("_".join(group) + "_medians.csv"))
