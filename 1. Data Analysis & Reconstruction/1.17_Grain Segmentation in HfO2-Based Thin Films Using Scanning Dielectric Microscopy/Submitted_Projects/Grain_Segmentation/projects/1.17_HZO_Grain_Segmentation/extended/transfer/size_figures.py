from pathlib import Path

import numpy as np
import pandas as pd
import tifffile as tf
from sizes import paired

t = Path(__file__).resolve().parent
d = t / "tables"
f = t / "figures"
f.mkdir(exist_ok=True)
C = ["Z Height", "Aux4", "Aux5"]


def save(frame, name):
    frame.to_csv(d / (name + ".csv"), index=False)


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#c6cfd5",
        "text.color": "#193348",
        "axes.labelcolor": "#193348",
        "xtick.color": "#45586a",
        "ytick.color": "#45586a",
        "axes.titleweight": "bold",
        "axes.titlepad": 9,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
    }
)
q = pd.read_csv(d / "sensitivity.csv").merge(
    pd.read_csv(d / "images.csv")[["image", "channel", "material", "position"]],
    on="image",
    validate="many_to_one",
)
if len(q) != 243 or q.duplicated(["image", "setting"]).any():
    raise ValueError("Expected 27 images and nine settings")
q["frame_shift"] = q.interior - q.D50
q["ratio"] = q.D50 / q.RMS
save(paired(q), "paired_spacing")
for keys in [["setting", "channel"], ["setting", "channel", "material"]]:
    save(
        q.groupby(keys)[
            [
                "D50",
                "IQR",
                "interior",
                "RMS",
                "regions",
                "density_per_10000",
                "frame_shift",
                "ratio",
            ]
        ]
        .median()
        .reset_index(),
        "by_" + "_".join(keys),
    )

M = ["legacy", "spacing_zero", "combination"]
pal = ["#1b587e", "#cb591b", "#008472"]
mc = ["#8796a2", "#7359ae", "#007c76"]
names = [
    "Legacy   (1, .12, 0)",
    "No spacing   (1.5, .20, 0)",
    "Nominal   (1.5, .20, 6)",
]


def layout(title, sub, h=7.6):
    fig, axes = plt.subplots(2, 3, figsize=(12, h))
    fig.subplots_adjust(
        left=0.075, right=0.975, bottom=0.10, top=0.76, hspace=0.49, wspace=0.27
    )
    fig.text(0.055, 0.939, title, fontsize=18, weight="bold")
    fig.text(0.055, 0.89, sub, fontsize=10.7)
    for ax in axes.flat:
        ax.grid(axis="y", color="#dfe6ea", linewidth=0.75)
    return fig, axes


def finish(fig, key, colors, labs):
    fig.legend(
        [Line2D([], [], color=c, lw=2.3, marker="o", ms=4) for c in colors],
        labs,
        ncol=3,
        loc="upper left",
        bbox_to_anchor=(0.05, 0.873),
        frameon=False,
    )
    fig.savefig(f / (key + ".png"), dpi=170)

    plt.close(fig)


fig, ax = layout(
    "How much does one setting move the distribution?",
    "HZO position 2 only   /   Each column varies one parameter while holding the other two at their nominal values.",
)
facts = [
    ("distance", "Spacing (px)", [5, 6, 7]),
    ("sigma", "Gaussian σ (px)", [1.25, 1.5, 1.75]),
    ("depth", "H-minima depth h", [0.16, 0.2, 0.24]),
]
rows = []
for j, (v, label, x) in enumerate(facts):
    for c, color in zip(C, pal):
        mask = (q.setting.str.startswith("local_" + v)) | (q.setting == "combination")
        a = q[mask & (q.channel == c)]
        l = a[a.image.str.startswith("HZO_P2")].sort_values(v)
        assert len(l) == 3
        for k, key in enumerate(["D50", "IQR"]):
            ax[k, j].plot(x, l[key], marker="o", ms=5, color=color, lw=2)
        w = a.pivot(index="image", columns=v, values="RMS")
        change = w.iloc[:, 2] - w.iloc[:, 0]
        rows.append(
            [
                c,
                v,
                *x,
                *l.D50,
                *l.IQR,
                l.D50.iloc[-1] - l.D50.iloc[0],
                change.min(),
                change.median(),
                change.max(),
            ]
        )
    for k in range(2):
        ax[k, j].set_xticks(x)
        ax[k, j].set_xlim(x[0] - 0.12 * (x[2] - x[0]), x[2] + 0.12 * (x[2] - x[0]))
        ax[k, j].set_ylim([(8, 13.5), (4.3, 7)][k])
    ax[0, j].set_title(label)
ax[0, 0].set_ylabel("Median diameter (px)")
ax[1, 0].set_ylabel("Diameter IQR (px)")
save(
    pd.DataFrame(
        rows,
        columns="channel parameter low center high D50_low D50_center D50_high IQR_low IQR_center IQR_high pilot_D50_change RMS_change_min RMS_change_median RMS_change_max".split(),
    ),
    "factor_effects",
)
finish(fig, "pilot_response", pal, C)
fig, ax = layout(
    "The 6 px spacing rule shifts both SDM distributions",
    "Top   /   Mean empirical CDF with equal weight per image.     Bottom   /   Each line follows the same field.     Settings show (σ, h, d).",
)
for j, c in enumerate(C):
    ax[0, j].set_title(c)
    ax[0, j].set_xlabel("Equivalent diameter (px)")
    ax[0, j].set_xlim(0, 25)
    ax[0, j].set_ylim(0, 1.02)
    ax[0, j].axvline(10, ls=":", color="#8095a1", lw=1)
    for m, color in zip(M, mc):
        sel = q[(q.setting == m) & (q.channel == c)]
        ds = []
        for r in sel.itertuples():
            path = (
                t / "maps" / r.image / "spacing_zero.tif"
                if m == M[1]
                else t
                / "maps"
                / r.image
                / ("labels.tif" if m == M[2] else "legacy.tif")
            )
            D = np.sort(
                2 * np.sqrt(np.unique(tf.imread(path), return_counts=True)[1] / np.pi)
            )
            assert np.isclose(np.median(D), r.D50)
            ds.append(D)
        xx = np.unique(np.r_[0, np.concatenate(ds)])
        ax[0, j].step(
            xx,
            np.mean(
                [np.searchsorted(y, xx, side="right") / len(y) for y in ds], axis=0
            ),
            where="post",
            color=color,
            lw=2,
        )
    ar = q[(q.channel == c) & q.setting.isin(M[1:])].pivot(
        index="image", columns="setting", values="D50"
    )[M[1:]]
    for y in ar.values:
        ax[1, j].plot([0, 1], y, color="#adc0cb", lw=1.1)
    for k in range(2):
        ax[1, j].scatter(np.full(9, k), ar.iloc[:, k], color=mc[k + 1], s=20, zorder=3)
    ax[1, j].set(
        xticks=[0, 1],
        xticklabels=["d = 0", "d = 6"],
        xlim=(-0.2, 1.2),
        ylim=(6.8, 13.6),
    )
    ax[1, j].set_title(
        "Paired median change   +%.2f px" % np.median(ar.iloc[:, 1] - ar.iloc[:, 0]),
        fontsize=11,
    )
ax[0, 0].set_ylabel("Fraction at or below D")
ax[1, 0].set_ylabel("Field D50 (px)")
finish(fig, "spacing_effect", mc, names)
fig, ax = layout(
    "Marker density and apparent material contrasts",
    "Top   /   Dashed curve is the exact RMS diameter at each density.     Bottom   /   Filled circles include the frame, open circles exclude it.",
)
for j, c in enumerate(C):
    ax[0, j].set_title(c)
    a = q[(q.channel == c) & q.setting.isin(M)]
    xx = np.geomspace(54, 430, 200)
    ax[0, j].plot(
        xx, 2 * np.sqrt(10000 / (np.pi * xx)), ls="--", color="#405665", lw=1.2
    )
    ax[0, j].set(xlim=(45, 440), ylim=(4, 16), xlabel="Retained markers per 10,000 px²")
    for k, m in enumerate(M):
        h = a[a.setting == m]
        ax[0, j].scatter(h.density_per_10000, h.D50, color=mc[k], s=26, alpha=0.84)
        r = (
            h.groupby("material")[["D50", "interior"]]
            .median()
            .loc[["HZO", "HfO2", "ZrO2"]]
        )
        x = np.arange(3) + 0.14 * (k - 1)
        ax[1, j].vlines(x, r.D50, r.interior, color=mc[k], lw=1.6)
        ax[1, j].scatter(x, r.D50, c=mc[k], s=36)
        ax[1, j].scatter(
            x, r.interior, facecolors="none", edgecolors=mc[k], lw=1.3, s=66
        )
    ax[1, j].set(
        xticks=[0, 1, 2],
        xticklabels=["HZO", "HfO₂", "ZrO₂"],
        ylim=(4.5, 14),
        xlim=(-0.45, 2.45),
    )
ax[0, 0].set_ylabel("Field D50 (px)")
ax[1, 0].set_ylabel("Material median D50 (px)")
finish(fig, "density_materials", mc, names)
