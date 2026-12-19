"""Usage: python review.py RUN_DIRECTORY. Uses only completed maps and scores."""

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.segmentation import find_boundaries

out = Path(sys.argv[1])
figs = out / "figures"
figs.mkdir(exist_ok=True)
data = pd.read_csv(out / "metrics.csv")
data.loc[data.ref_pixels == 0, ["lost_fraction", "gained_fraction"]] = np.nan
valid = data[data.ref_pixels > 0].copy()
valid.drop(columns="image").groupby(["dataset", "method"]).describe().stack(
    level=0, future_stack=True
).to_csv(out / "positive_summary.csv")
paired = []
for ds, group in valid.groupby("dataset"):
    for metric in ["precision", "recall", "f1", "ari", "vi_split", "vi_merge"]:
        wide = group.pivot(index="image", columns="method", values=metric)
        for ctrl in ["A", "B", "d0"]:
            delta = wide.C - wide[ctrl]
            paired.append(
                dict(
                    dataset=ds,
                    metric=metric,
                    contrast="C-" + ctrl,
                    n=len(delta),
                    mean=delta.mean(),
                    median=delta.median(),
                    q25=delta.quantile(0.25),
                    q75=delta.quantile(0.75),
                    positive=(delta > 0).sum(),
                    negative=(delta < 0).sum(),
                )
            )
pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
colors = ["#1b577c", "#d66637", "#118574"]
fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
for line, (ds, g) in enumerate(valid.groupby("dataset")):
    avg = g.groupby("method").mean(numeric_only=True)
    ax = axes[line, 0]
    for metric, color in zip(["precision", "recall", "f1"], colors):
        ax.plot(
            [0, 3, 6, 9],
            avg.loc[["d0", "d3", "C", "d9"], metric],
            "-o",
            label=metric,
            color=color,
        )
    ax.set(
        ylim=(0, 1),
        xticks=[0, 3, 6, 9],
        xlabel="Minimum spacing (px)",
        ylabel=ds + "   /   image mean",
    )
    ax.legend(frameon=False, ncol=3, fontsize=8)
    ax = axes[line, 1]
    for j, m in enumerate("ABC"):
        ax.bar(
            np.arange(4) + 0.24 * (j - 1),
            avg.loc[m, ["precision", "recall", "f1", "coverage"]],
            0.23,
            color=colors[j],
            label=m,
        )
    ax.set(
        xticks=range(4),
        xticklabels=["Precision", "Recall", "F1", "Coverage"],
        ylim=(0, 1.12),
    )
    ax.legend(frameon=False, ncol=3)
    ax = axes[line, 2]
    w = g.pivot(index="image", columns="method", values="f1")
    for key, r in w.iterrows():
        ax.plot(list("ABC"), r[list("ABC")], color="#58728d", alpha=0.45, lw=1)
    ax.plot(list("ABC"), w[list("ABC")].mean(), "-o", color="#b44d21", lw=3)
    ax.set(ylim=(0, 1), ylabel="F1 per image")
    for ax in axes[line]:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
for ax, t in zip(
    axes[0], ["Spacing only", "Method comparison", "Paired fields and mean"]
):
    ax.set_title(t, weight="bold", loc="left")
fig.suptitle(
    "Boundary agreement within 2 px   |   TBM 20 crops   •   UO₂ 9 positive windows",
    fontsize=16,
)
fig.savefig(figs / "comparison.png", dpi=155)
plt.close(fig)


def read(folder, name):
    return np.asarray(Image.open(folder / (name + ".png")))


def tint(image, mask, color):
    rgb = np.repeat(image[:, :, None], 3, axis=2)
    rgb[mask] = color
    return rgb


def palette(labels):
    rgb = np.random.default_rng(117).integers(
        60, 235, size=(labels.max().item() + 1, 3), dtype=np.uint8
    )
    rgb[0] = [15, 28, 44]
    return rgb[labels]


def sheet(rows, headings, path, width=242):
    canvas = Image.new(
        "RGB",
        (len(headings) * (width + 6) + 10, len(rows) * (width + 33) + 10),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(
        str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), 14
    )
    for i, (tag, arrays) in enumerate(rows):
        for j, (title, arr) in enumerate(zip(headings, arrays)):
            x, y = 8 + j * (width + 6), 6 + i * (width + 33)
            draw.text(
                (x, y),
                tag + "  " + title if j == 0 else title,
                fill="#183448",
                font=font,
            )
            im = Image.fromarray(arr)
            scale = width / max(im.size)
            im = im.resize(
                tuple(round(v * scale) for v in im.size), Image.Resampling.NEAREST
            )
            canvas.paste(im, (x, y + 24))
    canvas.save(path)


def folder_for(ds, key):
    return out / "maps" / ds / str(key)


for ds, key in (
    data[["dataset", "image"]].drop_duplicates().itertuples(index=False, name=None)
):
    folder = folder_for(ds, key)
    im = read(folder, "input")
    ref = read(folder, "reference") > 0
    rows = []
    for m in "ABC":
        labels = read(folder, m + "_labels")
        hit, false, miss, seeds = [
            read(folder, m + "_" + s) > 0
            for s in ["matched", "false", "missed", "markers"]
        ]
        error = tint(im // 3, hit, [45, 225, 164])
        error[false] = [255, 92, 55]
        error[miss] = [81, 174, 255]
        rows.append(
            (
                m,
                [
                    im,
                    tint(im, ref, [60, 214, 255]),
                    palette(labels),
                    tint(im, hit | false, [255, 120, 40]),
                    error,
                    tint(im, ndi.binary_dilation(seeds), [255, 40, 130]),
                ],
            )
        )
    sheet(
        rows,
        [
            "Input",
            "Reference",
            "Label IDs",
            "Prediction",
            "Hit / false / miss",
            "Markers",
        ],
        folder / "review.png",
        max(im.shape),
    )
    lost = read(folder, "lost_d0_to_6") > 0
    png = tint(im // 2, ref, [62, 193, 245])
    png[ndi.binary_dilation(lost)] = [255, 60, 35]
    Image.fromarray(png).save(folder / "loss_overlay.png")

examples = []
for ds, g in valid.groupby("dataset"):
    for mode in ["split", "merge"]:
        rows = []
        for method in "ABC":
            subset = g[g.method == method].sort_values("vi_" + mode, ascending=False)
            selected = False
            for key in subset.image:
                folder = folder_for(ds, key)
                gt = read(folder, "proxy")
                lab = read(folder, method + "_labels")
                main, other = (gt, lab) if mode == "split" else (lab, gt)
                good = (main > 0) & (other > 0)
                stride = int(other.max()) + 1
                ids, n = np.unique(
                    main[good].astype("int64") * stride + other[good],
                    return_counts=True,
                )
                overlap = pd.DataFrame(
                    dict(obj=ids // stride, partner=ids % stride, pixels=n)
                )
                top = (
                    overlap.sort_values("pixels", ascending=False).groupby("obj").nth(1)
                )
                if top.empty:
                    continue
                obj = int(top.loc[top.pixels.idxmax(), "obj"])
                region = main == obj
                y, x = np.nonzero(region)
                crop = np.s_[
                    max(0, y.min() - 8) : y.max() + 9, max(0, x.min() - 8) : x.max() + 9
                ]
                im = read(folder, "input")
                marked = tint(im, find_boundaries(region), [255, 100, 20])
                rows.append(
                    (
                        method + " " + key,
                        [marked[crop], palette(gt)[crop], palette(lab)[crop]],
                    )
                )
                examples.append(
                    dict(
                        dataset=ds,
                        mode=mode,
                        method=method,
                        image=key,
                        object_id=obj,
                        second_overlap_px=int(top.pixels.max()),
                    )
                )
                selected = True
                break
        if rows:
            sheet(
                rows,
                ["Selected outline", "Proxy interiors", "Predicted IDs"],
                figs / (ds + "_" + mode + ".png"),
                300,
            )
pd.DataFrame(examples).to_csv(out / "examples.csv", index=False)
manifest = json.loads((out / "manifest.json").read_bytes())
manifest["review_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
