"""Read archived scores and maps. No segmentation or fitting."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import sobel

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent
src = out.parent / "external_validation" / "results"
data = pd.read_csv(src / "metrics.csv")
assert len(data) == 180 and data.groupby(["dataset", "image"]).size().eq(6).all()
positive = data[data.ref_pixels > 0].copy()
methods = ["A", "B", "C", "d0", "d3", "d9"]
colors = ["#156589", "#c05a26", "#04795e"]


def read(ds, key, name):
    return np.asarray(Image.open(src / "maps" / ds / key / (name + ".png")))


def export(frame, name):
    frame.to_csv(out / (name + ".csv"), index=False, float_format="%.8g")


features = []
for (ds, key), group in data.groupby(["dataset", "image"]):
    im = read(ds, key, "input").astype(float)
    ref = read(ds, key, "reference") > 0
    dist = ndi.distance_transform_edt(~ref) if ref.any() else np.full(im.shape, np.inf)
    inside = dist > 4
    inside[:4] = inside[-4:] = False
    inside[:, :4] = inside[:, -4:] = False
    smooth = ndi.gaussian_filter(im, 1.5)
    gradient = sobel(smooth)
    local = gradient[inside].mean()
    residual = im - ndi.gaussian_filter(im, 1)

    def mad(a):
        return np.median(np.abs(a - np.median(a)))

    width = np.ptp(np.percentile(im, [5, 95]))
    by = group.set_index("method")
    row = dict(
        dataset=ds,
        image=key,
        pixels=im.size,
        range90=width,
        boundary_density=ref.mean(),
        inside_gradient=local,
        boundary_gradient=gradient[ref].mean() if ref.any() else np.nan,
        inside_residual_mad=mad(residual[inside]),
        residual_ratio=mad(residual) / width,
        proxy_diameter=np.sqrt(
            4 * np.mean(np.bincount(read(ds, key, "proxy").ravel())[1:]) / np.pi
        ),
        coverage_A=by.loc["A", "coverage"],
        delta_CA=by.loc["C", "f1"] - by.loc["A", "f1"],
    )
    row["gradient_ratio"] = row["boundary_gradient"] / local
    for m in "ABC":
        row["markers_10k_" + m] = by.loc[m, "markers"] * 10000 / im.size
        row["pred_density_" + m] = by.loc[m, "pred_pixels"] / im.size
    features.append(row)
features = pd.DataFrame(features)
export(features, "field_diagnostics")
summary = []
pairs = []
correlations = []
for ds, g in positive.groupby("dataset"):
    f = features[(features.dataset == ds) & features.delta_CA.notna()]
    for col in [
        "range90",
        "residual_ratio",
        "markers_10k_C",
        "coverage_A",
        "boundary_density",
        "gradient_ratio",
        "inside_residual_mad",
        "proxy_diameter",
    ]:
        x = f[col]
        y = f.delta_CA
        leave = [x.drop(i).corr(y.drop(i), method="spearman") for i in x.index]
        correlations.append(
            dict(
                dataset=ds,
                feature=col,
                median=x.median(),
                rho=x.corr(y, method="spearman"),
                loo_min=min(leave),
                loo_max=max(leave),
            )
        )
    for m in methods:
        h = g[g.method == m].sort_values("f1")
        rec = dict(
            dataset=ds, method=m, n=len(h), worst=h.image.iloc[0], best=h.image.iloc[-1]
        )
        for col in [
            "precision",
            "recall",
            "f1",
            "vi_split",
            "vi_merge",
            "count_error",
            "count_bias",
            "count",
            "coverage",
            "ari",
            "rotated_f1",
        ]:
            rec[col] = h[col].mean()
            for q, label in zip(
                [0, 0.25, 0.5, 0.75, 1], ["min", "q25", "median", "q75", "max"]
            ):
                rec[col + "_" + label] = h[col].quantile(q)
        summary.append(rec)
    for before, after in [
        ("B", "C"),
        ("A", "C"),
        ("B", "d0"),
        ("d0", "d3"),
        ("d0", "C"),
        ("C", "d9"),
    ]:
        a = g[g.method == before].set_index("image")
        b = g[g.method == after].set_index("image")
        diff = b.select_dtypes("number") - a.select_dtypes("number")
        fewer = diff["count"] < 0
        pairs.append(
            dict(
                dataset=ds,
                change=before + " to " + after,
                n=len(a),
                fewer=fewer.sum(),
                fewer_without_gain=(fewer & (diff.f1 <= 0)).sum(),
                wins=(diff.f1 > 0).sum(),
                **diff[
                    [
                        "precision",
                        "recall",
                        "f1",
                        "vi_split",
                        "vi_merge",
                        "count_error",
                        "count",
                    ]
                ]
                .mean()
                .to_dict(),
            )
        )
export(pd.DataFrame(summary), "quality")
export(pd.DataFrame(pairs), "contrasts")
export(pd.DataFrame(correlations), "associations")
export(data, "per_image")
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titleweight": "bold",
    }
)


def save(fig, name):
    fig.savefig(out / (name + ".png"), dpi=165, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained", sharey=True)
for i, (ds, g) in enumerate(positive.groupby("dataset")):
    for j, col in enumerate(["precision", "recall", "f1"]):
        ax = axes[i, j]
        w = g.pivot(index="image", columns="method", values=col)[list("ABC")]
        ax.plot(range(3), w.T, color="#c1cbd2", alpha=0.65, lw=0.8)
        for k, m in enumerate("ABC"):
            ax.scatter(np.full(len(w), k), w[m], s=13, color=colors[k], alpha=0.75)
            ax.text(
                k,
                1.02,
                f"{w[m].mean():.3f}",
                ha="center",
                color=colors[k],
                weight="bold",
            )
        ax.plot(range(3), w.mean(), color="#192e43", lw=2, marker="D", ms=5)
        ax.set(
            ylim=(-0.02, 1.11),
            xlim=(-0.35, 2.35),
            xticks=[0, 1, 2],
            xticklabels=["A", "B", "C"],
        )
        ax.grid(axis="y", alpha=0.16)
        if i == 0:
            ax.set_title(col.capitalize())
        if j == 0:
            ax.set_ylabel(f"{ds}  •  {len(w)} fields")
fig.suptitle(
    "Boundary agreement within 2 px   |   Each line follows one field, diamonds show means",
    fontsize=14,
)
save(fig, "quality")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
for ax, (ds, g) in zip(axes, positive.groupby("dataset")):
    for m, color in zip("ABC", colors):
        a = g[g.method == m]
        ax.scatter(a.vi_split, a.vi_merge, s=24, color=color, alpha=0.52)
        ax.scatter(
            a.vi_split.mean(),
            a.vi_merge.mean(),
            s=100,
            color=color,
            marker="D",
            label=m,
            edgecolor="black",
        )
    ax.set(title=ds, xlabel="Split VI (bits)", ylabel="Merge VI (bits)")
    ax.legend(ncol=3, frameon=False)
    ax.grid(alpha=0.15)
fig.suptitle(
    "Proxy partition errors   |   Lower is better on both axes   •   diamonds show means"
)
save(fig, "tradeoff")
for ds, g in positive.groupby("dataset"):
    fig, axes = plt.subplots(6, 4, figsize=(10, 14), layout="constrained")
    for j, m in enumerate("ABC"):
        h = g[g.method == m].sort_values("f1")
        for k, idx in enumerate([-1, 0]):
            r = h.iloc[idx]
            ax = axes[2 * j + k]

            def load(name):
                return read(ds, r.image, name)

            im = load("input")
            err = np.repeat((im // 4)[:, :, None], 3, axis=2)
            for name, color in [
                ("matched", [62, 226, 162]),
                ("false", [255, 103, 50]),
                ("missed", [90, 177, 255]),
            ]:
                err[load(m + "_" + name) > 0] = color
            ids = load(m + "_labels")
            palette = np.random.default_rng(117).integers(
                50, 240, (int(ids.max()) + 1, 3), dtype=np.uint8
            )
            palette[0] = [15, 28, 44]
            for panel, arr in zip(ax, [im, load("reference_band"), palette[ids], err]):
                panel.imshow(arr, cmap="gray", interpolation="nearest")
                panel.set_xticks([])
                panel.set_yticks([])
            ax[0].set_ylabel(
                f"{m}  {'best' if k == 0 else 'worst'}  ·  {r.image}\nF1 {r.f1:.4f}",
                weight="bold",
            )
    for ax, t in zip(
        axes[0], ["Input", "Reference band", "Predicted IDs", "Boundary errors"]
    ):
        ax.set_title(t)
    fig.suptitle(
        ds + "   |   Green: matched   •   orange: false   •   blue: missed", fontsize=14
    )
    save(fig, ds + "_extremes")
fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
for i, (ds, g) in enumerate(positive.groupby("dataset")):
    for j, m in enumerate("ABC"):
        h = g[g.method == m]
        r = h.loc[(h.f1 - h.f1.median()).abs().idxmin()]
        folder = src / "maps" / ds / r.image
        im = read(ds, r.image, "input")
        rgb = np.repeat((im // 2)[:, :, None], 3, axis=2)
        for tag, color in [
            ("matched", [62, 226, 162]),
            ("false", [255, 103, 50]),
            ("missed", [90, 177, 255]),
        ]:
            rgb[read(ds, r.image, m + "_" + tag) > 0] = color
        ax = axes[i, j]
        ax.imshow(rgb, interpolation="nearest")
        ax.axis("off")
        ax.set_title(f"{ds} {r.image}   /   {m}   /   F1 {r.f1:.3f}")
fig.suptitle(
    "Fields nearest each method’s median F1   |   Green matched, orange false, blue missed"
)
save(fig, "typical")
fig, axes = plt.subplots(4, 4, figsize=(12, 12), layout="constrained")
for i, (ds, key) in enumerate(
    [("TBM", "23"), ("TBM", "30"), ("UO2", "T1"), ("UO2", "D2")]
):
    im = read(ds, key, "input")
    axes[i, 0].imshow(im, cmap="gray")
    axes[i, 0].set_title(ds + "  " + key)
    for j, m in enumerate("ABC", 1):
        rgb = np.repeat((im // 2)[:, :, None], 3, axis=2)
        for tag, color in [
            ("matched", [62, 226, 162]),
            ("false", [255, 103, 50]),
            ("missed", [90, 177, 255]),
        ]:
            rgb[read(ds, key, m + "_" + tag) > 0] = color
        score = positive.query("dataset==@ds and image==@key and method==@m").f1.item()
        axes[i, j].imshow(rgb, interpolation="nearest")
        axes[i, j].set_title(f"{m}   /   F1 {score:.3f}")
    for ax in axes[i]:
        ax.axis("off")
fig.suptitle(
    "Same-field comparisons   |   Green matched, orange false, blue missed", fontsize=15
)
save(fig, "same_field")
