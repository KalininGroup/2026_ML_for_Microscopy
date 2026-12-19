import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skimage.segmentation import find_boundaries

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from adaptive import choose, route

root = Path(__file__).parent
lock = json.loads((root / "locked.json").read_text())
metrics = [
    "precision",
    "recall",
    "f1",
    "split",
    "merge",
    "count_error",
    "area_w1",
    "diameter_w1",
    "coverage",
]
assoc = []
fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
for phase in ["development", "holdout"]:
    scores = pd.read_csv(root / (phase + ".csv"))
    feat = pd.read_csv(root / (phase + "_features.csv")).set_index("key")
    assert len(scores) == len(feat) * (11 if phase == "development" else 5)
    scores.groupby(["dataset", "method"])[metrics].mean().to_csv(
        root / (phase + "_means.csv")
    )
    for i, ds in enumerate(["SEM", "RG"]):
        f = feat[feat.dataset == ds]
        s = scores[scores.dataset == ds]
        w = s.pivot(index="key", columns="method", values="f1")
        a, b = ("A32", "fixed") if phase == "development" else ("A", "B")
        assoc.append(
            dict(
                phase=phase,
                dataset=ds,
                n=len(f),
                reliable=f.reliable.sum(),
                resolved_peak=f.frequency.notna().sum(),
                rho_length=f.scale.corr(f.diameter, method="spearman"),
                rho_wavelength=(1 / f.frequency).corr(f.diameter, method="spearman"),
                rho_density=f.density.corr(w[b] - w[a], method="spearman"),
            )
        )
        ax = axes[i, 0]
        color = "#156586" if phase == "development" else "#cd5429"
        ax.scatter(f.scale, f.diameter, c=color, label=phase, s=45)
        ax.scatter(
            f.scale[~f.reliable], f.diameter[~f.reliable], marker="x", s=24, c="white"
        )
        ax.set(
            xlabel="Correlation length (px)",
            ylabel="Median proxy diameter (px)",
            title=ds + "   /   image scale",
        )
        ax.legend(frameon=False)
        if phase == "holdout":
            ax = axes[i, 1]
            cols = ["A", "B", "C", "D", "switch_probe"]
            ax.plot(range(5), w[cols].T, color="#b5c5ce", lw=1)
            mean = w[cols].mean()
            ax.plot(range(5), mean, "o-", color="#125f64", lw=2)
            ax.set(
                xticks=range(5),
                xticklabels=["A", "B", "C", "D", "Forced rule"],
                ylabel="Boundary F1",
                title=ds + "   /   held-out groups",
            )
            for j, y in enumerate(mean):
                ax.annotate(
                    f"{y:.3f}",
                    (j, y),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    weight="bold",
                )
for ax in axes.flat:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.12)
fig.suptitle(
    "Exploratory groups   |   White crosses flag unreliable scale estimates",
    fontsize=15,
)
fig.savefig(root / "comparison.png", dpi=165)
pd.DataFrame(assoc).to_csv(root / "associations.csv", index=False)
fig, axes = plt.subplots(4, 5, figsize=(14, 11), layout="constrained")
for key, f in feat.iterrows():
    rows = scores[scores.key == key].set_index("method")
    rule = lock[f.dataset]
    c = choose(f, rule["cal"], rule["axis"])
    assert rows.loc["C", "setting"] == c and rows.loc["D", "setting"] == route(
        f, rule, c
    )
    folder = root / "maps" / key

    def read(name):
        return np.array(Image.open(folder / (name + ".png")))

    im = read("input")
    ref = read("reference") > 0
    assert ref.any()
    panels = [im]
    for m in ["A", "B", "D", "switch_probe"]:
        pred = skeletonize(find_boundaries(read(rows.loc[m, "setting"])))
        pred[:2] = pred[-2:] = False
        pred[:, :2] = pred[:, -2:] = False
        hit = pred & (ndi.distance_transform_edt(~ref) <= 2)
        miss = ref & (ndi.distance_transform_edt(~pred) > 2)
        assert np.isclose(hit.sum() / max(1, pred.sum()), rows.loc[m, "precision"])
        assert np.isclose(1 - miss.sum() / ref.sum(), rows.loc[m, "recall"])
        rgb = np.repeat((im // 2)[:, :, None], 3, axis=2)
        rgb[hit] = [62, 226, 162]
        rgb[pred & ~hit] = [255, 103, 50]
        rgb[miss] = [90, 177, 255]
        panels.append(rgb)
    selected = ["SEM3", "SEM11", "RG6", "RG39"]
    if key in selected:
        for j, (ax, panel) in enumerate(zip(axes[selected.index(key)], panels)):
            ax.imshow(panel, cmap="gray", interpolation="nearest")
            ax.axis("off")
            if j == 0:
                ax.set_title(key + "   /   input")
            else:
                m = ["A", "B", "D", "switch_probe"][j - 1]
                ax.set_title(
                    f"{'Forced' if j == 4 else m}   {rows.loc[m, 'setting']}   {rows.loc[m, 'f1']:.3f}",
                    fontsize=10,
                )
fig.suptitle(
    "Matched predictions in green   •   false in orange   •   missed in blue   |   F1 at 2 px"
)
fig.savefig(root / "examples.png", dpi=145)
