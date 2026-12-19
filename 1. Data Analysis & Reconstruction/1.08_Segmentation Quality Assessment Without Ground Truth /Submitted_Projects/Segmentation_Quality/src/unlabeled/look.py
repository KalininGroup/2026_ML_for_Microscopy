"""Look before measuring: the middle slice of a few ROIs with
every candidate's outline, its true Dice where ground truth exists, and its
rank from the last 'rank' run if there is one.

    python main.py look            all datasets
    python main.py look --only placenta

Only the shown slice of each image is read, so large volumes are quick.
"""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402

from .config import DATASETS  # noqa: E402
from .files import find_volumes, tiff_shape  # noqa: E402
from .metrics import dice  # noqa: E402
from .preprocessing.masks import read_mask  # noqa: E402
from .readmes import FOLDERS  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "figure.dpi": 100, "savefig.dpi": 130, "savefig.bbox": "tight"})
OUTLINE = "#E8A33D"   # candidate outline: orange, visible on grey images
TRUTH = "#3BA3D9"     # ground-truth outline: blue, dashed (told apart by line style too)
COLUMNS = 5


def slice_of(path, z):
    """One 2D slice of a 3D TIFF, reading only that page when possible."""
    with tifffile.TiffFile(path) as tif:
        if len(tif.pages) > 1 and tif.pages[0].ndim == 2:
            return np.squeeze(tif.pages[z].asarray())
        return np.squeeze(tif.asarray())[z]


def stretch(image):
    low, high = np.percentile(image, [1, 99])
    return np.clip((image.astype(np.float32) - low) / max(high - low, 1e-6), 0, 1)


def ranks(out, prefix):
    path = out / FOLDERS[prefix] / f"scores_{prefix}.csv"
    if not path.exists():
        return {}
    t = pd.read_csv(path)
    return dict(zip(t["file"], t["rank"]))


def show_3d(v, d, rank, path):
    """One figure: every candidate of ROI v on its middle slice."""
    z = tiff_shape(d["candidates"][0])[0] // 2
    image = stretch(slice_of(d["image"], z)) if d["image"] else None
    truth = read_mask(d["gt"]) if d["gt"] else None
    panels = []
    for f in d["candidates"]:
        quality = dice(read_mask(f), truth) if truth is not None else None
        panels.append((f, quality))
    if truth is not None:  # best true Dice first, so the eye can compare in order
        panels.sort(key=lambda p: -p[1])
    else:
        panels.sort(key=lambda p: rank.get(p[0].name, 1e9))
    n = len(panels) + (truth is not None)
    rows = math.ceil(n / COLUMNS)
    fig, axes = plt.subplots(rows, COLUMNS, figsize=(2.2 * COLUMNS, 2.45 * rows), squeeze=False,
                             layout="constrained")
    for ax in axes.ravel():
        ax.axis("off")
    cells = iter(axes.ravel())
    if truth is not None:
        ax = next(cells)
        if image is not None:
            ax.imshow(image, cmap="gray")
        ax.contour(truth[z], levels=[0.5], colors=TRUTH, linewidths=0.8, linestyles="--")
        ax.set_title("ground truth", loc="left")
    for f, quality in panels:
        ax = next(cells)
        if image is not None:
            ax.imshow(image, cmap="gray")
        ax.contour(slice_of(f, z) > 0, levels=[0.5], colors=OUTLINE, linewidths=0.7)
        title = f.stem.split("_pred_")[-1]
        title = f"pred {title}"
        if f.name in rank:
            title += f" · our rank {rank[f.name]}"
        if quality is not None:
            title += f"\ntrue Dice {quality:.2f}"
        ax.set_title(title, loc="left")
    fig.suptitle(f"{v}, slice {z}: orange = candidate outline"
                 + (", blue dashed = ground truth" if truth is not None else "")
                 + ("" if image is not None else " (no image found)"),
                 x=0.01, ha="left", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def look_3d(folder, out, prefix, extra=2):
    volumes = find_volumes(folder, prefix)
    if not volumes:
        return False
    folder_out = out / "look" / FOLDERS[prefix]
    folder_out.mkdir(parents=True, exist_ok=True)
    pick = [v for v, d in volumes.items() if d["gt"]]
    pick += [v for v, d in volumes.items() if not d["gt"]][:extra]
    rank = ranks(out, prefix)
    print(f"{DATASETS[prefix]['name']}: drawing {len(pick)} ROIs")
    for v in pick:
        show_3d(v, volumes[v], rank, folder_out / f"{v}.png")
    return True


CLASS_COLOURS = {1: "#E8A33D", 2: "#3BA3D9", 3: "#D9534F", 4: "#9B6FCF"}
CLASS_LINES = {1: "solid", 2: "dashed", 3: "dotted", 4: "dashdot"}  # not colour alone


def look_2d(folder, out, count=4):
    """Lamellae: a few images, one panel per label, classes drawn as outlines."""
    from .lamellae import unlabeled_qc as mq
    csv = mq.find_csv(folder, "data.csv")
    if csv is None:
        return False
    data = mq.Dataset(csv.parent)
    names = {1: "platinum (gis)", 2: "lamella", 3: "crack", 4: "vacuum"}
    key = None
    if mq.find_csv(csv.parent, "key.csv"):
        key = data.key().set_index(["image_id", "slot"])["origin"]
    folder_out = out / "look" / "lamellae"
    folder_out.mkdir(parents=True, exist_ok=True)
    ids = list(data.table.index)
    pick = [ids[round(i * (len(ids) - 1) / max(count - 1, 1))] for i in range(count)]
    print(f"lamellae: drawing {len(pick)} images")
    for image_id in pick:
        image, labels = stretch(data.image(image_id)), data.labels(image_id)
        reference = None
        if key is not None:
            reference = next(s for s in data.slots if key[image_id, s] == mq.REFERENCE)
        fig, axes = plt.subplots(1, len(labels), figsize=(2.6 * len(labels), 2.9), squeeze=False,
                                 layout="constrained")
        for ax, (s, lab) in zip(axes[0], labels.items()):
            ax.imshow(image, cmap="gray")
            for c, colour in CLASS_COLOURS.items():
                if (lab == c).any():
                    ax.contour(lab == c, levels=[0.5], colors=colour, linewidths=0.7,
                               linestyles=CLASS_LINES[c])
            title = f"label {s}"
            if reference is not None:
                quality = mq.mean_dice(mq.joint_counts(lab, labels[reference]))
                title += f"\n{key[image_id, s]}, Dice {quality:.2f}"
            ax.set_title(title, loc="left")
            ax.axis("off")
        handles = [plt.Line2D([], [], color=c, lw=1.5, ls=CLASS_LINES[k], label=names.get(k, str(k)))
                   for k, c in CLASS_COLOURS.items()]
        fig.legend(handles=handles, loc="outside lower left", ncol=4, frameon=False)
        fig.suptitle(f"{image_id}: outlines of each class", x=0.01, ha="left", fontsize=9)
        fig.savefig(folder_out / f"{image_id}.png")
        plt.close(fig)
    return True


def look(folder, out, only=None):
    found = False
    for name, prefix in (("vesicles", "CryoET"), ("placenta", "WL")):
        if only in (None, name):
            found |= look_3d(folder, out, prefix)
    if only in (None, "lamellae"):
        found |= look_2d(folder, out)
    return found
