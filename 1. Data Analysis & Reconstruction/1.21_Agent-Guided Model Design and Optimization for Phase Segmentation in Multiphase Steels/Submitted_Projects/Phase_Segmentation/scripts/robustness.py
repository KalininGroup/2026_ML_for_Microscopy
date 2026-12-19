"""How a trained model holds up when the microscope changes (robustness; judging criterion).

Each validation image is changed the way an SEM image changes between sessions, the
trained model predicts the changed image, and the official scorer (mh3.metrics.score_set)
compares the prediction with the unchanged expert label:

    noise          fewer electrons per pixel (shorter dwell time, lower beam current):
                   Poisson shot noise, image * dose counts per pixel
    contrast       detector gain / contrast setting: intensities scaled around the image mean
    brightness     detector offset / brightness setting: a constant added
    defocus        a slightly defocused beam: Gaussian blur, sigma in pixels
    magnification  another pixel size: the image is resized by the factor, predicted, and the
                   labels are resized back to 512 x 512 (nearest neighbour)

Level 1.0 / 0 is the unchanged image, so every curve passes through the model's normal score.
CPU is enough (about 0.5 s per image). Random noise uses a fixed seed.

    export MH3_DATA=... MH3_SPLIT=data/splits/split_v2.json
    python scripts/robustness.py --model <unzipped weights folder> --out results/split_v2/robustness_b0.json \
        --figure figures/robustness_b0.png --examples figures/robustness_examples_b0.png
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mh3.data import load_pair, load_split  # noqa: E402
from mh3.metrics import error_map, score_set  # noqa: E402
from mh3.predict import colourise, load_model, predict  # noqa: E402

# (name, levels, axis label, the unchanged level)
PERTURBATIONS = [
    ("noise", [None, 200, 50, 20, 10, 5], "electrons per pixel (fewer = noisier)", None),
    ("contrast", [0.5, 0.7, 1.0, 1.4, 2.0], "contrast factor", 1.0),
    ("brightness", [-60, -30, 0, 30, 60], "brightness offset (grey levels)", 0),
    ("defocus", [0, 1, 2, 3, 4], "blur sigma (pixels)", 0),
    ("magnification", [0.5, 0.75, 1.0, 1.33, 2.0], "image scale factor", 1.0),
]
KEYS = ["iou_martensite", "iou_ferrite", "frac_mae_pp", "frac_err_pp", "boundary_err_rate", "interior_err_rate"]


def perturb(image, kind, level, rng):
    """image: HxW uint8. Returns the changed image (uint8), same size except for magnification."""
    x = image.astype(np.float64)
    if kind == "noise":
        if level is None:
            return image
        x = rng.poisson(x / 255.0 * level) / level * 255.0
    elif kind == "contrast":
        x = (x - x.mean()) * level + x.mean()
    elif kind == "brightness":
        x = x + level
    elif kind == "defocus":
        if level == 0:
            return image
        x = gaussian_filter(x, level)
    elif kind == "magnification":
        if level == 1.0:
            return image
        n = int(round(image.shape[0] * level))
        return np.asarray(Image.fromarray(image).resize((n, n), Image.BILINEAR))
    else:
        raise ValueError(kind)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def predict_back(model, cfg, image, shape):
    labels = predict(model, cfg, image)
    if labels.shape != shape:
        labels = np.asarray(Image.fromarray(labels.astype(np.uint8)).resize(shape[::-1], Image.NEAREST))
    return labels


def run(model_dir, split_path, seed=0):
    model, cfg = load_model(model_dir)
    ids = load_split(split_path)["val"]
    pairs = {sid: load_pair(sid) for sid in ids}
    gts = {sid: m for sid, (_, m) in pairs.items()}
    out = {"model": os.path.basename(os.path.normpath(model_dir)), "fields": len(ids), "seed": seed, "results": {}}
    for kind, levels, label, clean in PERTURBATIONS:
        rows = []
        for level in levels:
            rng = np.random.default_rng(seed)
            preds = {sid: predict_back(model, cfg, perturb(im, kind, level, rng), im.shape) for sid, (im, _) in pairs.items()}
            s = score_set(preds, gts)
            rows.append({"level": level, **{k: float(s[k]) for k in KEYS}})
            print(f"{kind:13s} {str(level):>5s}  IoU_m {s['iou_martensite']:.4f}  frac_mae {s['frac_mae_pp']:.2f} pp", flush=True)
        out["results"][kind] = {"axis": label, "clean_level": clean, "rows": rows}
    return out, model, cfg, pairs


def plot_curves(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, grid, line = "#1f1f29", "#dcdce4", "#3B2BA8"
    kinds = list(res["results"])
    fig, axes = plt.subplots(2, len(kinds), figsize=(3.0 * len(kinds), 5.6), sharey="row")
    for j, kind in enumerate(kinds):
        r = res["results"][kind]
        lv = [row["level"] for row in r["rows"]]
        xs = list(range(len(lv)))
        ticks = ["clean" if v == r["clean_level"] else str(v) for v in lv]
        for i, (key, name) in enumerate([("iou_martensite", "martensite IoU"), ("frac_mae_pp", "fraction error, pp")]):
            ax = axes[i, j]
            ys = [row[key] for row in r["rows"]]
            ci = lv.index(r["clean_level"])
            ax.axhline(ys[ci], color="#9a9aa8", lw=1, ls="--", zorder=1)
            ax.plot(xs, ys, color=line, lw=2, marker="o", ms=6, zorder=3)
            ax.plot([ci], [ys[ci]], marker="o", ms=9, mfc="white", mec=line, mew=2, zorder=4)
            ax.set_xticks(xs, ticks, fontsize=9, color=ink)
            ax.tick_params(colors=ink, labelsize=9, length=0)
            ax.grid(axis="y", color=grid, lw=0.6)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if j == 0:
                ax.set_ylabel(name, color=ink, fontsize=10)
            if i == 0:
                ax.set_title(kind, color=ink, fontsize=11, fontweight="bold")
            else:
                ax.set_xlabel(r["axis"], color=ink, fontsize=9)
    axes[1, 0].set_ylim(bottom=0)
    fig.suptitle(f"How B0 holds up when the microscope changes ({res['fields']} validation fields; "
                 "dashed line and open circle = unchanged image)", color=ink, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_examples(model, cfg, pairs, sid, path, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sid = next(k for k in pairs if str(k) == str(sid))
    im, gt = pairs[sid]
    cases = [("unchanged", "noise", None), ("10 electrons/px", "noise", 10), ("contrast × 0.5", "contrast", 0.5),
             ("blur σ = 3 px", "defocus", 3), ("scale × 0.5", "magnification", 0.5)]
    fig, axes = plt.subplots(3, len(cases), figsize=(2.6 * len(cases), 8.0))
    for j, (title, kind, level) in enumerate(cases):
        x = perturb(im, kind, level, np.random.default_rng(seed))
        pred = predict_back(model, cfg, x, im.shape)
        shown = x if x.shape == im.shape else np.asarray(Image.fromarray(x).resize(im.shape[::-1], Image.BILINEAR))
        for i, pic in enumerate([shown, colourise(pred), error_map(im, pred, gt)]):
            axes[i, j].imshow(pic, cmap="gray" if i == 0 else None, vmin=0, vmax=255)
            axes[i, j].set_xticks([]), axes[i, j].set_yticks([])
        axes[0, j].set_title(title, fontsize=11)
    for i, name in enumerate(["image given to B0", "B0 prediction", "errors"]):
        axes[i, 0].set_ylabel(name, fontsize=11)
    fig.suptitle(f"Validation field {sid}. Errors: red = missed martensite, blue = false martensite", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="unzipped weights folder (weights.pt + config.json)")
    ap.add_argument("--split", default=os.environ.get("MH3_SPLIT", "data/splits/split_v2.json"))
    ap.add_argument("--out", required=True, help="JSON with every score per perturbation and level")
    ap.add_argument("--figure", default=None, help="curves figure (PNG)")
    ap.add_argument("--examples", default=None, help="example figure (PNG)")
    ap.add_argument("--example-field", type=int, default=101)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    res, model, cfg, pairs = run(a.model, a.split, a.seed)
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    if a.figure:
        plot_curves(res, a.figure)
    if a.examples:
        plot_examples(model, cfg, pairs, a.example_field, a.examples, a.seed)
    print(f"wrote {a.out} in {res['seconds']} s")


if __name__ == "__main__":
    main()
