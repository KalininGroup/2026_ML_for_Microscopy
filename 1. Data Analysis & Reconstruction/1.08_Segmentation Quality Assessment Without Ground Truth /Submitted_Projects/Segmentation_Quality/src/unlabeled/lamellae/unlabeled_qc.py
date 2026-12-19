#!/usr/bin/env python3
"""
Unlabeled QC: segmentation quality assessment without ground truth
================================================================

NOTE: in this repository, `python main.py` uses this file only for shared
helpers (reading the dataset, edge maps, Dice between labels, grouping images
by lamella, confidence intervals). The lamella ranking and its quality alarm
are in find_proofread.py. The random-forest scorer described below is the
earlier stand-alone version; main.py does not use it.

Scores candidate segmentations of cryo-FIB lamella SEM images, ranks the
candidates of each image and lists the ones an expert should check first.

How it works
------------
1. Measure simple cues for every candidate (no ground truth involved):
     agreement       mean Dice with the other candidates of the same image
     edge_alignment  do label borders coincide with edges in the SEM image?
     n_specks        number of tiny isolated fragments
     missed_dark     dark pixels next to the labelled area left unlabelled
     spill           labelled pixels that are as bright as the background
2. A random forest learns how these cues relate to the true quality, defined
   as the mean Dice with the proofread label. Two models are trained: "mixed"
   (one candidate is the proofread label) and "predictions" (models only).
3. Evaluation is cross-validated by lamella: images of the same lamella never
   appear in both the training and the test fold.

Usage
-----
    python unlabeled_qc.py evaluate DATA_DIR
    python unlabeled_qc.py predict  NEW_DATA_DIR --model DATA_DIR/unlabeled_results/model.joblib

Without arguments it runs "evaluate" on the folder containing this script.
DATA_DIR must contain data.csv and the extracted images; "evaluate" also needs
key.csv. Input files are never modified.

Requirements: numpy pandas scipy scikit-learn matplotlib tifffile imagecodecs
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy import ndimage as ndi
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
CLASSES = {1: "GIS", 2: "lamella", 3: "crack/hole", 4: "vacuum"}  # 0 = background
COLORS = ["black", "orange", "limegreen", "red", "gold"]
N_CLASSES = 5
REFERENCE = "proofread"

# Cue name -> +1 if high values are good, -1 if low values are good
CUES = {"agreement": +1, "edge_alignment": +1, "n_specks": -1,
        "missed_dark": -1, "spill": -1}
IMAGE_CUES = [c for c in CUES if c != "agreement"]
FEATURES = list(CUES) + [f"{c}_rel" for c in CUES]

SPECK_FRACTION = 0.0005   # fragments below this fraction of the image are specks
MIN_CLASS_FRACTION = 3e-5  # classes smaller than this in both labels (about 50
                           # pixels here) are ignored when averaging Dice
NEAR_PX, RING_PX = 10, 40  # border zone and background ring widths (pixels)
SAME_LAMELLA = 0.80       # fingerprint correlation above which images match
THUMB = (128, 192)        # fingerprint size (rows, columns)
POOR_DICE = 0.85          # candidates below this true quality count as "poor"
SEED = 0


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------
def find_csv(folder, name):
    """Return the shallowest file called `name` below `folder`, or None."""
    hits = [p for p in folder.rglob("*.csv") if p.name.lower() == name]
    return min(hits, key=lambda p: len(p.parts)) if hits else None


class Dataset:
    """Table of images and candidates, with paths resolved on this computer."""

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        if not self.folder.is_dir():
            sys.exit(f"ERROR: folder not found: {self.folder}")
        csv = find_csv(self.folder, "data.csv")
        if csv is None:
            sys.exit(f"ERROR: data.csv not found in {self.folder}")
        self.table = pd.read_csv(csv).set_index("image_id")
        self.slots = [c[len("label_"):] for c in self.table if c.startswith("label_")]
        if len(self.slots) < 2:
            sys.exit("ERROR: data.csv needs at least two label_* columns")
        self.root, self.skip = self._locate(self.table["image"].iloc[0])

    def _locate(self, example):
        """Find the folder the relative paths start from, tolerating up to
        two missing leading folders (depends on how the zip was extracted)."""
        parts = Path(example).parts
        for hit in self.folder.rglob(parts[-1]):
            for skip in range(min(3, len(parts))):
                tail = parts[skip:]
                if hit.parts[-len(tail):] == tail:
                    return Path(*hit.parts[:-len(tail)]), skip
        sys.exit(f"ERROR: images not found (looked for {example}).\n"
                 "Has data.zip been extracted into this folder?")

    def path(self, image_id, column):
        return self.root.joinpath(*Path(self.table.at[image_id, column]).parts[self.skip:])

    def image(self, image_id):
        img = np.squeeze(tifffile.imread(self.path(image_id, "image"))).astype(np.float32)
        return img[..., :3].mean(axis=-1) if img.ndim == 3 else img

    def labels(self, image_id):
        out = {}
        for s in self.slots:
            lab = np.squeeze(tifffile.imread(self.path(image_id, f"label_{s}")))
            if lab.ndim != 2 or lab.min() < 0 or lab.max() >= N_CLASSES:
                raise ValueError(f"label {s}: expected a 2D image with values 0-4")
            out[s] = lab.astype(np.uint8)
        return out

    def key(self):
        """Origin of every candidate as a long table (evaluation only)."""
        csv = find_csv(self.folder, "key.csv")
        if csv is None:
            sys.exit("ERROR: key.csv not found (needed for 'evaluate')")
        key = pd.read_csv(csv).melt("image_id", var_name="slot", value_name="origin")
        if not (key["origin"] == REFERENCE).groupby(key["image_id"]).sum().eq(1).all():
            sys.exit(f"ERROR: key.csv must have exactly one '{REFERENCE}' per image")
        return key


# --------------------------------------------------------------------------
# Cues
# --------------------------------------------------------------------------
def joint_counts(a, b):
    """Pixel counts for every combination of classes (rows: a, columns: b)."""
    return np.bincount(a.ravel() * np.intp(N_CLASSES) + b.ravel(),
                       minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)


def class_dice(joint):
    """Dice of each foreground class; NaN if the class is (almost) absent.

    Without the size limit, a handful of stray pixels of a class that the
    other label does not contain would score 0 and cost a quarter of the mean.
    """
    rows, cols = joint.sum(axis=1)[1:], joint.sum(axis=0)[1:]
    dice = np.full(N_CLASSES - 1, np.nan)
    use = np.maximum(rows, cols) >= max(1, MIN_CLASS_FRACTION * joint.sum())
    dice[use] = 2 * np.diag(joint)[1:][use] / (rows + cols)[use]
    return dice


def mean_dice(joint):
    dice = class_dice(joint)
    return 1.0 if np.isnan(dice).all() else float(np.nanmean(dice))


def edge_map(img):
    """Return the denoised image and its local edge strength (0-1), where
    1 marks the strongest edge within about 10 pixels."""
    smooth = ndi.gaussian_filter(img, 2)
    grad = np.hypot(ndi.sobel(smooth, axis=0), ndi.sobel(smooth, axis=1))
    return smooth, grad / (ndi.maximum_filter(grad, 21) + 1e-6)


def image_cues(smooth, edges, label):
    """Cues that compare one candidate with the SEM image."""
    cues = {"edge_alignment": 0.0, "n_specks": 0, "missed_dark": 0.0, "spill": 0.0}
    box = ndi.find_objects((label > 0).astype(np.uint8))
    if not box:
        return cues
    # Work only around the labelled area: same result, much faster
    speck_size = label.size * SPECK_FRACTION
    crop = tuple(slice(max(0, s.start - RING_PX - 1), s.stop + RING_PX + 1) for s in box[0])
    smooth, edges, label = smooth[crop], edges[crop], label[crop]

    border = np.zeros(label.shape, bool)
    border[:, 1:] |= label[:, 1:] != label[:, :-1]
    border[1:, :] |= label[1:, :] != label[:-1, :]
    if border.any():
        cues["edge_alignment"] = float(edges[border].mean())

    # Cracks and holes are skipped: they can be genuinely small
    for c in (1, 2, 4):
        sizes = np.bincount(ndi.label(label == c)[0].ravel())[1:]
        cues["n_specks"] += int((sizes < speck_size).sum())

    # Lamella and vacuum are usually darker than the surrounding background
    foreground = label > 0
    dark = (label == 2) | (label == 4)
    if dark.any() and not foreground.all():
        outside = ndi.distance_transform_edt(~foreground)
        near = ~foreground & (outside <= NEAR_PX)
        ring = ~foreground & (outside <= RING_PX)
        inner = dark & (ndi.distance_transform_edt(foreground) <= NEAR_PX)
        cut = (np.median(smooth[dark]) + np.median(smooth[ring])) / 2
        cues["missed_dark"] = float((smooth[near] < cut).mean())
        if inner.any():
            cues["spill"] = float((smooth[inner] > cut).mean())
    return cues


def fingerprint(img):
    """Small contrast-independent summary used to recognise the same lamella."""
    img = ndi.uniform_filter(img, max(1, img.shape[0] // THUMB[0]))
    a = ndi.zoom(img, (THUMB[0] / img.shape[0], THUMB[1] / img.shape[1]), order=1)
    a = ndi.gaussian_filter(a, 1) - ndi.gaussian_filter(a, 8)
    power = np.sqrt(ndi.gaussian_filter(a * a, 8))
    a /= power + 0.3 * power.mean() + 1e-6
    a *= np.sqrt(np.outer(np.hanning(THUMB[0]), np.hanning(THUMB[1])))
    a -= a.mean()
    return (a / (np.linalg.norm(a) + 1e-9)).astype(np.float32)


def process_image(data, image_id):
    """Measure everything for one image. Runs in a worker process."""
    try:
        img, labels = data.image(image_id), data.labels(image_id)
        if any(lab.shape != img.shape for lab in labels.values()):
            raise ValueError("image and label sizes differ")
        smooth, edges = edge_map(img)
        rows = [{"image_id": image_id, "slot": s, **image_cues(smooth, edges, labels[s])}
                for s in data.slots]
        pairs = [{"image_id": image_id, "slot": a, "other": b,
                  "joint": joint_counts(labels[a], labels[b])}
                 for a, b in combinations(data.slots, 2)]
        return rows, pairs, fingerprint(img), None
    except Exception as err:  # report the image and carry on with the others
        return [], [], None, f"{image_id}: {err}"


def measure(data, out, jobs, recompute):
    """Measure all images, reusing the cache of a previous run if available."""
    cache = out / "cache_v3.joblib"
    ids = list(data.table.index)
    if cache.exists() and not recompute:
        saved = joblib.load(cache)
        if saved["ids"] == ids and saved["slots"] == data.slots:
            print("Using cached measurements (add --recompute to redo them)")
            return saved["cues"], saved["pairs"], saved["prints"], saved["errors"]

    print(f"Measuring {len(ids)} images...")
    results = joblib.Parallel(n_jobs=jobs, return_as="generator")(
        joblib.delayed(process_image)(data, i) for i in ids)
    rows, pairs, prints, errors = [], [], {}, []
    for n, (image_id, (r, p, f, err)) in enumerate(zip(ids, results), 1):
        print(f"\r  {n}/{len(ids)}", end="", flush=True)
        if err:
            errors.append(err)
            continue
        rows += r
        pairs += p
        prints[image_id] = f
    print()
    if not rows:
        sys.exit("ERROR: no image could be processed\n" + "\n".join(errors[:5]))
    cues = pd.DataFrame(rows)
    pairs = pd.DataFrame(pairs)
    # Store both directions so that agreement is a simple group mean
    flipped = pairs.rename(columns={"slot": "other", "other": "slot"})
    flipped["joint"] = [j.T for j in pairs["joint"]]
    pairs = pd.concat([pairs, flipped], ignore_index=True)
    pairs["dice"] = [mean_dice(j) for j in pairs["joint"]]
    joblib.dump({"ids": ids, "slots": data.slots, "cues": cues, "pairs": pairs,
                 "prints": prints, "errors": errors}, cache)
    return cues, pairs, prints, errors


def add_features(cues, pairs):
    """Add agreement, and each cue relative to the image's other candidates."""
    agreement = pairs.groupby(["image_id", "slot"])["dice"].mean().rename("agreement")
    t = cues.merge(agreement, on=["image_id", "slot"])
    for c in CUES:
        t[f"{c}_rel"] = t[c] - t.groupby("image_id")[c].transform("mean")
    return t


# --------------------------------------------------------------------------
# Grouping, learning, metrics
# --------------------------------------------------------------------------
def group_lamellae(prints):
    """Give the same number to images that show the same lamella."""
    ids = list(prints)
    spec = np.fft.rfft2(np.stack([prints[i] for i in ids]))
    same = np.eye(len(ids), dtype=bool)
    for i in range(len(ids) - 1):
        # Cross-correlation peak: tolerates small shifts between images
        corr = np.fft.irfft2(spec[i] * np.conj(spec[i + 1:]), THUMB)
        same[i, i + 1:] = corr.max(axis=(1, 2)) > SAME_LAMELLA
    return pd.Series(connected_components(same, directed=False)[1], index=ids)


def new_model():
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                 random_state=SEED, n_jobs=-1)


def cross_validate(t):
    """Score every candidate with a model that never saw its group."""
    score = np.full(len(t), np.nan)
    folds = GroupKFold(min(10, t["group"].nunique()))
    for train, test in folds.split(t, groups=t["group"]):
        model = new_model().fit(t[FEATURES].iloc[train], t["quality"].iloc[train])
        score[test] = model.predict(t[FEATURES].iloc[test])
    return t.assign(score=score)


def hits(t, column, sign=1):
    """Per image: chance that the top candidate is the proofread label.
    Ties count fractionally, so the slot order cannot help."""
    def one(g):
        top = np.isclose(g[column] * sign, (g[column] * sign).max())
        return (top & (g["origin"] == REFERENCE)).sum() / top.sum()
    return t.groupby("image_id")[["origin", column]].apply(one)


def bootstrap_ci(values, groups, n=2000):
    """95% confidence interval of a mean, resampling whole lamellae."""
    per_group = pd.DataFrame({"v": values, "g": groups}).groupby("g")["v"].agg(["sum", "count"])
    pick = np.random.default_rng(SEED).integers(0, len(per_group), (n, len(per_group)))
    sums, counts = per_group["sum"].to_numpy()[pick], per_group["count"].to_numpy()[pick]
    return np.percentile(sums.sum(axis=1) / counts.sum(axis=1), [2.5, 97.5])


def spearman(a, b):
    return a.rank().corr(b.rank())


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def save_figure(data, image_id, scores, path, reference=None):
    """SEM image, all candidates and a map of where they disagree."""
    img, labels = data.image(image_id), data.labels(image_id)
    low, high = np.percentile(img, [1, 99])
    cmap = ListedColormap(COLORS)
    cols = (len(labels) + 3) // 2
    fig, axes = plt.subplots(2, cols, figsize=(5.3 * cols, 8.5), squeeze=False)
    axes = axes.ravel()
    axes[0].imshow(img, cmap="gray", vmin=low, vmax=high)
    axes[0].set_title("SEM image")
    best = scores.idxmax()
    for ax, (s, lab) in zip(axes[1:], labels.items()):
        ax.imshow(img, cmap="gray", vmin=low, vmax=high)
        ax.imshow(np.ma.masked_equal(lab, 0), cmap=cmap, vmin=0, vmax=4,
                  alpha=0.45, interpolation="nearest")
        tags = [t for t, on in (("TOP", s == best), ("PROOFREAD", s == reference)) if on]
        ax.set_title(f"{s}: score {scores[s]:.3f}" + (f"  [{', '.join(tags)}]" if tags else ""))
    stack = np.sort(np.stack(list(labels.values())), axis=0)
    ax = axes[len(labels) + 1]
    ax.imshow((np.diff(stack, axis=0) != 0).sum(axis=0), cmap="magma", vmin=0,
              vmax=min(len(labels), N_CLASSES) - 1, interpolation="nearest")
    ax.set_title("Disagreement map (brighter = more doubtful)")
    for ax in axes:
        ax.axis("off")
    fig.legend(handles=[Patch(color=COLORS[c], label=n) for c, n in CLASSES.items()],
               loc="lower center", ncol=4)
    fig.suptitle(image_id)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.07, wspace=0.03, hspace=0.12)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def save_figures(data, t, image_ids, folder, reference=None):
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):  # figures of a previous run
        old.unlink()
    for i in image_ids:
        scores = t[t["image_id"] == i].set_index("slot")["score"]
        save_figure(data, i, scores, folder / f"{i}.png",
                    None if reference is None else reference[i])


def save_tables(t, out):
    """Scores with ranks, and the review list (worst candidates first)."""
    t = t.assign(rank=t.groupby("image_id")["score"].rank(ascending=False, method="first").astype(int))
    first = ["image_id", "slot", "score", "rank"]
    t = t[first + [c for c in t if c not in first and not c.endswith("_rel")]]
    t.to_csv(out / "scores.csv", index=False)
    t.sort_values("score")[first + list(CUES)].to_csv(out / "review_list.csv", index=False)


def error_table(pairs, reference, key, groups):
    """What each model prediction got wrong compared with the proofread label."""
    names = ["background"] + list(CLASSES.values())
    p = pairs[(pairs["other"] == pairs["image_id"].map(reference))]
    rows = []
    for image_id, slot, joint, dice in zip(p["image_id"], p["slot"], p["joint"], p["dice"]):
        wrong = joint.copy()
        np.fill_diagonal(wrong, 0)
        row = {"image_id": image_id, "slot": slot, "quality": dice, "wrong_px": int(wrong.sum())}
        row.update({f"dice_{n}": d for n, d in zip(CLASSES.values(), class_dice(joint))})
        # Rows are the prediction, columns the proofread label
        for rank, flat in enumerate(np.argsort(wrong, axis=None)[::-1][:3], 1):
            pred, true = divmod(int(flat), N_CLASSES)
            row[f"error_{rank}"] = (f"{names[true]} labelled as {names[pred]} ({wrong[pred, true]} px)"
                                    if wrong[pred, true] else "")
        row["_share"] = wrong / max(1, wrong.sum())
        rows.append(row)
    t = pd.DataFrame(rows).merge(key, on=["image_id", "slot"])
    # Average within each group first, so repeated lamellae count only once
    group = t["image_id"].map(groups)
    share = np.mean([np.mean(np.stack(list(x)), axis=0)
                     for _, x in t["_share"].groupby(group)], axis=0)
    summary = []
    for flat in np.argsort(share, axis=None)[::-1][:6]:
        pred, true = divmod(int(flat), N_CLASSES)
        summary.append(f"   {share[pred, true]:6.1%}  {names[true]} labelled as {names[pred]}")
    return t.drop(columns="_share").sort_values("quality"), summary


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------
def evaluate(args):
    data = Dataset(args.data_dir)
    out = args.output or data.folder / "unlabeled_results"
    out.mkdir(parents=True, exist_ok=True)
    key = data.key()
    cues, pairs, prints, errors = measure(data, out, args.jobs, args.recompute)

    # True quality = Dice with the proofread label. Used as training target
    # and for evaluation, never as a cue.
    reference = key[key["origin"] == REFERENCE].set_index("image_id")["slot"]
    truth = pairs[pairs["other"] == pairs["image_id"].map(reference)]
    truth = truth.rename(columns={"dice": "quality"})[["image_id", "slot", "quality"]]
    if args.group_by == "lamella":
        groups = group_lamellae(prints)
    else:
        batch = data.table["image"].str.extract(r"(batch_\d+)")[0]
        if batch.isna().any():
            sys.exit("ERROR: no batch_XX folder in the image paths")
        groups = batch
    if groups.nunique() < 2:
        sys.exit("ERROR: cross-validation needs at least two groups")

    def annotate(t):
        t = t.merge(key, on=["image_id", "slot"]).merge(truth, on=["image_id", "slot"], how="left")
        t["quality"] = t["quality"].fillna(1.0)  # the proofread label itself
        return t.assign(group=t["image_id"].map(groups))

    # Scenario 1: all candidates, one of which is the proofread label.
    # Scenario 2: model predictions only, as in practice. The proofread label
    # is removed BEFORE computing agreement, so it cannot leak into the cues.
    with_ref = annotate(add_features(cues, pairs))
    is_ref = cues["slot"] == cues["image_id"].map(reference)
    pair_ref = pairs["image_id"].map(reference)
    no_ref = annotate(add_features(
        cues[~is_ref], pairs[(pairs["slot"] != pair_ref) & (pairs["other"] != pair_ref)]))

    print("Cross-validating...")
    with_ref, no_ref = cross_validate(with_ref), cross_validate(no_ref)

    found = hits(with_ref, "score")
    low, high = bootstrap_ci(found, groups.reindex(found.index))
    position = reference.reindex(found.index).value_counts()
    chosen = no_ref.loc[no_ref.groupby("image_id")["score"].idxmax(), "quality"]
    best = no_ref.groupby("image_id")["quality"].max()
    poor = no_ref["quality"] < POOR_DICE
    k = int(poor.sum())
    caught = int((no_ref.nsmallest(k, "score")["quality"] < POOR_DICE).sum())

    lines = [
        "UNLABELED QC - EVALUATION REPORT",
        "==============================",
        f"Images used: {len(found)} of {len(data.table)}",
        f"Cross-validation groups ({args.group_by}): {groups.nunique()}",
        "Every score comes from a model that never saw the same group.",
        "",
        "1. Finding the proofread label among all candidates",
        f"   Unlabeled                         {found.mean():6.1%}   (95% CI {low:.1%} - {high:.1%})",
        f"   Baseline: always answer '{position.index[0]}'     {position.iloc[0] / len(found):6.1%}",
        f"   Baseline: random guess          {1 / len(data.slots):6.1%}",
        "   Single cues:",
        *(f"     {c:<16}              {hits(with_ref, c, s).mean():6.1%}" for c, s in CUES.items()),
        "",
        "2. Scoring model predictions only (no proofread label available)",
        f"   Spearman, score vs true Dice      {spearman(no_ref['score'], no_ref['quality']):.2f}",
        f"   Spearman, agreement cue alone     {spearman(no_ref['agreement'], no_ref['quality']):.2f}",
        f"   Mean true Dice, top-ranked        {chosen.mean():.3f}",
        f"   Mean true Dice, best possible     {best.mean():.3f}",
        f"   Mean true Dice, random choice     {no_ref['quality'].mean():.3f}",
    ]
    if k:
        lines.append(f"   Poor predictions (Dice < {POOR_DICE}): {caught} of {k} found "
                     f"by reviewing the {k} lowest scores out of {len(no_ref)}")
    lines += ["", "True Dice of each model (1 = identical to proofread):",
              no_ref.groupby("origin")["quality"].agg(["mean", "median", "min"]).round(3).to_string()]
    table, summary = error_table(pairs, reference, key, groups)
    table.to_csv(out / "errors.csv", index=False)
    lines += ["", "Most common errors of the models (share of wrong pixels):", *summary]
    if errors:
        lines += ["", f"WARNING: {len(errors)} images skipped:", *("  " + e for e in errors[:10])]
    report = "\n".join(lines)
    print("\n" + report)
    (out / "report.txt").write_text(report, encoding="utf-8")

    save_tables(with_ref, out)
    # Final models, one per scenario, trained on all images
    joblib.dump({"features": FEATURES,
                 "mixed": new_model().fit(with_ref[FEATURES], with_ref["quality"]),
                 "predictions": new_model().fit(no_ref[FEATURES], no_ref["quality"])},
                out / "model.joblib")

    print("\nSaving figures...")
    worst = with_ref.sort_values("score")["image_id"].drop_duplicates().head(args.figures)
    top = with_ref.loc[with_ref.groupby("image_id")["score"].idxmax()]
    wrong = top[top["origin"] != REFERENCE].sort_values("quality")["image_id"].head(args.figures)
    save_figures(data, with_ref, worst, out / "figures_to_review", reference)
    save_figures(data, with_ref, wrong, out / "figures_wrong_choice", reference)
    print(f"Done. Results in: {out}")


def predict(args):
    if not args.model.exists():
        sys.exit(f"ERROR: model not found: {args.model} (run 'evaluate' first)")
    saved = joblib.load(args.model)
    if saved["features"] != FEATURES:
        sys.exit("ERROR: the model was made by a different version; run 'evaluate' again")
    data = Dataset(args.data_dir)
    out = args.output or data.folder / "unlabeled_predictions"
    out.mkdir(parents=True, exist_ok=True)
    cues, pairs, _, errors = measure(data, out, args.jobs, args.recompute)
    t = add_features(cues, pairs)
    t["score"] = saved[args.candidates].predict(t[FEATURES])
    save_tables(t, out)
    worst = t.sort_values("score")["image_id"].drop_duplicates().head(args.figures)
    save_figures(data, t, worst, out / "figures_to_review")
    for e in errors:
        print("WARNING, skipped:", e)
    print(f"Done. Results in: {out}")


def main():
    parser = argparse.ArgumentParser(description="Segmentation quality assessment without ground truth")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func, text in (("evaluate", evaluate, "cross-validate and train (needs key.csv)"),
                             ("predict", predict, "score new data with a trained model")):
        p = sub.add_parser(name, help=text)
        p.set_defaults(func=func)
        p.add_argument("data_dir", nargs="?", type=Path, default=Path(__file__).resolve().parent)
        p.add_argument("-o", "--output", type=Path, help="output folder")
        p.add_argument("-j", "--jobs", type=int, default=-2,
                       help="parallel processes (default: all CPU cores but one)")
        p.add_argument("--figures", type=int, default=10, help="figures per category")
        p.add_argument("--recompute", action="store_true", help="ignore cached measurements")
        if name == "evaluate":
            p.add_argument("--group-by", choices=["lamella", "batch"], default="lamella",
                           help="what to keep together in cross-validation")
        else:
            p.add_argument("-m", "--model", type=Path, required=True,
                           help="model.joblib written by 'evaluate' (only load files you trust)")
            p.add_argument("-c", "--candidates", choices=["predictions", "mixed"],
                           default="predictions",
                           help="'mixed' if one candidate per image is a proofread label")
    args = parser.parse_args(sys.argv[1:] or ["evaluate"])
    args.func(args)


if __name__ == "__main__":
    main()
