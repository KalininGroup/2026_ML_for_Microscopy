#!/usr/bin/env python3
"""
Find the proofread label
========================

Given an SEM image and several candidate segmentations, find the one that was
proofread by a person. Needs unlabeled_qc.py in the same folder.

How it works
------------
For every candidate, about 170 details are measured: where exactly each border
sits relative to the image edge, how rough it is, how many stray fragments and
holes there are, and how it differs from the other candidates. Every detail is
then compared with the other candidates of the same image. A logistic
regression learns which combination is typical of the proofread label and of
each model.

Quality alarm
-------------
A ranking always has a winner, even if every candidate is poor. A second model
therefore judges each candidate alone, without the other candidates, and
estimates its Dice with the (unknown) proofread label from details of that
candidate only.
If the estimate is lower than what is normal for proofread labels, the
candidate is marked "ask_expert". Results are in quality_alarm.csv.

Odd patch warning
-----------------
The chosen label may contain an obvious false patch. If it has a connected
region that differs from what all other candidates agree on, and the region is
larger than is normal for proofread labels, the answer is marked "odd_patch".
This only raises a warning: the answer itself does not change.

Usage
-----
    python find_proofread.py                       train + test (needs key.csv)
    python find_proofread.py DATA_DIR              same, other folder
    python find_proofread.py NEW_DIR --model FILE  answer for new data, no key

Input files are never modified.
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..config import CACHE_DIR
from . import unlabeled_qc as mq

CLASS_IDS = {"gis": 1, "lam": 2, "crack": 3, "vac": 4}
# Borders between two classes (0 = background)
BORDERS = {"bg_vac": (0, 4), "bg_lam": (0, 2), "bg_gis": (0, 1),
           "gis_lam": (1, 2), "gis_vac": (1, 4), "lam_vac": (2, 4)}
OFFSETS = range(-6, 7)  # distance from the border in pixels
VERSION = 3
# Alarm limit: 1% of the proofread labels in the training data score below it
ALARM_SHARE = 0.01
# Odd patch limit: 3% of the proofread labels in the training data exceed it
PATCH_SHARE = 0.03
POOR_DICE = 0.85  # used only to report how many poor labels the alarm finds


# --------------------------------------------------------------------------
# Measurements
# --------------------------------------------------------------------------
def half_size(img):
    """Average 2x2 pixels and scale to 0-255 (less noise, same borders)."""
    h, w = (n // 2 * 2 for n in img.shape)
    img = img[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    low, high = np.percentile(img, [0.1, 99.9])
    return np.clip((img - low) / max(high - low, 1e-6) * 255, 0, 255).astype(np.float32)


def part_sizes(mask):
    """Sizes of the connected parts of a mask, largest first."""
    return np.sort(np.bincount(ndi.label(mask)[0].ravel())[1:])[::-1]


def around(mask, margin):
    """Slices of the mask's bounding box, enlarged by a margin."""
    box = ndi.find_objects(mask.astype(np.uint8))[0]
    return tuple(slice(max(0, s.start - margin), s.stop + margin) for s in box)


def mean_run(border, axis):
    """Mean length of straight border segments along an axis."""
    pad = [(0, 0), (0, 0)]
    pad[axis] = (1, 1)
    starts = np.diff(np.pad(border, pad).astype(np.int8), axis=axis) == 1
    return border.sum() / max(1, starts.sum())


def shape_details(label, smooth, edges):
    """Parts, holes, roughness and straightness of one candidate."""
    f = mq.image_cues(smooth, edges, label)
    parts = part_sizes(label == 0)
    f["bg_parts"], f["bg_small"] = len(parts), int((parts < 800).sum())
    for name, c in CLASS_IDS.items():
        mask = label == c
        area = mask.sum()
        sizes = part_sizes(mask) if area else np.array([])
        f[f"{name}_parts"] = len(sizes)
        f[f"{name}_tiny"] = int((sizes < 50).sum())
        f[f"{name}_main"] = sizes[0] / area if area else 1
        f[f"{name}_area"] = area / label.size
        f[f"{name}_holes"] = len(part_sizes(ndi.binary_fill_holes(mask) & ~mask)) if area else 0
        f[f"{name}_rough5"] = f[f"{name}_rough11"] = np.nan
        if area:
            m = mask[around(mask, 8)]
            length = (m[:, 1:] != m[:, :-1]).sum() + (m[1:] != m[:-1]).sum()
            for k in (5, 11):  # pixels that change when the border is smoothed
                majority = ndi.uniform_filter(m.astype(np.float32), k) > 0.5
                f[f"{name}_rough{k}"] = (majority != m).sum() / max(1, length)

    across, down = label[:, 1:] != label[:, :-1], label[1:] != label[:-1]
    col, row = np.nonzero(across)[1] + 1, np.nonzero(down)[0] + 1
    for name, pos in (("v", col), ("h", row)):
        n = max(1, len(pos))
        f[f"even_{name}"] = abs((pos % 2 == 0).sum() / n - 0.5)
        f[f"mod4_{name}"] = np.bincount(pos % 4, minlength=4).max() / n
    f["run_v"], f["run_h"] = mean_run(across, 0), mean_run(down, 1)

    pairs = {**BORDERS, "lam_crack": (2, 3), "crack_vac": (3, 4)}
    for name, (a, b) in pairs.items():
        def between(x, y):
            return ((x == a) & (y == b)) | ((x == b) & (y == a))
        e1, e2 = between(label[:, 1:], label[:, :-1]), between(label[1:], label[:-1])
        n = e1.sum() + e2.sum()
        f[f"length_{name}"] = n / 1000
        f[f"edge_{name}"] = (edges[:, 1:][e1].sum() + edges[1:][e2].sum()) / n if n > 20 else np.nan

    residual = 0.0
    for c in range(mq.N_CLASSES):
        v = smooth[label == c]
        if v.size:
            residual += float(((v - np.median(v)) ** 2).sum())
    f["residual"] = residual / label.size
    v = smooth[label == 4]
    f["vac_bright"] = np.nan
    if v.size:
        mid = np.median(v)
        f["vac_bright"] = float((v > mid + 8.9 * np.median(np.abs(v - mid)) + 3).mean())
    f["frame"] = sum((side > 0).mean() for side in (label[0], label[-1], label[:, 0], label[:, -1]))
    return f


def border_details(label, img):
    """Brightness profile across each type of border, and its true position."""
    f = {}
    for name, (a, b) in BORDERS.items():
        in_a, in_b = label == a, label == b
        side_a, side_b = ndi.binary_dilation(in_b) & in_a, ndi.binary_dilation(in_a) & in_b
        f[f"n_{name}"] = side_a.sum() / 1000
        profile = np.full(len(OFFSETS), np.nan)
        f[f"position_{name}"] = f[f"slope_{name}"] = f[f"spread_{name}"] = np.nan
        if side_a.sum() >= 40:
            box = around(side_a | side_b, 9)
            A, B, v = in_a[box], in_b[box], img[box]
            dist_a = np.round(ndi.distance_transform_edt(~side_a[box]))
            dist_b = np.round(ndi.distance_transform_edt(~side_b[box]))
            for k, d in enumerate(OFFSETS):
                zone = A & (dist_a == -d) if d <= 0 else B & (dist_b == d - 1)
                if zone.sum() > 10:
                    profile[k] = v[zone].mean()
            step = np.abs(np.diff(profile))
            if not np.isnan(step).all():
                at = np.arange(len(step)) - (len(step) - 1) / 2
                f[f"position_{name}"] = np.nansum(step * at) / (np.nansum(step) + 1e-6)
                f[f"slope_{name}"] = np.nanmax(step)
            f[f"spread_{name}"] = v[side_a[box]].std()
        f.update({f"profile_{name}_{d}": x for d, x in zip(OFFSETS, profile)})
    return f


def comparison_details(labels, slot):
    """How one candidate differs from the others."""
    label, others = labels[slot], [l for s, l in labels.items() if s != slot]
    joints = [mq.joint_counts(label, o) for o in others]
    dice = [mq.mean_dice(j) for j in joints]
    diff = [1 - np.trace(j) / j.sum() for j in joints]
    # Pixels where all the others agree and this candidate stands alone
    alone = label != others[0]
    for o in others[1:]:
        alone = alone & (o == others[0])
    sizes = part_sizes(alone)
    f = {"dice_mean": np.mean(dice), "dice_max": max(dice), "dice_min": min(dice),
         "diff_mean": np.mean(diff), "diff_min": min(diff), "alone": alone.mean(),
         "alone_parts": len(sizes), "alone_main": (sizes[0] if len(sizes) else 0) / label.size}
    for name, c in {"bg": 0, **CLASS_IDS}.items():
        f[f"alone_{name}"] = (alone & (label == c)).mean()
    return f


def process_image(data, image_id):
    """All details of all candidates of one image. Runs in a worker process."""
    try:
        full, labels = data.image(image_id), data.labels(image_id)
        if any(l.shape != full.shape for l in labels.values()):
            raise ValueError("image and label sizes differ")
        small = half_size(full)
        h, w = small.shape[0] * 2, small.shape[1] * 2
        labels = {s: l[:h, :w] for s, l in labels.items()}
        smooth, edges = mq.edge_map(np.kron(small, np.ones((2, 2), np.float32)))
        fine = ndi.gaussian_filter(ndi.zoom(small, 2, order=1), 1.0)
        low, high = np.percentile(fine, [1, 99])
        fine = (fine - low) / max(high - low, 1e-6)
        rows = [{"image_id": image_id, "slot": s, **shape_details(l, smooth, edges),
                 **border_details(l, fine), **comparison_details(labels, s),
                 # Dice with each candidate. Only used, with key.csv, to look up
                 # the Dice with the proofread label (the true quality).
                 **{f"vs_{o}": mq.mean_dice(mq.joint_counts(l, m)) for o, m in labels.items()}}
                for s, l in labels.items()]
        return rows, mq.fingerprint(small), None
    except Exception as err:
        return [], None, f"{image_id}: {err}"


def measure_stamp(data):
    """Fingerprint of the measuring code and of every image and label file
    (size and modification time), so a cache is only reused for the same
    code and the same files."""
    from .. import cache as cache_tools
    columns = ["image"] + [f"label_{s}" for s in data.slots]
    paths = [data.path(i, c) for i in data.table.index for c in columns]
    return cache_tools.code_version([sys.modules[__name__], mq]) + "|" + cache_tools.file_stamp(*paths)


def measure(data, out, jobs, recompute):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / "lamellae_details_v3.joblib"
    ids = list(data.table.index)
    stamp = measure_stamp(data)
    if cache.exists() and not recompute:
        saved = joblib.load(cache)
        if saved.get("stamp") == stamp and saved["ids"] == ids and saved["slots"] == data.slots:
            print("Using cached measurements (add --recompute to redo them)")
            return saved["table"], saved["prints"], saved["errors"]
    print(f"Measuring {len(ids)} images, this takes a few minutes...")
    results = joblib.Parallel(n_jobs=jobs, return_as="generator")(
        joblib.delayed(process_image)(data, i) for i in ids)
    rows, prints, errors = [], {}, []
    for n, (i, (r, p, err)) in enumerate(zip(ids, results), 1):
        print(f"\r  {n}/{len(ids)}", end="", flush=True)
        if err:
            errors.append(err)
        else:
            rows += r
            prints[i] = p
    print()
    if not rows:
        sys.exit("ERROR: no image could be processed\n" + "\n".join(errors[:5]))
    table = pd.DataFrame(rows)
    joblib.dump(dict(stamp=stamp, ids=ids, slots=data.slots, table=table, prints=prints,
                     errors=errors), cache)
    return table, prints, errors


# --------------------------------------------------------------------------
# Learning
# --------------------------------------------------------------------------
def relative(table, details, scale=None):
    """Compare every detail with the other candidates of the same image."""
    x = table[details].astype(float)
    image = table["image_id"]
    mean = x.groupby(image).transform("mean")
    diff = x.fillna(mean) - mean
    spread = diff.groupby(image).transform("std")
    if scale is None:  # typical difference, learned from the training data
        scale = diff.abs().median()
        scale = scale.where(scale > 0, diff.std()) + 1e-9
    z = (diff / (spread + 1e-9)).clip(-2, 2)
    d = (diff / scale).clip(-6, 6)
    return np.hstack([d.fillna(0).to_numpy(), z.fillna(0).to_numpy()]), scale


def new_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000))


def fit(table, details):
    x, scale = relative(table, details)
    return {"model": new_model().fit(x, table["origin"]), "scale": scale,
            "details": details, "version": VERSION}


def score(saved, table):
    """Probability of being the proofread label, summing to 1 per image."""
    x, _ = relative(table, saved["details"], saved["scale"])
    column = list(saved["model"].classes_).index(mq.REFERENCE)
    p = pd.Series(saved["model"].predict_proba(x)[:, column], index=table.index)
    return p / p.groupby(table["image_id"]).transform("sum")


def patch_limit(table):
    """Largest solitary region (share of the image) that is still normal."""
    return float(table.loc[table["origin"] == mq.REFERENCE, "alone_main"].quantile(1 - PATCH_SHARE))


def answers(table):
    """One row per image: the chosen candidate and how sure we are."""
    best = table.loc[table.groupby("image_id")["probability"].idxmax()]
    wide = table.pivot(index="image_id", columns="slot", values="probability").add_prefix("p_")
    best = best[["image_id", "slot", "probability", "odd_patch"]].set_index("image_id")
    return best.rename(columns={"slot": "answer", "probability": "confidence"}).join(wide)


# --------------------------------------------------------------------------
# Quality alarm
# --------------------------------------------------------------------------
def own_details(details):
    """Details measured on one candidate alone, without the other candidates."""
    return [d for d in details if not d.startswith(("alone", "dice_", "diff_"))]


def estimate(model, table, details):
    return model.predict(table[own_details(details)].astype(float).fillna(-1).to_numpy())


def fit_quality(table, details):
    x = table[own_details(details)].astype(float).fillna(-1).to_numpy()
    return ExtraTreesRegressor(300, min_samples_leaf=3, max_features=0.3, random_state=mq.SEED,
                               n_jobs=-1).fit(x, table["true_dice"])


def unseen_estimates(table, details, folds):
    """Estimate every candidate with a model that never saw its lamella."""
    result = pd.Series(np.nan, index=table.index)
    folds = GroupKFold(min(folds, table["lamella"].nunique()))
    for a, b in folds.split(table, groups=table["lamella"]):
        model = fit_quality(table.iloc[a], details)
        result.iloc[b] = estimate(model, table.iloc[b], details)
    return result


def fit_alarm(table, details):
    """Quality model and alarm limit. The limit comes from estimates for unseen
    lamellae, because estimates for training images are too optimistic."""
    proofread = table["origin"] == mq.REFERENCE
    limit = unseen_estimates(table, details, 5)[proofread].quantile(ALARM_SHARE)
    return {"quality_model": fit_quality(table, details), "alarm_limit": float(limit)}


def apply_alarm(alarm, table, details):
    estimated = pd.Series(estimate(alarm["quality_model"], table, details), index=table.index)
    return estimated, estimated < alarm["alarm_limit"]


def save_alarm(table, out):
    """Write quality_alarm.csv and return the images without any usable label."""
    columns = ["image_id", "slot", "estimated_dice", "ask_expert"]
    columns += [c for c in ("true_dice", "origin") if c in table]
    table[columns].round(3).to_csv(out / "quality_alarm.csv", index=False)
    # Ranked review list for the expert: flagged labels, worst first
    review = table[table["ask_expert"]].sort_values("estimated_dice")
    review[columns].round(3).to_csv(out / "review_list_lamellae.csv", index=False)
    every = table.groupby("image_id")["ask_expert"].all()
    return list(every.index[every])


def alarm_report(table):
    models = table[table["origin"] != mq.REFERENCE]
    flagged, poor = models["ask_expert"], models["true_dice"] < POOR_DICE
    good = models["true_dice"] >= 0.9
    proofread = table.loc[table["origin"] == mq.REFERENCE, "ask_expert"]
    return ["", "",
            "QUALITY ALARM: candidates an expert should check",
            "================================================",
            "Each candidate is judged alone, by a model that never saw its lamella.",
            "",
            f"Poor predictions found (Dice < {POOR_DICE}):  {(flagged & poor).sum()} of {poor.sum()}",
            f"Predictions flagged in total:         {flagged.sum()} of {len(models)}",
            f"  of which good after all (>= 0.90):  {(flagged & good).sum()}",
            f"Proofread labels flagged by mistake:  {proofread.sum()} of {len(proofread)}",
            f"Average error of the estimated Dice:  "
            f"{(models['estimated_dice'] - models['true_dice']).abs().mean():.3f}"]


def problem_lines(unusable, errors):
    lines = [f"{i}: no label passed the quality alarm, ask an expert" for i in unusable]
    return lines + [f"skipped, could not be read: {e}" for e in errors]


def print_unusable(images):
    if images:
        print(f"ASK AN EXPERT: no acceptable label in {len(images)} images: " + ", ".join(images[:20]))
    else:
        print("Every image has at least one label that passed the quality alarm")


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------
def train(data, out, args):
    key = data.key()
    table, prints, errors = measure(data, out, args.jobs, args.recompute)
    details = [c for c in table if c not in ("image_id", "slot") and not c.startswith("vs_")]
    table = table.merge(key, on=["image_id", "slot"])
    lamella = mq.group_lamellae(prints)
    group = table["lamella"] = table["image_id"].map(lamella)
    proofread_slot = table["image_id"].map(
        key[key["origin"] == mq.REFERENCE].set_index("image_id")["slot"])
    table["true_dice"] = [row[f"vs_{s}"] for (_, row), s in zip(table.iterrows(), proofread_slot)]

    print("Testing on lamellae never seen in training...")
    table["probability"], table["odd_patch"] = np.nan, False
    for a, b in GroupKFold(min(10, group.nunique())).split(table, groups=group):
        table.loc[table.index[b], "probability"] = score(fit(table.iloc[a], details), table.iloc[b])
        table.loc[table.index[b], "odd_patch"] = (
            table["alone_main"].iloc[b] > patch_limit(table.iloc[a]))
    print("Testing the quality alarm the same way...")
    table["estimated_dice"], table["ask_expert"] = np.nan, False
    for a, b in GroupKFold(min(10, group.nunique())).split(table, groups=group):
        test = table.iloc[b]
        estimated, ask = apply_alarm(fit_alarm(table.iloc[a], details), test, details)
        table.loc[test.index, "estimated_dice"] = estimated
        table.loc[test.index, "ask_expert"] = ask

    ans = answers(table)
    truth = key[key["origin"] == mq.REFERENCE].set_index("image_id")["slot"]
    ans["proofread"] = truth.reindex(ans.index)
    ans["correct"] = ans["answer"] == ans["proofread"]
    origin = key.set_index(["image_id", "slot"])["origin"]
    ans["answer_origin"] = [origin[i, s] for i, s in ans["answer"].items()]
    ans["lamella"] = lamella.reindex(ans.index)
    low, high = mq.bootstrap_ci(ans["correct"].astype(float), ans["lamella"])
    common = ans["proofread"].value_counts()
    sure = ans["confidence"] >= 0.8
    lines = [
        "FINDING THE PROOFREAD LABEL",
        "===========================",
        f"Images: {len(ans)}   different lamellae: {lamella.nunique()}",
        "Every answer comes from a model that never saw that lamella.",
        "",
        f"Correct answers:          {ans['correct'].sum()} of {len(ans)} = {ans['correct'].mean():.1%}",
        f"                          95% confidence interval {low:.1%} - {high:.1%}",
        f"Always answering '{common.index[0]}':     {common.iloc[0] / len(ans):.1%}",
        f"Random guess:             {1 / len(data.slots):.1%}",
        "",
        f"When confidence >= 0.8:   {ans.loc[sure, 'correct'].sum()} of {sure.sum()} correct",
        f"When confidence < 0.8:    {ans.loc[~sure, 'correct'].sum()} of {(~sure).sum()} correct",
        "",
        "Odd patch warning (the chosen label has a region no other label has):",
        f"  answers marked {ans['odd_patch'].sum()}, of which wrong "
        f"{(ans['odd_patch'] & ~ans['correct']).sum()} "
        f"(wrong answers in total: {(~ans['correct']).sum()})",
        f"  confident but wrong answers marked: "
        f"{(ans['odd_patch'] & ~ans['correct'] & sure).sum()} of {(~ans['correct'] & sure).sum()}",
        "",
        "Wrong answers, by the model chosen instead:",
        ans.loc[~ans["correct"], "answer_origin"].value_counts().to_string(header=False) or "none",
        "",
        "Images answered wrongly: " + (", ".join(ans.index[~ans["correct"]]) or "none"),
    ]
    lines += alarm_report(table)
    if errors:
        lines += ["", f"WARNING: {len(errors)} images skipped:", *("  " + e for e in errors[:10])]
    report = "\n".join(lines)
    print("\n" + report)
    (out / "proofread_report.txt").write_text(report, encoding="utf-8")
    ans.to_csv(out / "proofread_answers.csv")
    unusable = save_alarm(table, out)
    print_unusable(unusable)
    joblib.dump({**fit(table, details), **fit_alarm(table, details),
                 "patch_limit": patch_limit(table)}, out / "proofread_model.joblib")
    print(f"\nDone. Results in: {out}")
    return problem_lines(unusable, errors)


def predict(data, out, args):
    if not args.model.exists():
        sys.exit(f"ERROR: model not found: {args.model}")
    saved = joblib.load(args.model)
    if saved.get("version") != VERSION:
        sys.exit("ERROR: the model was made by a different version; train it again")
    table, _, errors = measure(data, out, args.jobs, args.recompute)
    table["probability"] = score(saved, table)
    table["odd_patch"] = table["alone_main"] > saved["patch_limit"]
    ans = answers(table)
    ans.to_csv(out / "proofread_answers.csv")
    table["estimated_dice"], table["ask_expert"] = apply_alarm(saved, table, saved["details"])
    unusable = save_alarm(table, out)
    print_unusable(unusable)
    for e in errors:
        print("WARNING, skipped:", e)
    print(ans[["answer", "confidence", "odd_patch"]].head(10).round(2).to_string())
    print(f"...\nDone. All answers in: {out / 'proofread_answers.csv'}")
    return problem_lines(unusable, errors)


def main():
    p = argparse.ArgumentParser(description="Find the proofread label among candidates")
    p.add_argument("data_dir", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("-m", "--model", type=Path,
                   help="trained model; if given, answer for data without key.csv "
                        "(only load files you trust)")
    p.add_argument("-o", "--output", type=Path, help="output folder")
    p.add_argument("-j", "--jobs", type=int, default=-2,
                   help="parallel processes (default: all CPU cores but one)")
    p.add_argument("--recompute", action="store_true", help="ignore cached measurements")
    args = p.parse_args()
    data = mq.Dataset(args.data_dir)
    out = args.output or data.folder / "unlabeled_results"
    out.mkdir(parents=True, exist_ok=True)
    (predict if args.model else train)(data, out, args)


if __name__ == "__main__":
    main()
