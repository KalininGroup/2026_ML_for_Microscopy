"""Lamellae part of 'python main.py validate':
  - proofread label found, every image answered by a model that never saw
    its lamella (the same test 'rank' runs);
  - shuffled answers: retrain on answers shuffled within each image; the
    share found should fall to guessing (25% with four labels);
  - one segmentation model left out: train without its labels, test on them;
  - the quality alarm's risk-coverage curve and AURC.
Needs key.csv. Uses the saved measurements in data/cache (made by 'rank').
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .config import SEED
from .lamellae import find_proofread as fp
from .lamellae import unlabeled_qc as mq
from .validation import aurc

FOLDS = 10


def load(folder, out, jobs):
    csv = mq.find_csv(folder, "data.csv")
    if csv is None or mq.find_csv(csv.parent, "key.csv") is None:
        return None
    data = mq.Dataset(csv.parent)
    table, prints, _ = fp.measure(data, out, jobs, False)
    details = [c for c in table if c not in ("image_id", "slot") and not c.startswith("vs_")]
    key = data.key()
    table = table.merge(key, on=["image_id", "slot"])
    table["lamella"] = table["image_id"].map(mq.group_lamellae(prints))
    proofread = table["image_id"].map(key[key["origin"] == mq.REFERENCE].set_index("image_id")["slot"])
    table["true_dice"] = [row[f"vs_{s}"] for (_, row), s in zip(table.iterrows(), proofread)]
    return table.reset_index(drop=True), details, len(data.slots)


def found_share(table, details, train_rows=None, origin=None):
    """Share of images whose top answer is the proofread label, each image
    answered by a model trained on other lamellae. `train_rows` limits what
    may be trained on; `origin` replaces the answers the model learns from."""
    origin = table["origin"] if origin is None else origin
    learn = table.assign(origin=origin)
    probability = pd.Series(np.nan, index=table.index)
    for a, b in GroupKFold(min(FOLDS, table["lamella"].nunique())).split(table, groups=table["lamella"]):
        rows = table.index[a]
        if train_rows is not None:
            rows = rows[train_rows[rows]]
        model = fp.fit(learn.loc[rows], details)
        probability.iloc[b] = fp.score(model, table.iloc[b])
    best = table.loc[probability.groupby(table["image_id"]).idxmax()]
    return float((best["origin"] == mq.REFERENCE).mean()), best


def shuffled(table, details, seed=SEED):
    """Answers shuffled within each image: which label is 'proofread' becomes random."""
    rng = np.random.default_rng(seed)
    origin = table["origin"].copy()
    for _, idx in table.groupby("image_id").groups.items():
        origin[idx] = rng.permutation(origin[idx].to_numpy())
    return origin


def alarm_out_of_fold(table, details, train_rows=None):
    estimated = pd.Series(np.nan, index=table.index)
    flagged = pd.Series(False, index=table.index)
    for a, b in GroupKFold(min(FOLDS, table["lamella"].nunique())).split(table, groups=table["lamella"]):
        rows = table.index[a]
        if train_rows is not None:
            rows = rows[train_rows[rows]]
        alarm = fp.fit_alarm(table.loc[rows], details)
        e, f = fp.apply_alarm(alarm, table.iloc[b], details)
        estimated.iloc[b], flagged.iloc[b] = e.to_numpy(), f.to_numpy()
    return estimated, flagged


def validate_lamellae(folder, out, jobs):
    loaded = load(folder, out, jobs)
    if loaded is None:
        return ["", "LAMELLAE: skipped (needs data.csv and key.csv)"], None
    table, details, n_slots = loaded
    print(f"\nlamellae: {table['image_id'].nunique()} images, {table['lamella'].nunique()} lamellae")
    lines = ["", "=" * 70, f"LAMELLAE: {table['image_id'].nunique()} images, "
             f"{table['lamella'].nunique()} lamellae", "=" * 70,
             "Every image is answered by a model that never saw its lamella."]
    print("  proofread label found ...")
    share, best = found_share(table, details)
    low, high = mq.bootstrap_ci((best["origin"] == mq.REFERENCE).astype(float), best["lamella"])
    lines += ["", f"PROOFREAD LABEL FOUND: {share:.1%} (95% CI {low:.1%} to {high:.1%}); "
              f"guessing {1 / n_slots:.0%}"]

    print("  shuffled answers ...")
    runs = [found_share(table, details, origin=shuffled(table, details, SEED + k))[0] for k in range(5)]
    lines += ["", "SHUFFLED ANSWERS (should fall to guessing): "
              f"{np.mean(runs):.1%} over 5 shuffles (range {min(runs):.1%} to {max(runs):.1%}), "
              f"guessing {1 / n_slots:.0%}"]

    print("  one segmentation model left out ...")
    models = sorted(o for o in table["origin"].unique() if o != mq.REFERENCE)
    lines += ["", "ONE SEGMENTATION MODEL LEFT OUT OF TRAINING (its labels unseen):",
              "  left out    proofread found   wrong answers that chose it   its poor labels flagged"]
    for m in models:
        keep = table["origin"] != m
        share_m, best_m = found_share(table, details, train_rows=keep)
        wrong = best_m[best_m["origin"] != mq.REFERENCE]
        _, flagged = alarm_out_of_fold(table, details, train_rows=keep)
        mine = table["origin"] == m
        poor = mine & (table["true_dice"] < fp.POOR_DICE)
        lines.append(f"  {m:<10}  {share_m:>8.1%}          {(wrong['origin'] == m).sum():>3} of {len(wrong):<3}"
                     f"                   {(flagged & poor).sum()} of {poor.sum()}")

    print("  quality alarm ...")
    estimated, flagged = alarm_out_of_fold(table, details)
    models_only = table["origin"] != mq.REFERENCE
    a = pd.DataFrame({"file": table["image_id"] + "/" + table["slot"], "origin": table["origin"],
                      "dice": table["true_dice"], "estimated_dice": estimated,
                      "ask_expert": flagged, "deleted": 0.0})
    m = a[models_only]
    poor = m["dice"] < fp.POOR_DICE
    lines += ["", f"QUALITY ALARM on the {len(m)} model labels (poor = Dice below {fp.POOR_DICE}):",
              f"    poor labels flagged:        {(m['ask_expert'] & poor).sum()} of {poor.sum()}",
              f"    flagged in total:           {m['ask_expert'].sum()} of {len(m)}, "
              f"of which good (>= 0.90): {(m['ask_expert'] & (m['dice'] >= 0.9)).sum()}",
              f"    proofread labels flagged:   {a.loc[~models_only, 'ask_expert'].sum()} of {(~models_only).sum()}",
              f"    AURC: alarm {aurc(m['dice'], m['estimated_dice']):.3f}, random order "
              f"{float(np.mean(1 - m['dice'])):.3f}, perfect order {aurc(m['dice'], m['dice']):.3f}"]
    a.to_csv(out / "alarm_lamellae.csv", index=False)
    return lines, m

