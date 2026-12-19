"""Evaluate the signal in noisy site patches with a fixed, independent baseline."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from index_site_batches import DATA, PAIRS, read_csv, sha256, write_csv
from molgenesis.site_patches import registration_stress, THREE_HEIGHTS
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import ExtraTreesClassifier

SIX = ("H", "CH3", "OH", "NH2", "CH2CH3", "COOH")
EIGHT = SIX + ("OCH3", "CHO")


def load_inputs(root):
    batches = read_csv(root / "batches.csv")
    samples, features = [], []
    for batch in batches:
        folder = root / "index" / f"MolGenesis_complex_{int(batch['batch']):03d}"
        path = folder / "patches.npz"
        if sha256(path) != batch["patches_sha256"]:
            raise ValueError(f"{path}: patch checksum mismatch")
        with np.load(path, allow_pickle=False) as data:
            rows = read_csv(folder / "site_labels.csv")
            if [r["sample_id"] for r in rows] != data["sample_id"].tolist():
                raise ValueError(f"{folder}: patch order mismatch")
            # Pool in 4 x 4 pixel blocks. Masked pixels do not enter the mean.
            x = data["noisy_hz"].reshape(100, 16, 7, 4, 7, 4)
            count = data["valid"].reshape(100, 1, 7, 4, 7, 4).sum(axis=(3, 5))
            features.append((x.sum(axis=(3, 5))/np.maximum(count, 1)).astype(np.float32))
            signals = read_csv(folder / "signals.csv")
            for r, signal in zip(rows, signals, strict=True):
                if r["sample_id"] != signal["sample_id"]:
                    raise ValueError(f"{folder}: signal order mismatch")
                samples.append(dict(**r, split=batch["split"], site_z_A=float(signal["site_z_A"])))
    if len({(s["mol_id"], s["split"]) for s in samples}) != len({s["mol_id"] for s in samples}):
        raise ValueError("Graph leakage")
    return samples, np.concatenate(features)


PRIMARY = {"test": "pentacene", "val": "pyrene", "challenge": "H2Pc"}


def score_subset(name, subset, labels, truth, pred, size):
    counts = Counter(zip(truth, pred, strict=True))
    correct = sum(counts[g, g] for g in labels)
    if sum(counts[g, k] for g in labels for k in labels) != len(truth):
        raise ValueError("Incomplete confusion matrix")
    row = dict(experiment=name, subset=subset, training=size, n=len(truth), correct=correct,
               accuracy=round(correct/len(truth), 5))
    for g in EIGHT:
        n = int((truth == g).sum())
        row[g] = round(counts[g, g]/n, 5) if n else ""
    for a, b in PAIRS:
        row[f"{a}_as_{b}"] = counts[a, b]
    matrix = [dict(experiment=name, subset=subset, truth=g, **{k: counts[g, k] for k in EIGHT})
              for g in labels]
    return row, matrix


def score(root, split, trees):
    start = time.monotonic()
    records, features = load_inputs(root)
    groups = np.array([s["site_group"] for s in records])
    variants = np.array([s["variant"] for s in records])
    cores = np.array([s["core"] for s in records])
    folds = np.array([s["split"] for s in records])
    depth = np.array([s["site_z_A"] for s in records])
    base = variants == "base"
    stress_ids = registration_stress(records)
    stress = np.array([s["panel_id"] in stress_ids for s in records])
    tips = ~np.isin(variants, ["rot180", "base"])
    splits = [k for k in PRIMARY if k in folds] if split == "all" else [split]
    held = np.isin(folds, splits)
    if not held.any() or not (folds == "train").any():
        raise ValueError("Training and held-out examples are required")
    results = {k: ([], [], []) for k in splits}
    for name, heights, labels, controls in (
        ("one", [0], SIX, False),
        ("three", list(THREE_HEIGHTS), SIX, False),
        ("all", list(range(16)), SIX, False),
        ("all_with_controls", list(range(16)), SIX, True),
        ("eight_class", list(range(16)), EIGHT, True),
    ):
        eligible = np.isin(groups, labels)
        train = (folds == "train") & eligible & (base | controls) & ~stress
        test = held & eligible & ~stress
        if set(labels) != set(groups[train]):
            raise ValueError("Missing classes")
        x = features[:, heights].reshape(len(features), -1)
        model = ExtraTreesClassifier(n_estimators=trees, class_weight="balanced",
                                     random_state=20261216, n_jobs=1)
        model.fit(x[train], groups[train])
        pred = np.full_like(groups, "")
        pred[test] = model.predict(x[test])
        if not np.isin(pred[test], labels).all():
            raise ValueError("Invalid predicted class")
        for fold in splits:
            report, confusions, predictions = results[fold]
            primary = PRIMARY[fold]
            evaluate = test & (folds == fold)
            for i in np.flatnonzero(evaluate):
                predictions.append(dict(experiment=name, sample_id=records[i]["sample_id"],
                                        truth=groups[i], predicted=pred[i], core=cores[i], variant=variants[i]))
            for subset, mask in (("base", base), (primary, base & (cores == primary)),
                                 ("other_cores", base & (cores != primary)),
                                 ("tip", tips), ("rotamer", variants == "rot180"),
                                 ("recessed", base & (depth < -.8)),
                                 ("middle", base & (depth >= -.8) & (depth < -.35)),
                                 ("high", base & (depth >= -.35))):
                chosen = mask & evaluate
                if not chosen.any():
                    continue
                row, matrix = score_subset(name, subset, labels, groups[chosen], pred[chosen], int(train.sum()))
                report.append(row)
                confusions.extend(matrix)
                if subset in ("base", primary):
                    print(name, fold, subset, row["correct"], "/", row["n"], row["accuracy"], flush=True)
    for fold, (report, confusions, predictions) in results.items():
        out = root / ("probe_" + fold)
        out.mkdir(exist_ok=True)
        write_csv(out / "scores.csv", report)
        write_csv(out / "confusion.csv", confusions)
        write_csv(out / "predictions.csv", predictions)
        settings = dict(stacks=len(records), excluded_stress_panels=sorted(stress_ids),
                        train_cores=sorted(set(cores[folds == "train"].tolist())),
                        held_out_cores=sorted(set(cores[folds == fold].tolist())), seed=20261216,
                        trees=trees, features="noisy_hz, 4x4 mean pooling, 7x7 cells per layer",
                        three_layers=list(THREE_HEIGHTS), sklearn=sklearn_version,
                        elapsed_s=round(time.monotonic() - start, 1))
        (out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA / "MolGenesis_site_run")
    parser.add_argument("--split", choices=("val", "test", "challenge", "all"), default="val")
    parser.add_argument("--trees", type=int, default=96)
    args = parser.parse_args()
    score(args.root, args.split, args.trees)
