"""python run.py PROJECT_PATH development | holdout"""

import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from adaptive import GRID, calibration, choose, features, predict, route
from PIL import Image
from prepare import cache, crop, digest, load, root
from scipy import ndimage as ndi
from scipy.stats import wasserstein_distance
from skimage.morphology import skeletonize
from skimage.segmentation import find_boundaries

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
phase = sys.argv[2]
if phase not in ("development", "holdout"):
    raise ValueError("Expected development or holdout")
fields = pd.read_csv(root / "fields.csv")
if not fields.key.is_unique or not fields.image_hash.is_unique:
    raise ValueError("Duplicate group or image")
names = ["adaptive.py", "run.py", "PLAN.md", "prepare.py", "fields.csv"]
hashes = {name: digest((root / name).read_bytes()) for name in names}
lock = root / "locked.json"
if phase == "holdout":
    rules = json.loads(lock.read_text())
    assert hashes == rules["hashes"]
    assert digest(lock.read_bytes()) == (root / "lock.sha256").read_text().strip()
else:
    if lock.exists():
        raise FileExistsError("Use a fresh directory to refit")
    rules = {"hashes": hashes}


def score(gt, ref, lab):
    pred = skeletonize(find_boundaries(lab))
    pred[:2] = pred[-2:] = False
    pred[:, :2] = pred[:, -2:] = False

    def near(mask):
        return ndi.distance_transform_edt(~mask) <= 2 if mask.any() else mask

    precision = (pred & near(ref)).sum() / max(1, pred.sum())
    recall = (ref & near(pred)).sum() / max(1, ref.sum())
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    x = gt[gt > 0].astype("int64")
    y = lab[gt > 0].astype("int64")
    a, b = np.bincount(x), np.bincount(y)
    ids, n = np.unique(x * len(b) + y, return_counts=True)
    split = np.average(np.log2(a[ids // len(b)] / n), weights=n)
    merge = np.average(np.log2(b[ids % len(b)] / n), weights=n)
    area = a[1:][a[1:] > 0]
    other = b[1:][b[1:] > 0]

    def distance(u, v):
        return wasserstein_distance(u, v) if len(v) else np.nan

    def border(obj):
        return sum(np.unique(np.r_[obj[0], obj[-1], obj[:, 0], obj[:, -1]]) > 0)

    return dict(
        precision=precision,
        recall=recall,
        f1=f1,
        split=split,
        merge=merge,
        count_error=abs(len(area) - len(other)) / len(area),
        area_w1=distance(area, other),
        diameter_w1=distance(2 * np.sqrt(area / np.pi), 2 * np.sqrt(other / np.pi)),
        reference_n=len(area),
        predicted_n=len(other),
        ref_border=border(gt),
        pred_border=border(np.where(gt > 0, lab, 0)),
        coverage=(lab > 0).mean(),
    )


def select_A(scores):
    avg = (
        scores[scores.setting.str.startswith("A")]
        .groupby("setting")
        .mean(numeric_only=True)
    )
    cost = avg[["split", "merge", "precision", "recall"]].copy()
    cost[["precision", "recall"]] *= -1
    front = [
        k
        for k, r in cost.iterrows()
        if not ((cost <= r).all(axis=1) & (cost < r).any(axis=1)).any()
    ]
    avg = avg.loc[front]
    avg["vi"] = avg.split + avg["merge"]
    return (
        avg[avg.f1 >= avg.f1.max() - 0.01]
        .sort_values(["vi", "count_error", "recall"], ascending=[True, True, False])
        .index[0]
    )


def fit(ds, feat, scores):
    axes = ["sigma", "depth", "spacing"]
    lookup = scores.set_index(["key", "setting"]).f1
    rows = []
    for key, f in feat.iterrows():
        train = feat.drop(key)
        cal = calibration(train)
        sub = scores[scores.key != key]
        a = select_A(sub)
        avg = sub.groupby("setting").f1.mean()
        fallback = a if avg[a] > avg["fixed"] else "fixed"
        for axis in axes:
            c = choose(f, cal, axis)
            row = dict(key=key, axis=axis, C=lookup[key, c], selected=c)
            for router in ["threshold", "adaptive", "q25", "q50", "q75"]:
                rule = dict(
                    cal=cal,
                    A=a,
                    fallback=fallback,
                    router=router,
                    cut=train.density.quantile(float(router[1:]) / 100)
                    if router.startswith("q")
                    else None,
                )
                row[router] = lookup[key, route(f, rule, c)]
            rows.append(row)
    cv = pd.DataFrame(rows)
    cv.to_csv(root / (ds + "_folds.csv"), index=False)
    axis = cv.groupby("axis").C.mean().idxmax()
    means = cv[cv.axis == axis].mean(numeric_only=True)
    constant = means[["threshold", "adaptive"]].idxmax()
    switch = means[["q25", "q50", "q75"]].idxmax()
    router = switch if means[switch] > means[constant] + 0.01 else constant
    a = select_A(scores)
    avg = scores.groupby("setting").f1.mean()
    return dict(
        A=a,
        cal=calibration(feat),
        axis=axis,
        router=router,
        cut=feat.density.quantile(float(router[1:]) / 100)
        if router.startswith("q")
        else None,
        fallback=a if avg[a] > avg["fixed"] else "fixed",
        diagnostic_cut=feat.density.quantile(float(switch[1:]) / 100),
    )


def evaluate(ds, row, z):
    folder = root / "maps" / row.key
    folder.mkdir(exist_ok=True, parents=True)
    record = folder / "result.json"
    if record.exists():
        saved = json.loads(record.read_text())
        assert saved["hashes"] == hashes and saved["phase"] == phase
        return saved["features"], saved["scores"]
    full, gt = load(z, row.member, ds)
    assert (
        digest(full.tobytes()) == row.image_hash
        and digest(gt.tobytes()) == row.label_hash
    )
    section = crop(full)
    im = full[section]
    f = features(im)
    fixed, markers, raw = predict(im, "fixed")
    f.update(
        key=row.key,
        dataset=ds,
        density=1e4 * markers / im.size,
        raw_density=1e4 * raw / im.size,
    )
    if phase == "development":
        configs = {k: k for k in GRID}
    else:
        rule = rules[ds]
        c = choose(f, rule["cal"], rule["axis"])
        configs = dict(A=rule["A"], B="fixed", C=c, D=route(f, rule, c))
        diagnostic = dict(rule, router="quartile", cut=rule["diagnostic_cut"])
        configs["switch_probe"] = route(f, diagnostic, c)
    gt = gt[section]
    ref = skeletonize(find_boundaries(gt) if ds == "SEM" else gt == 0)
    ref[:2] = ref[-2:] = False
    ref[:, :2] = ref[:, -2:] = False
    assert ref.any()
    area = np.bincount(gt.ravel())[1:]
    f["diameter"] = np.median(2 * np.sqrt(area[area > 0] / np.pi))
    for name, array in [
        ("input", im),
        ("reference", ref.astype("uint8") * 255),
        ("proxy", gt.astype("uint16")),
    ]:
        Image.fromarray(array).save(folder / (name + ".png"))
    saved = {}
    results = []
    for method, setting in configs.items():
        if setting not in saved:
            lab = fixed if setting == "fixed" else predict(im, setting)[0]
            saved[setting] = score(gt, ref, lab)
            Image.fromarray(lab.astype("uint16")).save(folder / (setting + ".png"))
        results.append(
            dict(
                dataset=ds,
                key=row.key,
                method=method,
                setting=setting,
                **saved[setting],
            )
        )
    record.write_text(
        json.dumps(
            dict(hashes=hashes, phase=phase, features=f, scores=results), default=float
        )
    )
    return f, results


all_scores = []
all_features = []
for ds, archive in [("SEM", "seg6"), ("RG", "Grain.zip")]:
    with ZipFile(cache / archive) as z:
        subset = fields[(fields.dataset == ds) & (fields.split == phase)]
        for row in subset.itertuples():
            f, s = evaluate(ds, row, z)
            all_features.append(f)
            all_scores.extend(s)
            print(row.key, flush=True)
    if phase == "development":
        features_df = pd.DataFrame(all_features).query("dataset==@ds").set_index("key")
        scores_df = pd.DataFrame(all_scores).query("dataset==@ds")
        rules[ds] = fit(ds, features_df, scores_df)
pd.DataFrame(all_scores).to_csv(root / (phase + ".csv"), index=False)
pd.DataFrame(all_features).to_csv(root / (phase + "_features.csv"), index=False)
if phase == "development":
    lock.write_text(json.dumps(rules, indent=2))
    (root / "lock.sha256").write_text(digest(lock.read_bytes()))
