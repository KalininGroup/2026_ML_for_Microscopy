"""The four commands: rank (3D and 2D), evaluate and train."""
import argparse
import sys

import joblib
import numpy as np
import pandas as pd

from . import readmes
from .config import DATASETS, MODEL_DIR, TRAINING_DIR
from .features import measure
from .files import check_volumes, find_volumes
from .metrics import spearman, true_quality
from .model import apply_alarm, fit_alarm, fit_and_score, fit_pca, load_training, pca_score
from .placement import check_placement
from .preprocessing.masks import read_mask
from .simulate import copies_without_vesicles, damaged_set, vesicle_groups


def rank_3d(folder, out, prefix, jobs):
    volumes = find_volumes(folder, prefix)
    if not volumes:
        return False
    print(f"\n=== {DATASETS[prefix]['name'].upper()} ===")
    out = out / readmes.FOLDERS[prefix]
    out.mkdir(parents=True, exist_ok=True)
    # Remove rankings of an earlier run first, so a failed run never leaves
    # old or partial submission files behind that look valid.
    for old in [out / f"ranking_{prefix}_all.csv", out / f"scores_{prefix}.csv",
                out / "README.txt", out / f"review_list_{prefix}.csv",
                *(out / f"ranking_{prefix}").glob("*.csv")]:
        old.unlink(missing_ok=True)
    problems = check_volumes(volumes)
    table, errors = measure(volumes, prefix, jobs)
    missing = [e for e in errors if "FileNotFoundError" in e or "No such file" in e]
    if missing:
        # Files that vanished mean the data is incomplete or was moved: a ranking
        # now would be invalid, so stop. Measured candidates are cached.
        for e in missing[:10]:
            print("ERROR:", e)
        if len(missing) > 10:
            print(f"ERROR: ... and {len(missing) - 10} more")
        sys.exit(f"\nERROR: {len(missing)} of {sum(len(d['candidates']) for d in volumes.values())} "
                 f"{DATASETS[prefix]['name']} candidates were not found, so no ranking was "
                 "written.\nCheck that the data is complete and is not moved while the program "
                 "runs, then run the same command again.")
    # A candidate that exists but cannot be read stays in the ranking, last.
    owner = {f.name: v for v, d in volumes.items() for f in d["candidates"]}
    broken = [e.split(":")[0] for e in errors]
    problems += [f"{e} (ranked last)" for e in errors]
    table["broken"] = False
    if broken:
        table = pd.concat([table, pd.DataFrame({"volume_id": [owner[b] for b in broken],
                                                "file": broken, "broken": True})],
                          ignore_index=True)
    train = load_training(prefix)
    table["score"] = fit_and_score(train, table, prefix)
    table.loc[table["broken"], "score"] = np.nan
    # label-free cross-check. Where it disagrees with our score, look by eye.
    table["pca_score"] = pca_score(fit_pca(train, prefix), table, prefix)
    disagree = [v for v, g in table[~table["broken"]].groupby("volume_id")
                if len(g) > 2 and spearman(g["pca_score"], g["score"]) < 0]
    problems += [f"{v}: the PCA cross-check disagrees with our order, please look at it by eye"
                 for v in disagree]
    # quality alarm, only if it passed 'validate'
    alarm_status = alarm_state(out.parent, readmes.FOLDERS[prefix])
    if alarm_status == "passed":
        estimate, flagged = apply_alarm(fit_alarm(train, prefix), table, prefix)
        table["estimated_dice"], table["ask_expert"] = estimate, flagged & ~table["broken"]
        problems += [f"{f}: estimated Dice {e:.2f}, below the alarm limit: ask an expert"
                     for f, e in table.loc[table["ask_expert"], ["file", "estimated_dice"]].values]
    if prefix == "CryoET":
        table, placement_problems = check_placement(volumes, table, jobs)
        problems += placement_problems
        problems += [f"{name}: may be in the wrong place, please look at it"
                     for name in table.loc[table["misplaced"], "file"]]
        if not placement_problems and not table["misplaced"].any():
            print("Placement check passed for all candidates")
    for text in problems:
        print("WARNING:", text)
    table["rank"] = table.groupby("volume_id")["score"].rank(
        ascending=False, method="first", na_option="bottom").astype(int)
    table = table.sort_values(["volume_id", "rank"])
    table.drop(columns=["cache_version", "file_stamp"], errors="ignore").to_csv(
        out / f"scores_{prefix}.csv", index=False)
    if "ask_expert" in table:
        review = table[table["ask_expert"]].sort_values("estimated_dice")
        review[["volume_id", "file", "estimated_dice", "rank"]].to_csv(
            out / f"review_list_{prefix}.csv", index=False)
    # Submission files: a single column "file", best candidate first
    per_volume = out / f"ranking_{prefix}"
    per_volume.mkdir(exist_ok=True)
    for v, g in table.groupby("volume_id"):
        g[["file"]].to_csv(per_volume / f"{v}.csv", index=False)
    table[["file"]].to_csv(out / f"ranking_{prefix}_all.csv", index=False)
    readmes.write_3d(out, prefix, table, problems, alarm_status, disagree)
    print(f"Ranked all {len(table)} candidates in {table['volume_id'].nunique()} volumes")
    best = table[table["rank"] == 1].set_index("volume_id")["file"]
    print("Best candidate of the first volumes:")
    print(best.head(5).to_string(header=False))
    return True


def alarm_state(results, name):
    """'passed', 'failed' or 'not validated', from results/validation."""
    path = results / "validation" / "alarm_verdicts.csv"
    if not path.exists():
        return "not validated"
    verdicts = pd.read_csv(path, index_col=0)["alarm_passed"]
    if name not in verdicts:
        return "not validated"
    return "passed" if bool(verdicts[name]) else "failed"


def rank_2d(folder, out, jobs):
    """Lamellae: find the proofread label (see find_proofread.py)."""
    from .lamellae import find_proofread as fp
    from .lamellae import unlabeled_qc as mq
    csv = mq.find_csv(folder, "data.csv")
    if csv is None:
        return False
    print("\n=== LAMELLAE ===")
    data = mq.Dataset(csv.parent)
    out2 = out / "lamellae"
    out2.mkdir(parents=True, exist_ok=True)
    for old in ("proofread_answers.csv", "quality_alarm.csv", "review_list_lamellae.csv",
                "proofread_report.txt",
                "proofread_model.joblib", "README.txt", "ranking_lamellae_all.csv",
                *(p.name for p in (out2 / "ranking_lamellae").glob("*.csv"))):
        (out2 / old).unlink(missing_ok=True)
        (out2 / "ranking_lamellae" / old).unlink(missing_ok=True)
    model = MODEL_DIR / "proofread_model.joblib"
    args = argparse.Namespace(jobs=jobs, recompute=False, model=model)
    trained = mq.find_csv(csv.parent, "key.csv") is not None
    if trained:
        problems = fp.train(data, out2, args)
        # Keep the trained model where 'rank' looks for it on data without key.csv
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        (out2 / "proofread_model.joblib").replace(model)
        print(f"Model saved to {model}")
    elif model.exists():
        problems = fp.predict(data, out2, args)
    else:
        print("Skipped: no key.csv here and no proofread_model.joblib in models/")
        return True
    problems += write_lamellae_ranking(data, out2)
    readmes.write_lamellae(out2, data, trained, problems)
    return True


def write_lamellae_ranking(data, out):
    """Submission file: within each image, labels by their probability of being
    the proofread one, best first. The file names are the label paths as
    written in data.csv. An image that could not be measured keeps its labels
    in slot order, after a warning."""
    answers = pd.read_csv(out / "proofread_answers.csv", index_col=0)
    columns = [f"p_{s}" for s in data.slots]
    rows, problems = [], []
    for image_id in data.table.index:
        if image_id in answers.index:
            p = answers.loc[image_id, columns].astype(float)
            order = [c[2:] for c in p.sort_values(ascending=False, kind="stable").index]
        else:
            order = list(data.slots)
            problems.append(f"{image_id}: not measured, its labels are in slot order")
        rows += [{"image_id": image_id, "file": data.table.at[image_id, f"label_{s}"]} for s in order]
    table = pd.DataFrame(rows)
    table[["file"]].to_csv(out / "ranking_lamellae_all.csv", index=False)
    per_image = out / "ranking_lamellae"
    per_image.mkdir(exist_ok=True)
    for image_id, g in table.groupby("image_id", sort=False):
        g[["file"]].to_csv(per_image / f"{image_id}.csv", index=False)
    print(f"Ranked the labels of all {table['image_id'].nunique()} images")
    return problems


def evaluate(folder, out, jobs):
    """Rank volumes with ground truth, never training on the tested volume."""
    out = out / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    lines = ["UNLABELED - 3D EVALUATION",
             "The tested volume is never used for training.",
             "Spearman: 1 = perfect order, 0 = random order."]
    for prefix in DATASETS:
        volumes = {v: d for v, d in find_volumes(folder, prefix).items() if d["gt"]}
        if len(volumes) < 2:
            continue
        table, _ = measure(volumes, prefix, jobs)
        objects = prefix == "CryoET"
        table = table.merge(true_quality(volumes, objects), on="file")
        train = load_training(prefix)
        lines += ["", f"{DATASETS[prefix]['name']} ({len(volumes)} volumes)"]
        rho, loss, rho_f1, dice_f1 = [], [], [], []
        for v in volumes:
            test = table[table["volume_id"] == v]
            score = fit_and_score(train[train["source"] != v], test, prefix)
            rho.append(spearman(score, test["dice"]))
            loss.append(test["dice"].max() - test["dice"].to_numpy()[score.argmax()])
            if objects:
                rho_f1.append(spearman(score, test["object_f1"]))
                dice_f1.append(spearman(test["dice"], test["object_f1"]))
        lines += [f"  Spearman per volume: {', '.join(f'{v} {r:.2f}' for v, r in zip(volumes, rho))}",
                  f"  Mean Spearman:       {np.mean(rho):.2f}",
                  f"  Mean Dice lost by taking the top-ranked candidate "
                  f"instead of the true best: {np.mean(loss):.3f}"]
        if objects:
            lines += ["  Object F1 (share of single vesicles found, IoU > 0.5):",
                      f"    Spearman of our score with object F1: "
                      f"{', '.join(f'{v} {r:.2f}' for v, r in zip(volumes, rho_f1))}"
                      f"  (mean {np.mean(rho_f1):.2f})",
                      f"    Spearman of Dice with object F1:      "
                      f"{', '.join(f'{v} {r:.2f}' for v, r in zip(volumes, dice_f1))}"
                      f"  (mean {np.mean(dice_f1):.2f})"]
        table.drop(columns=[c for c in table if c.startswith(("cache_", "file_stamp"))],
                   errors="ignore").to_csv(out / f"true_quality_{prefix}.csv", index=False)
    report = "\n".join(lines)
    print("\n" + report)
    (out / "report_3d.txt").write_text(report, encoding="utf-8")
    readmes.write_evaluation(out)


def train(folder, out, jobs, only=None):
    for prefix, cfg in DATASETS.items():
        if only and {"CryoET": "vesicles", "WL": "placenta"}[prefix] != only:
            continue  # --only: leave the other training table untouched
        volumes = {v: d for v, d in find_volumes(folder, prefix).items() if d["gt"]}
        if not volumes:
            continue
        print(f"\nTraining examples for {cfg['name']}")
        if prefix == "CryoET":  # real candidates, some with vesicles deleted
            rows = joblib.Parallel(n_jobs=jobs)(
                joblib.delayed(copies_without_vesicles)(v, d["candidates"], d["gt"])
                for v, d in volumes.items())
            table = vesicle_groups(pd.DataFrame(sum(rows, [])))
        else:  # too few volumes: simulate damage instead
            step = cfg["step"]
            blocks = {v: read_mask(d["gt"])[::step, ::step, ::step].copy()
                      for v, d in volumes.items()}
            todo = []
            for extreme, random_blocks in ((False, 70), (True, 100)):
                todo += [(gt, v, n, extreme) for v, gt in blocks.items() for n in range(40)]
                todo += [(None, "random", n, extreme) for n in range(random_blocks)]
            rows = joblib.Parallel(n_jobs=jobs)(joblib.delayed(damaged_set)(*t) for t in todo)
            table = pd.DataFrame(sum(rows, []))
        table.to_csv(TRAINING_DIR / f"training_{prefix}.csv", index=False)
        print(f"Wrote training_{prefix}.csv with {len(table)} examples")
