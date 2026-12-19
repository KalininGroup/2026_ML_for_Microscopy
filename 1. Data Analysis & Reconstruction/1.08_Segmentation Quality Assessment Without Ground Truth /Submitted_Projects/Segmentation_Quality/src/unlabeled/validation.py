"""python main.py validate: validate, then freeze, with the label-free
cross-check, the 3D quality alarm and every robustness test.

Every number comes from ROIs that the tested model never saw:
  - leave one ROI out: the training examples made from that ROI's ground
    truth are removed before the model is trained;
  - nested: tree settings are chosen inside the loop, on the other ROIs only;
  - the alarm limit is set on training data only.

3D needs the real candidates with their true Dice. They come from
results/evaluation/true_quality_<dataset>.csv, written by 'python main.py
evaluate'. For the vesicles the training table also holds them, so the
vesicle part runs without it (but then without object F1).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import CACHE_DIR, DATASETS, SEED  # noqa: E402
from .metrics import spearman  # noqa: E402
from .model import (GOOD_DICE, ALARM_SHARE, apply_alarm, fit_alarm, fit_and_score, fit_pca,  # noqa: E402
                    forest_score, load_training, pca_score)

GRID = [{"leaf": leaf, "forests": forests} for leaf in (2, 3, 4) for forests in (1, 3)]
BANDS = (0.6, 0.8)  # bad below 0.6, medium 0.6 to 0.8, good above 0.8 (plan)
REAL_GROUP = "_0"   # training groups named <roi>_0 hold the real candidates, unchanged


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def real_candidates(prefix, out):
    """Real candidates of the ROIs with ground truth: cues and true Dice."""
    path = out / "evaluation" / f"true_quality_{prefix}.csv"
    if path.exists():
        return pd.read_csv(path), f"{path.name} (from 'evaluate')"
    if prefix == "CryoET":
        t = load_training(prefix)
        t = t[(t["deleted"] == 0) & t["volume_id"].str.endswith(REAL_GROUP)].copy()
        t["volume_id"] = t["source"]
        return t.reset_index(drop=True), "the training table (no object F1: run 'evaluate' first)"
    return None, None


def band(dice):
    return np.digitize(dice, BANDS)


def aurc(dice, trust):
    """Area under the risk-coverage curve: accept the most trusted first; risk
    is the mean (1 - Dice) of what has been accepted so far."""
    order = np.argsort(-np.asarray(trust), kind="stable")
    error = 1 - np.asarray(dice)[order]
    return float(np.mean(np.cumsum(error) / np.arange(1, len(error) + 1)))


def curve(dice, trust):
    order = np.argsort(-np.asarray(trust), kind="stable")
    error = 1 - np.asarray(dice)[order]
    n = np.arange(1, len(error) + 1)
    return n / len(error), np.cumsum(error) / n


# --------------------------------------------------------------------------
# One dataset
# --------------------------------------------------------------------------
def rank_metrics(score, test):
    dice = test["dice"].to_numpy()
    return {"spearman": spearman(score, dice), "dice_lost": dice.max() - dice[np.argmax(score)]}


def leave_one_out(prefix, train, real, settings=None):
    """Score of every real candidate, each ROI by a model trained without it."""
    scores = pd.Series(np.nan, index=real.index)
    for roi in real["volume_id"].unique():
        test = real["volume_id"] == roi
        scores[test] = fit_and_score(train[train["source"] != roi], real[test], prefix, settings)
    return scores


def shuffled_test(prefix, train, real, runs=5):
    """Mean Spearman over the ROIs when the training answers (Dice) are shuffled
    within each training group: a model that learns real signal falls to about 0."""
    means = []
    for k in range(runs):
        rng = np.random.default_rng(SEED + k)
        fake = train.copy()
        fake["dice"] = fake.groupby("volume_id")["dice"].transform(
            lambda d: rng.permutation(d.to_numpy()))
        scores = leave_one_out(prefix, fake, real)
        means.append(np.mean([spearman(scores[g.index], g["dice"])
                              for _, g in real.groupby("volume_id")]))
    return means


def null_spearman(n, draws, rng):
    """Spearman of random orders of n distinct items (the 'no signal' case)."""
    ranks = np.argsort(rng.random((draws, n)), axis=1)
    d = ranks - np.arange(n)
    return 1 - 6 * (d ** 2).sum(axis=1) / (n * (n * n - 1))


def p_values(per_roi, sizes, draws=200_000):
    """One-sided p-value of each ROI's Spearman, and of their mean, against random order."""
    rng = np.random.default_rng(SEED)
    null = {roi: null_spearman(sizes[roi], draws, rng) for roi in per_roi["roi"]}
    p = {roi: float((null[roi] >= rho - 1e-9).mean())
         for roi, rho in zip(per_roi["roi"], per_roi["spearman"])}
    mean_null = np.mean([null[roi] for roi in per_roi["roi"]], axis=0)
    p_mean = float((mean_null >= per_roi["spearman"].mean() - 1e-9).mean())
    return p, p_mean


def nested(prefix, train, real):
    """Leave one ROI out; inside, choose the tree settings on the other ROIs."""
    rois = list(real["volume_id"].unique())
    scores, picks = pd.Series(np.nan, index=real.index), {}
    for roi in rois:
        inner = [r for r in rois if r != roi]
        best, best_value = None, -np.inf
        for settings in GRID:
            values = []
            for r in inner:
                rows = train[~train["source"].isin([roi, r])]
                test = real[real["volume_id"] == r]
                values.append(spearman(fit_and_score(rows, test, prefix, settings), test["dice"]))
            if np.nanmean(values) > best_value:
                best, best_value = settings, np.nanmean(values)
        picks[roi] = best
        test = real["volume_id"] == roi
        scores[test] = fit_and_score(train[train["source"] != roi], real[test], prefix, best)
    return scores, picks


def deletion_test(train):
    """Vesicles: do copies with 10, 30 and 50% of the vesicles deleted score
    below the real candidates of their group? Each ROI held out in turn."""
    rows = []
    for roi in train["source"].unique():
        groups = train[(train["source"] == roi) & (train["deleted"] > 0).groupby(
            train["volume_id"]).transform("any")]
        if groups.empty:
            continue
        score = fit_and_score(train[train["source"] != roi], groups, "CryoET")
        groups = groups.assign(score=score)
        real = groups[groups["deleted"] == 0].groupby("volume_id")["score"]
        groups["real_mean"] = groups["volume_id"].map(real.mean())
        groups["real_min"] = groups["volume_id"].map(real.min())
        rows.append(groups[groups["deleted"] > 0])
    copies = pd.concat(rows)
    copies["drop"] = copies["score"] - copies["real_mean"]
    copies["below_all_real"] = copies["score"] < copies["real_min"]
    return copies.groupby("deleted").agg(copies=("drop", "size"), mean_score_drop=("drop", "mean"),
                                         below_every_real=("below_all_real", "mean"))


def damage_type_test(train, real, prefix, base):
    """Placenta: leave one kind of simulated damage out of training."""
    rows = []
    single = sorted(k for k in train["kind"].dropna().unique() if "+" not in k)
    for kind in single:  # also drop every combination that contains this kind
        rows_kind = train[~train["kind"].fillna("").str.split("+").apply(lambda ks: kind in ks)]
        scores = leave_one_out(prefix, rows_kind, real)
        for roi, g in real.groupby("volume_id"):
            rows.append({"left_out": kind, "roi": roi,
                         "spearman": spearman(scores[g.index], g["dice"]),
                         "with_all_kinds": base[roi]})
    return pd.DataFrame(rows)


def alarm_test(prefix, train, real):
    """Fit the alarm without each ROI in turn and test it on that ROI's real
    candidates and, for the vesicles, on its copies with vesicles deleted."""
    rows = []
    for roi in real["volume_id"].unique():
        alarm = fit_alarm(train[train["source"] != roi], prefix)
        tests = [real[real["volume_id"] == roi].assign(deleted=0.0)]
        if "deleted" in train:
            copies = train[(train["source"] == roi) & (train["deleted"] > 0)]
            tests.append(copies.drop_duplicates(["file", "deleted"]))
        for test in tests:
            estimate, flagged = apply_alarm(alarm, test, prefix)
            rows.append(pd.DataFrame({"roi": roi, "file": test["file"].to_numpy(),
                                      "deleted": test["deleted"].to_numpy(),
                                      "dice": test["dice"].to_numpy(), "estimated_dice": estimate,
                                      "ask_expert": flagged, "limit": alarm["limit"]}))
    return pd.concat(rows, ignore_index=True)


def photo_test(train, real):
    """Problem 13: does the image contrast help as a model input (vesicles)?
    Compared on the shape-only model of the real candidates."""
    path = CACHE_DIR / "photo_CryoET.csv"
    if not path.exists():
        return None, "no photo contrasts saved yet (run 'python main.py rank --only vesicles')"
    contrast = pd.read_csv(path).drop_duplicates("file").set_index("file")["photo_contrast"]
    real = real.assign(photo_contrast=real["file"].map(contrast))
    if real["photo_contrast"].isna().any():
        return None, "photo contrast missing for some ground-truth candidates"
    cfg = dict(DATASETS["CryoET"], leaf=2, cues=[c for c in DATASETS["CryoET"]["cues"] if c != "volume"])
    rows = []
    for roi, test in real.groupby("volume_id"):
        others = real[real["volume_id"] != roi]
        without = forest_score(others, test, cfg)
        with_photo = forest_score(others, test, dict(cfg, cues=cfg["cues"] + ["photo_contrast"]))
        rows.append({"roi": roi, "without": spearman(without, test["dice"]),
                     "with_photo_contrast": spearman(with_photo, test["dice"])})
    table = pd.DataFrame(rows)
    keep = bool((table["with_photo_contrast"] > table["without"]).all())
    return table, ("KEEP: better in every held-out ROI" if keep else
                   "DO NOT KEEP: not better in every held-out ROI (the rule fixed beforehand)")


def validate_3d(prefix, out):
    name = DATASETS[prefix]["name"]
    real, origin = real_candidates(prefix, out)
    if real is None or real["volume_id"].nunique() < 2:
        return [f"{name.upper()}: skipped, run 'python main.py evaluate' first "
                f"(needs the real candidates of the ROIs with ground truth)"], None
    train = load_training(prefix)
    print(f"\n{name}: {real['volume_id'].nunique()} ROIs with ground truth, "
          f"{len(real)} real candidates (from {origin})")
    print("  leave one ROI out, today's settings ...")
    today = leave_one_out(prefix, train, real)
    print("  nested loop over tree settings ...")
    tuned, picks = nested(prefix, train, real)

    per_roi = []
    for roi, g in real.groupby("volume_id"):
        others = train[train["source"] != roi]
        pca = pca_score(fit_pca(others, prefix), g, prefix)
        row = {"roi": roi, **rank_metrics(today[g.index].to_numpy(), g),
               "spearman_nested": spearman(tuned[g.index], g["dice"]),
               "dice_lost_nested": rank_metrics(tuned[g.index].to_numpy(), g)["dice_lost"],
               "nested_pick": f"leaf {picks[roi]['leaf']}, forests {picks[roi]['forests']}",
               "random_dice_lost": g["dice"].max() - g["dice"].mean(),
               "volume_spearman": spearman(g["volume"], g["dice"]),
               "volume_dice_lost": rank_metrics(g["volume"].to_numpy(), g)["dice_lost"],
               "pca_spearman": spearman(pca, g["dice"]),
               "pca_vs_score": spearman(pca, today[g.index])}
        if "object_f1" in g:
            row["spearman_object_f1"] = spearman(today[g.index], g["object_f1"])
            row["dice_vs_object_f1"] = spearman(g["dice"], g["object_f1"])
        per_roi.append(row)
    per_roi = pd.DataFrame(per_roi)
    sizes = real.groupby("volume_id").size().to_dict()
    p, p_mean = p_values(per_roi, sizes)
    per_roi["p_value"] = per_roi["roi"].map(p)

    print("  shuffled answers ...")
    shuffled = shuffled_test(prefix, train, real)

    print("  quality alarm ...")
    alarm = alarm_test(prefix, train, real)
    extra = {"alarm": alarm, "per_roi": per_roi, "p_mean": p_mean, "shuffled": shuffled,
             "sizes": sizes}
    if prefix == "CryoET":
        print("  deleted-vesicle test ...")
        extra["deletion"] = deletion_test(train)
        print("  image measure test ...")
        extra["photo"] = photo_test(train, real)
    else:
        print("  leaving out one kind of damage at a time ...")
        base = dict(zip(per_roi["roi"], per_roi["spearman"]))
        extra["damage"] = damage_type_test(train, real, prefix, base)
    return report_3d(prefix, origin, extra), extra


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def summary(values):
    values = pd.Series(values).dropna()
    return f"mean {values.mean():.2f} (range {values.min():.2f} to {values.max():.2f})"


def alarm_lines(alarm, real_only=False):
    a = alarm[alarm["deleted"] == 0] if real_only else alarm
    poor, flagged = a["dice"] < GOOD_DICE, a["ask_expert"]
    found = (flagged & poor).sum()
    lines = [f"    poor candidates (true Dice < {GOOD_DICE}) flagged: {found} of {poor.sum()}",
             f"    good candidates flagged by mistake:          {(flagged & ~poor).sum()} of {(~poor).sum()}",
             f"    mean error of the estimated Dice:            "
             f"{(a['estimated_dice'] - a['dice']).abs().mean():.3f}",
             f"    candidates in the right band (<0.6, 0.6-0.8, >0.8): "
             f"{(band(a['dice']) == band(a['estimated_dice'])).mean():.0%}",
             f"    AURC: alarm {aurc(a['dice'], a['estimated_dice']):.3f}, random order "
             f"{float(np.mean(1 - a['dice'])):.3f}, perfect order {aurc(a['dice'], a['dice']):.3f}"]
    return lines, found, poor.sum(), (flagged & ~poor).sum(), (~poor).sum()


def alarm_verdict(found, poor, false, good):
    """Passes if it catches at least half of the poor candidates and flags at
    most 10% of the good ones (my pick, stated in the report)."""
    if poor == 0:
        return False, "cannot be judged: no poor candidates among the held-out ROIs"
    ok = found >= 0.5 * poor and false <= 0.10 * max(good, 1)
    return ok, ("PASSED" if ok else "FAILED") + (
        f": found {found} of {poor} poor, flagged {false} of {good} good "
        "(rule: at least half of the poor, at most 10% of the good)")


def report_3d(prefix, origin, x):
    name = DATASETS[prefix]["name"]
    p = x["per_roi"]
    lines = ["", "=" * 70, f"{name.upper()}: {len(p)} ROIs with ground truth", "=" * 70,
             f"Real candidates and true Dice from {origin}.",
             "Every ROI is scored by a model trained without any example made from it.",
             "", "RANKING (Spearman with true Dice: 1 = perfect order, 0 = random order)"]
    cols = ["roi", "spearman", "spearman_nested", "nested_pick", "dice_lost",
            "volume_spearman", "pca_spearman", "pca_vs_score"]
    cols += [c for c in ("spearman_object_f1", "dice_vs_object_f1") if c in p]
    lines += ["    " + l for l in p[cols].round(3).to_string(index=False).splitlines()]
    lines += ["",
              f"  Today's settings:   Spearman {summary(p['spearman'])}, "
              f"Dice lost at the top pick {summary(p['dice_lost'])}",
              f"  Nested (settings chosen inside the loop): Spearman {summary(p['spearman_nested'])}, "
              f"Dice lost {summary(p['dice_lost_nested'])}",
              "  The ranking keeps today's settings (frozen); the nested line is the honest estimate",
              "  of choosing settings without looking at the tested ROI.",
              f"  Baselines: random order Spearman 0 (expected), Dice lost {summary(p['random_dice_lost'])};",
              f"             volume alone Spearman {summary(p['volume_spearman'])}, "
              f"Dice lost {summary(p['volume_dice_lost'])}",
              f"  PCA score (no ground truth, step 10): Spearman with true Dice {summary(p['pca_spearman'])};",
              f"             agreement with our score {summary(p['pca_vs_score'])}"]
    if "spearman_object_f1" in p:
        lines += [f"  Object F1: our score vs object F1 {summary(p['spearman_object_f1'])}; "
                  f"Dice vs object F1 {summary(p['dice_vs_object_f1'])}"]
    if "p_value" in p:
        n = sorted(set(x["sizes"].values()))
        lines += ["", "CHANCE CHECK: how likely is each Spearman if the order were random?",
                  f"  (one-sided p-value, {', '.join(map(str, n))} candidates per ROI; "
                  "the ROI, not the candidate, is the independent unit)"]
        lines += [f"    {r}: Spearman {s:.2f}, p = {v:.4f}"
                  for r, s, v in zip(p["roi"], p["spearman"], p["p_value"])]
        lines.append(f"  Mean over the {len(p)} ROIs: {p['spearman'].mean():.2f}, p = {x['p_mean']:.6f}")
    if "shuffled" in x:
        s = x["shuffled"]
        lines += ["", "SHUFFLED ANSWERS (should fall to about 0): training Dice shuffled within "
                  "each training group,",
                  f"  mean Spearman {np.mean(s):.2f} over {len(s)} shuffles "
                  f"(range {min(s):.2f} to {max(s):.2f}); real answers {p['spearman'].mean():.2f}"]
    if "deletion" in x:
        d = x["deletion"]
        lines += ["", "DELETED VESICLES: copies with some vesicles removed, held-out ROIs",
                  "  share deleted   copies   mean score drop vs real   scored below every real one"]
        for share, r in d.iterrows():
            lines.append(f"  {share:>8.0%}        {int(r['copies']):>5}     {r['mean_score_drop']:>+8.3f}"
                         f"                 {r['below_every_real']:>5.0%}")
        drops = d["mean_score_drop"].to_numpy()
        falls = bool((drops < 0).all() and (np.diff(drops) < 0).all())
        lines.append("  Score falls each time: " + ("YES" if falls else "NO"))
    if "damage" in x:
        d = x["damage"]
        lines += ["", "ONE KIND OF DAMAGE LEFT OUT OF TRAINING"]
        lines += ["    " + l for l in d.round(3).to_string(index=False).splitlines()]
    if "photo" in x:
        table, verdict = x["photo"]
        lines += ["", "IMAGE MEASURE AS A MODEL INPUT: vesicle photo contrast"]
        if table is None:
            lines.append(f"  not tested: {verdict}")
        else:
            lines += ["    " + l for l in table.round(3).to_string(index=False).splitlines()]
            lines.append(f"  {verdict}")
    a = x["alarm"]
    text, found, poor, false, good = alarm_lines(a)
    verdict = alarm_verdict(found, poor, false, good)
    x["alarm_passed"] = verdict[0]
    lines += ["", "QUALITY ALARM: estimates each candidate's Dice on its own",
              f"  The limit is set on training data so that about {ALARM_SHARE:.0%} of good training",
              "  candidates fall below it. Tested on held-out ROIs"
              + (" (real candidates and copies with vesicles deleted):" if "deletion" in x else ":")]
    lines += text
    if "deletion" in x:
        lines += ["  Real candidates only:"] + alarm_lines(a, real_only=True)[0]
        by_share = a.groupby("deleted")["ask_expert"].mean()
        lines.append("  Share flagged by deleted share: "
                     + ", ".join(f"{s:.0%}: {v:.0%}" for s, v in by_share.items()))
    lines.append(f"  Verdict: {verdict[1]}")
    if not verdict[0]:
        lines.append("  So the 3D score is reported as RELATIVE ONLY: it orders candidates within a ROI,")
        lines.append("  but cannot say on its own whether a candidate is good.")
    return lines


def figure(alarms, path):
    """Risk-coverage curves of the 3D alarms on held-out ROIs."""
    fig, axes = plt.subplots(1, len(alarms), figsize=(3.6 * len(alarms), 3.2), squeeze=False,
                             layout="constrained")
    for ax, (name, a) in zip(axes[0], alarms.items()):
        for label, trust, style in (("alarm estimate", a["estimated_dice"], "-"),
                                    ("perfect order", a["dice"], "--")):
            x, y = curve(a["dice"], trust)
            ax.plot(x, y, style, color="#222222" if label == "alarm estimate" else "#888888",
                    label=f"{label} (AURC {aurc(a['dice'], trust):.3f})")
        ax.axhline(float(np.mean(1 - a["dice"])), color="#888888", ls=":",
                   label=f"random order ({float(np.mean(1 - a['dice'])):.3f})")
        ax.set_xlabel("share of candidates accepted (most trusted first)")
        ax.set_ylabel("mean error of accepted (1 - Dice)")
        ax.set_title(f"{name}: lower curve = better", loc="left")
        ax.legend(frameon=False, fontsize=8)
        ax.margins(x=0.02)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def validate(folder, out, only=None, jobs=2):
    """Write results/validation/: report.txt, tables and figures."""
    from . import readmes
    out_v = out / "validation"
    out_v.mkdir(parents=True, exist_ok=True)
    lines = ["UNLABELED - VALIDATION",
             "All numbers come from ROIs or images the model never saw in training."]
    alarms, verdicts = {}, {}
    for name, prefix in (("vesicles", "CryoET"), ("placenta", "WL")):
        if only not in (None, name):
            continue
        text, extra = validate_3d(prefix, out)
        lines += text
        if extra is not None:
            extra["per_roi"].to_csv(out_v / f"per_roi_{name}.csv", index=False)
            extra["alarm"].to_csv(out_v / f"alarm_{name}.csv", index=False)
            alarms[DATASETS[prefix]["name"]] = extra["alarm"]
            verdicts[name] = extra["alarm_passed"]
    if only in (None, "lamellae"):
        from .validation_lamellae import validate_lamellae
        text, lam_alarm = validate_lamellae(folder, out_v, jobs)
        lines += text
        if lam_alarm is not None:
            alarms["lamellae"] = lam_alarm
    if alarms:
        figure(alarms, out_v / "risk_coverage.png")
    report = "\n".join(lines)
    print("\n" + report)
    (out_v / "report.txt").write_text(report, encoding="utf-8")
    pd.Series(verdicts, dtype=bool).rename("alarm_passed").to_csv(out_v / "alarm_verdicts.csv")
    readmes.write_validation(out_v)
    return verdicts
