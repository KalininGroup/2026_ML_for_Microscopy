"""Fit the combiner on copies of our own predictions, check it, freeze it, and score feature tables (T013).

Never reads the ground truth or `key.csv`. The copies table (T015) has the layout of `hack.common.combine`.

    fit    trains on `<dataset>_copies.parquet`, runs the checks (folds held out by group, leave one kind out,
           importances, partial dependence, spectral cross-check), and saves the frozen model and the equal-rank
           baseline in `$RESULTS_DIR/<user>/combiner/<dataset>/`.
    score  loads the frozen model and scores a feature table (one row per prediction). Writes `scores.parquet` in the
           CONTRACTS.md layout (methods `combiner` and `equal_rank`) and, for FIB-SEM, `fibsem_picks.csv` (the
           slot with the highest combiner score per image). Runs unchanged on the hidden FIB-SEM set, after
           `scripts/fibsem_features.py` has made its feature table. Exact ties in the combiner score (common: the
           trees are shallow) are broken by the equal-rank score.

Variants (T033): `--variant NAME` uses `$RESULTS_DIR/<user>/combiner/<dataset>_<NAME>/` instead of `<dataset>/`, and
`fit --param name=value` (repeatable) overrides any `HistGradientBoostingClassifier` setting of `combine.DEFAULTS`, in
the final model and in every check. `fit` writes `fit_time.json` (the final fit alone and the whole command).
`exam` scores one fitted variant on T031's exam damages (never in training), held out by group, with folds fixed by
group name so that every variant is tested on the same split: `check_exam.csv`.

Usage:
    uv run python scripts/combine_scores.py fit --dataset fibsem [--copies PATH] [--folds 5] [--model-dir DIR]
        [--variant d3_v1 --param max_depth=3 --param max_leaf_nodes=8]
    uv run python scripts/combine_scores.py score --dataset fibsem [--features PATH] [--model-dir DIR] [--out DIR]
        [--variant d3_v1]
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from hack.common import combine, paths  # noqa: E402
from hack.common import combine_checks as cc  # noqa: E402

KEYS = ["dataset", "volume", "pred_id"]
TIE_EPS = 1e-6


def model_dir(dataset: str, variant: str | None = None) -> Path:
    return paths.results("combiner", f"{dataset}_{variant}" if variant else dataset)


def parse_params(items: list[str] | None) -> dict:
    """`["max_depth=3", "learning_rate=0.1"]` -> {"max_depth": 3, "learning_rate": 0.1}; non-literals stay strings."""
    out = {}
    for item in items or []:
        name, sep, value = item.partition("=")
        if not sep or not name.strip():
            raise SystemExit(f"--param wants name=value, got {item!r}")
        try:
            out[name.strip()] = ast.literal_eval(value.strip())
        except (ValueError, SyntaxError):
            out[name.strip()] = value.strip()
    return out


def _summary(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    return df.groupby(by)[["auc", "pair_acc", "nuisance_drop"]].agg(["mean", "std", "min"]).round(3)


def _pdp_figure(model, originals, copies, feats, ctx, out: Path) -> pd.DataFrame:
    n = len(feats)
    fig, axes = plt.subplots((n + 3) // 4, 4, figsize=(16, 3.2 * ((n + 3) // 4)), squeeze=False)
    tables = []
    for ax, f in zip(axes.flat, feats):
        t = cc.partial_dependence(model, originals, f, by=ctx, n_bins=3, grid_from=copies)
        tables.append(t)
        for b, g in t.groupby("bin", sort=False):
            ax.plot(g["value"], g["score"], marker=".", label=b)
        ax.set_title(f, fontsize=9)
        ax.set_ylabel("mean score")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    if ctx:
        axes.flat[0].legend(title=ctx, fontsize=7, title_fontsize=7)
    fig.suptitle("Partial dependence: mean score of the originals when one feature is set to a value "
                 "(grid over all copies), split by " + (ctx or "nothing"))
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return pd.concat(tables) if tables else pd.DataFrame()


def cmd_fit(args) -> None:
    t = time.time()
    path = Path(args.copies or paths.results("training", f"{args.dataset}_copies.parquet"))
    copies = pd.read_parquet(path)
    copies = copies[copies["dataset"] == args.dataset].reset_index(drop=True)
    out = Path(args.model_dir) if args.model_dir else model_dir(args.dataset, args.variant)
    out.mkdir(parents=True, exist_ok=True)
    params = parse_params(args.param)
    kinds = copies["copy_kind"].value_counts().to_dict()
    print(f"{len(copies)} copies from {path.name}, {copies['group'].nunique()} groups, kinds {kinds}")
    print(f"params: {combine.DEFAULTS | params} -> {out}")

    cv = cc.group_cv(copies, n_folds=args.folds, **params)
    cv.to_csv(out / "check_group_cv.csv", index=False)
    print("\nFolds held out by group (auc: original-like vs bad; pair_acc: original above its own bad copies;"
          " nuisance_drop: original minus image-nuisance copy, near 0 is right)")
    print(_summary(cv, ["method"]))

    for by in ("damage", "copy_kind"):
        if copies.loc[copies["copy_kind"] != "original", by].nunique() < 2:
            continue
        lko = cc.leave_kind_out(copies, by=by, n_folds=args.folds, **params)
        lko.to_csv(out / f"check_leave_{by}_out.csv", index=False)
        print(f"\nLeave one {by} out (unseen) against seen in training")
        print(lko.groupby([by, "setting"])[["pair_acc", "nuisance_drop"]].mean().unstack().round(3))

    t_fit = time.time()
    model = combine.fit(copies, **params)
    fit_s = time.time() - t_fit
    model.save(out / "model")
    originals = copies[copies["copy_kind"] == "original"]
    joblib.dump(combine.EqualRank.fit(originals), out / "equal_rank.joblib")

    imp = cc.importance(model, copies)
    spec = cc.spectral_weights(originals)
    weights = pd.DataFrame({"importance_in_sample": imp, "spectral": spec})
    weights.index.name = "feature"
    weights.to_csv(out / "check_weights.csv")
    top = imp[imp.index.isin(model.quality)].head(12)
    print("\nPermutation importance (in sample) of the top quality features, with the spectral weight")
    print(weights.loc[top.index].round(3))
    print("Spearman rho between the two orderings (quality features):",
          round(weights.loc[model.quality].corr(method="spearman").iloc[0, 1], 3))

    ctx = cc.context_for_bins(originals, list(imp[imp.index.isin(model.context)].index))
    pdp = _pdp_figure(model, originals, copies, list(top.index[:8]), ctx, out / "pdp.png")
    pdp.to_csv(out / "check_pdp.csv", index=False)
    total_s = time.time() - t
    timing = {"dataset": args.dataset, "variant": args.variant, "params": model.info["params"],
              "copies": str(path), "n_rows": len(copies), "final_fit_s": round(fit_s, 2), "total_s": round(total_s, 1),
              "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}
    (out / "fit_time.json").write_bytes(json.dumps(timing, indent=1).encode())
    print(f"\nSaved model, checks and pdp.png in {out} (final fit {fit_s:.1f} s, whole command {total_s:.0f} s)")


# v1 columns that v2 tables (T031) hold under another name: v1 name -> (v2 name, factor). Placenta `frag_share` became
# context, where it keeps its raw value instead of the "higher is better" penalty (equal and opposite on all originals).
RENAMED_V2 = {"frag_share": ("ctx_frag_share", -1.0)}


def with_v1_columns(rows: pd.DataFrame, needed: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Add the v1 columns a v1 model reads to a v2-layout table, from their renamed v2 twins."""
    rows, added = rows.copy(), []
    for c in needed:
        if c not in rows and c in RENAMED_V2 and RENAMED_V2[c][0] in rows:
            twin, factor = RENAMED_V2[c]
            rows[c] = factor * pd.to_numeric(rows[twin], errors="coerce")
            added.append(f"{c} = {factor:+g} x {twin}")
    return rows, added


def exam_folds(groups: pd.Series, n_folds: int) -> pd.Series:
    """Fold of each group, from its name only (sorted names dealt round-robin), so every variant and every copies
    table splits the same groups the same way and fold differences between variants can be paired."""
    names = sorted(groups.dropna().astype(str).unique())
    return pd.Series({g: i % n_folds for i, g in enumerate(names)})


def cmd_exam(args) -> None:
    """Held-out pair accuracy on exam damages (never in training), per fold and exam damage, combiner and equal rank.

    For each fold: fit on the training copies of the other folds' groups with the variant's own settings (read from
    its `model.json`), score the held-out originals and their exam copies. Originals come from the exam table if it
    has them, else from the training table."""
    t = time.time()
    src = Path(args.model_dir or model_dir(args.dataset, args.variant))
    info = json.loads((src / "model.json").read_text())
    params = {k: v for k, v in info["params"].items() if combine.DEFAULTS.get(k) != v}
    copies = pd.read_parquet(args.copies)
    copies = copies[copies["dataset"] == args.dataset].reset_index(drop=True)
    if combine._table_hash(copies) != info["copies_hash"]:
        raise SystemExit(f"{args.copies} is not the table {src.name} was fitted on")
    exam = pd.read_parquet(args.exam)
    exam = exam[exam["dataset"] == args.dataset].reset_index(drop=True)
    if "target" not in exam:
        exam["target"] = (exam["copy_kind"] == "original").astype(int)
    originals = exam[exam["copy_kind"] == "original"]
    if originals.empty:
        originals = copies[copies["copy_kind"] == "original"]
    bad = exam[exam["copy_kind"] != "original"]
    test_all = pd.concat([originals, bad], ignore_index=True)
    # what the fold models and the equal-rank baseline read: the training table's quality and context columns
    needed = list(dict.fromkeys(sum(combine.split_columns(copies.columns), [])))
    test_all, added = with_v1_columns(test_all, needed)
    missing = [c for c in needed if c not in test_all]
    if missing:
        raise SystemExit(f"model columns missing from the exam table (would be scored as NaN): {missing}")
    if added:
        print("filled from renamed v2 columns:", "; ".join(added))
    fold_of = exam_folds(originals["group"], args.folds)
    print(f"{src.name}: {len(bad)} exam copies ({bad['damage'].value_counts().to_dict()}), "
          f"{len(originals)} originals, {len(fold_of)} groups in {args.folds} folds; params {params}")

    rows = []
    for fold in range(args.folds):
        held = set(fold_of.index[fold_of == fold])
        train = copies[~copies["group"].astype(str).isin(held)]
        test = test_all[test_all["group"].astype(str).isin(held)]
        model = combine.fit(train, **params)
        eq = combine.EqualRank.fit(train[train["copy_kind"] == "original"])
        for method, s in (("combiner", model.score(test)), ("equal_rank", eq.score(test))):
            for dmg in sorted(bad["damage"].dropna().unique()):
                keep = ((test["copy_kind"] == "original") | (test["damage"] == dmg)).to_numpy()
                sub = test[keep]
                if (sub["copy_kind"] != "original").sum() == 0:
                    continue
                rows.append({"fold": fold, "method": method, "damage": dmg,
                             "pair_acc": cc.pair_accuracy(sub, s[keep]),
                             "n_copies": int((sub["copy_kind"] != "original").sum()), "n_groups": len(held)})
    res = pd.DataFrame(rows)
    res.to_csv(src / "check_exam.csv", index=False)
    print(res.groupby(["damage", "method"])["pair_acc"].mean().unstack().round(3))
    print(f"-> {src / 'check_exam.csv'} ({time.time() - t:.0f} s)")


def ranks(df: pd.DataFrame) -> pd.Series:
    """Rank 1 = best within (dataset, volume, method); ties broken by pred_id, as in write_ranking_csv.py."""
    order = df.sort_values(["dataset", "volume", "method", "score", "pred_id"],
                           ascending=[True, True, True, False, True])
    return order.groupby(["dataset", "volume", "method"]).cumcount().add(1).reindex(df.index)


def cmd_score(args) -> None:
    src = Path(args.model_dir or model_dir(args.dataset, args.variant))
    model = combine.load(src / "model")
    eq = joblib.load(src / "equal_rank.joblib")
    path = Path(args.features or paths.results(args.dataset, "features.parquet"))
    feats = pd.read_parquet(path)
    feats = feats[feats["dataset"] == args.dataset]
    if "copy_kind" in feats:  # a copies table: its originals are the predictions (used for 3D)
        feats = feats[feats["copy_kind"] == "original"]
    feats = feats.reset_index(drop=True)
    missing = [c for c in model.columns if c not in feats]
    if missing:
        print(f"warning: {len(missing)} model columns missing from {path.name} (scored as NaN): {missing[:5]}")

    s_eq = eq.score(feats)
    # The shallow model gives few distinct values, so slots often tie exactly; ties are broken by the equal-rank
    # score (a weight of TIE_EPS, too small to change any order the model sets), not by slot name.
    s_comb = (model.score(feats) + TIE_EPS * s_eq) / (1 + TIE_EPS)
    parts = [feats[KEYS].assign(method=m, score=v) for m, v in (("combiner", s_comb), ("equal_rank", s_eq))]
    scores = pd.concat(parts, ignore_index=True)
    scores["rank"] = ranks(scores).astype(int)
    out = Path(args.out) if args.out else src
    out.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(out / "scores.parquet", index=False)
    msg = f"{len(feats)} predictions scored -> {out / 'scores.parquet'}"

    if args.dataset == "fibsem":
        best = scores[(scores["method"] == "combiner") & (scores["rank"] == 1)]
        picks = best.rename(columns={"volume": "image_id", "pred_id": "slot"})[["image_id", "slot", "score"]]
        picks.to_csv(out / "fibsem_picks.csv", index=False)
        msg += f"; {len(picks)} picks -> {out / 'fibsem_picks.csv'} (slots {picks['slot'].value_counts().to_dict()})"
    print(msg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--dataset", default="fibsem", choices=["fibsem", "cryoet", "placenta"])
    f.add_argument("--copies", help="copies table (default $RESULTS_DIR/<user>/training/<dataset>_copies.parquet)")
    f.add_argument("--folds", type=int, default=5)
    f.add_argument("--model-dir", help="where to save (default $RESULTS_DIR/<user>/combiner/<dataset>[_<variant>])")
    f.add_argument("--variant", help="variant name, e.g. d3_v1: saves to combiner/<dataset>_<variant>")
    f.add_argument("--param", action="append", metavar="NAME=VALUE",
                   help="HistGradientBoostingClassifier setting overriding combine.DEFAULTS (repeatable)")
    s = sub.add_parser("score")
    s.add_argument("--dataset", default="fibsem", choices=["fibsem", "cryoet", "placenta"])
    s.add_argument("--features", help="feature table, or a copies table whose originals are used "
                   "(default $RESULTS_DIR/<user>/<dataset>/features.parquet)")
    s.add_argument("--model-dir",
                   help="frozen model folder (default $RESULTS_DIR/<user>/combiner/<dataset>[_<variant>])")
    s.add_argument("--variant", help="variant name, e.g. d3_v1: reads combiner/<dataset>_<variant>")
    s.add_argument("--out", help="output folder (default: the model folder)")
    e = sub.add_parser("exam", help="held-out pair accuracy on exam damages (T031) for one fitted variant")
    e.add_argument("--dataset", default="fibsem", choices=["fibsem", "cryoet", "placenta"])
    e.add_argument("--variant", help="variant name, e.g. d3_v1: reads combiner/<dataset>_<variant>")
    e.add_argument("--model-dir", help="variant folder (default $RESULTS_DIR/<user>/combiner/<dataset>[_<variant>])")
    e.add_argument("--copies", required=True, help="the training table the variant was fitted on")
    e.add_argument("--exam", required=True, help="exam table ($RESULTS_DIR/<user>/training/<dataset>_exam.parquet)")
    e.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    {"fit": cmd_fit, "score": cmd_score, "exam": cmd_exam}[args.cmd](args)


if __name__ == "__main__":
    main()
