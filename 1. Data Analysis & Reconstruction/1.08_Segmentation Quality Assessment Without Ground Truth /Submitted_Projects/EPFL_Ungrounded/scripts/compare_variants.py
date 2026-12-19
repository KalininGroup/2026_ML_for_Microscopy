"""Compare combiner variants per dataset on held-out copies only, and apply the selection rule (T033).

Reads the variant folders `$RESULTS_DIR/<user>/combiner/<dataset>_<variant>/` written by `combine_scores.py fit` and
`score` (and `check_exam.csv` once T031's exam damages exist). Never reads the ground truth or `key.csv`.

One row per method and dataset:
- held-out groups (`check_group_cv.csv`): pair accuracy, AUC and nuisance drop, mean / SE / min over folds;
- leave one damage out (`check_leave_damage_out.csv`): pair accuracy when the damage was seen and unseen in training,
  over label damages, and the gap (a large gap means the model learned our damage functions, not quality);
- exam damages (`check_exam.csv`, damages never used in training): pair accuracy per fold, mean over exam damages;
- near ties on the real predictions (`scores.parquet`): share of images/volumes whose two best scores differ by less
  than 0.01, and by less than 1e-6 (exact ties of the trees, broken by the equal-rank score);
- top 5 permutation importances, size-linked features marked with `*`;
- fit time of the final model and of the whole fit command.
`equal_rank` (no learned weights) is the baseline; there is one per copies version (`equal_rank_v1`, `equal_rank_v2`).

The selection rule (written in tasks/T033-depth3.md before any exam table or key was seen):
candidates in simplicity order SIMPLICITY; start with the simplest; a more complex candidate replaces the current
choice only if its mean exam pair accuracy is higher by more than one standard error of the difference over folds
(paired when both share the same folds, else sqrt(se_a^2 + se_b^2)). Without exam results the same rule runs on the
unseen leave-one-damage-out pair accuracy.

Outputs in `$RESULTS_DIR/<user>/combiner/`: `compare_<dataset>.csv`, `compare_<dataset>_damages.csv` (per damage,
seen and unseen), `compare_<dataset>_picks.csv` (same top-1 count between every two methods), `compare.md`.

Usage:
    uv run python scripts/compare_variants.py [--datasets fibsem cryoet placenta] [--variants d2_v1 d3_v1]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hack.common import paths

DATASETS = ["fibsem", "cryoet", "placenta"]
SIMPLICITY = ["equal_rank_v1", "equal_rank_v2", "d2_v1", "d2_v2", "d3_v1", "d3_v2"]
NEAR_TIE = 0.01
EXACT_TIE = 1e-6
# Features that follow prediction size within a volume (T019, T027 notes): watch them rising with depth.
SIZE_LINKED = {"fit_fail_share", "oversized_share", "wrong_share", "ctx_fg_fraction", "ctx_n_objects",
               "ctx_largest_share", "ctx_obj_size_cv"}
NOT_LIKE_FOR_LIKE = {("cryoet", "merge_vesicles"): "merge_vesicles changed between v1 and v2 (T027, 4b4530d): "
                     "not like for like"}


def root() -> Path:
    return paths.results("combiner")


def find_variants(dataset: str, wanted: list[str] | None) -> list[str]:
    found = [p.name[len(dataset) + 1:] for p in root().glob(f"{dataset}_*")
             if p.is_dir() and (p / "check_group_cv.csv").exists()]
    if wanted:
        found = [v for v in wanted if v in found]
    return sorted(found, key=lambda v: (SIMPLICITY.index(v) if v in SIMPLICITY else len(SIMPLICITY), v))


def copies_version(variant: str) -> str:
    return variant.rsplit("_", 1)[-1] if "_v" in variant else "v1"


def _fold_stats(per_fold: pd.Series, prefix: str) -> dict:
    x = per_fold.dropna()
    return {f"{prefix}_mean": x.mean(), f"{prefix}_se": x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan,
            f"{prefix}_min": x.min()}


def _ties(scores: pd.DataFrame, method: str) -> dict:
    s = scores[scores["method"] == method]
    top2 = s.sort_values("score", ascending=False).groupby("volume")["score"].apply(lambda x: x.iloc[0] - x.iloc[1]
                                                                                    if len(x) > 1 else np.nan)
    return {"near_tie_rate": float((top2 < NEAR_TIE).mean()), "exact_tie_rate": float((top2 < EXACT_TIE).mean()),
            "n_units": int(top2.notna().sum())}


def _picks(scores: pd.DataFrame, method: str) -> pd.Series:
    s = scores[(scores["method"] == method) & (scores["rank"] == 1)]
    return s.set_index("volume")["pred_id"].astype(str)


def _exam_per_fold(path: Path, method: str) -> pd.Series | None:
    if not path.exists():
        return None
    ex = pd.read_csv(path)
    ex = ex[ex["method"] == method]
    # every exam damage weighs the same within a fold
    return ex.groupby(["fold", "damage"])["pair_acc"].mean().groupby("fold").mean()


def collect(dataset: str, variants: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict, dict]:
    rows, damages, folds, picks, foldsets = [], [], {}, {}, {}
    baselines_done = set()
    for v in variants:
        d = root() / f"{dataset}_{v}"
        cv = pd.read_csv(d / "check_group_cv.csv")
        scores = pd.read_parquet(d / "scores.parquet") if (d / "scores.parquet").exists() else None
        lko = pd.read_csv(d / "check_leave_damage_out.csv") if (d / "check_leave_damage_out.csv").exists() else None
        timing = json.loads((d / "fit_time.json").read_text()) if (d / "fit_time.json").exists() else {}
        weights = pd.read_csv(d / "check_weights.csv", index_col="feature") if (d / "check_weights.csv").exists() \
            else None
        ver = copies_version(v)
        methods = [(v, "combiner")]
        if f"equal_rank_{ver}" not in baselines_done:  # same copies -> same baseline for every depth
            methods.append((f"equal_rank_{ver}", "equal_rank"))
            baselines_done.add(f"equal_rank_{ver}")
        for name, method in methods:
            c = cv[cv["method"] == method].set_index("fold")
            row = {"dataset": dataset, "method": name, "copies": ver, "n_folds": len(c)}
            for m in ("pair_acc", "auc", "nuisance_drop"):
                row |= _fold_stats(c[m], f"heldout_{m}")
            if lko is not None and method == "combiner":
                lab = lko.dropna(subset=["pair_acc"])
                per = lab.groupby(["damage", "setting"])["pair_acc"].mean().unstack()
                row |= {"lodo_seen": per.get("seen", pd.Series(dtype=float)).mean(),
                        "lodo_unseen": per.get("unseen", pd.Series(dtype=float)).mean()}
                row["lodo_gap"] = row["lodo_seen"] - row["lodo_unseen"]
                for dmg, r in per.iterrows():
                    damages.append({"dataset": dataset, "method": name, "damage": dmg, "seen": r.get("seen"),
                                    "unseen": r.get("unseen"), "gap": r.get("seen", np.nan) - r.get("unseen", np.nan),
                                    "note": NOT_LIKE_FOR_LIKE.get((dataset, dmg), "")})
                folds[(name, "lodo_unseen")] = (lab[lab["setting"] == "unseen"].groupby(["fold", "damage"])
                                                ["pair_acc"].mean().groupby("fold").mean())
            ex = _exam_per_fold(d / "check_exam.csv", method)
            if ex is not None:
                row |= _fold_stats(ex, "exam_pair_acc")
                folds[(name, "exam")] = ex
            if scores is not None:
                row |= _ties(scores, method)
                picks[name] = _picks(scores, method)
            if method == "combiner":
                row |= {"final_fit_s": timing.get("final_fit_s"), "fit_command_s": timing.get("total_s"),
                        "max_depth": (timing.get("params") or {}).get("max_depth"),
                        "max_leaf_nodes": (timing.get("params") or {}).get("max_leaf_nodes")}
                if weights is not None:
                    top = weights["importance_in_sample"].sort_values(ascending=False).head(5)
                    row["top5_importance"] = ", ".join(
                        f"{f}{'*' if f in SIZE_LINKED else ''} {x:.3f}" for f, x in top.items())
            foldsets[name] = (ver, timing.get("copies"))
            rows.append(row)
    order = {m: (SIMPLICITY.index(m) if m in SIMPLICITY else len(SIMPLICITY)) for m in foldsets}
    table = pd.DataFrame(rows).sort_values("method", key=lambda s: s.map(order), kind="stable", ignore_index=True)
    picks = {m: picks[m] for m in sorted(picks, key=order.get)}
    return table, pd.DataFrame(damages), folds, picks, foldsets


def same_picks(picks: dict) -> pd.DataFrame:
    names = list(picks)
    out = pd.DataFrame(index=names, columns=names, dtype=object)
    for a in names:
        for b in names:
            common = picks[a].index.intersection(picks[b].index)
            out.loc[a, b] = f"{int((picks[a][common] == picks[b][common]).sum())}/{len(common)}"
    return out


def select(table: pd.DataFrame, folds: dict, foldsets: dict) -> tuple[str | None, str, list[str]]:
    """Apply the selection rule. Returns (choice, metric used, one line per comparison)."""
    metric = "exam" if any(k[1] == "exam" for k in folds) else "lodo_unseen"
    cands = [m for m in SIMPLICITY if (m, metric) in folds]
    if metric == "lodo_unseen":  # equal_rank has no leave-one-damage-out run, so it cannot take part
        cands = [m for m in cands if not m.startswith("equal_rank")]
    if not cands:
        return None, metric, ["no candidate has the metric"]
    log, cur = [], cands[0]
    for c in cands[1:]:
        a, b = folds[(cur, metric)], folds[(c, metric)]
        # exam folds are fixed by group name for every variant (combine_scores.exam_folds); leave-one-damage-out
        # folds are the same only when two variants were fitted on the same copies table
        paired = a.index.equals(b.index) and (metric == "exam" or foldsets[cur] == foldsets[c])
        if paired:
            diff = b - a
            gain, se = diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff))
        else:
            gain = b.mean() - a.mean()
            se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        win = gain > se
        log.append(f"{c} vs {cur}: gain {gain:+.4f}, SE {se:.4f} ({'paired' if paired else 'unpaired'}) -> "
                   f"{'switch to ' + c if win else 'keep ' + cur}")
        if win:
            cur = c
    return cur, metric, log


def _md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    def fmt(x):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return ""
        return format(x, floatfmt) if isinstance(x, float) else str(x)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(x) for x in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--variants", nargs="+", help="variant names (default: every combiner/<dataset>_* folder)")
    args = ap.parse_args()
    md = ["# Combiner variants (T033), held-out copies only\n"]
    for dataset in args.datasets:
        variants = find_variants(dataset, args.variants)
        if not variants:
            print(f"{dataset}: no variant folder")
            continue
        table, damages, folds, picks, foldsets = collect(dataset, variants)
        agree = same_picks(picks)
        choice, metric, log = select(table, folds, foldsets)
        table.to_csv(root() / f"compare_{dataset}.csv", index=False)
        damages.to_csv(root() / f"compare_{dataset}_damages.csv", index=False)
        agree.to_csv(root() / f"compare_{dataset}_picks.csv")

        show = ["method", "heldout_pair_acc_mean", "heldout_pair_acc_se", "heldout_pair_acc_min", "heldout_auc_mean",
                "heldout_nuisance_drop_mean", "lodo_seen", "lodo_unseen", "lodo_gap", "exam_pair_acc_mean",
                "exam_pair_acc_se", "near_tie_rate", "exact_tie_rate", "final_fit_s", "fit_command_s"]
        md += [f"## {dataset}\n", _md(table[[c for c in show if c in table]]), ""]
        md += ["Top 5 permutation importances (* = follows prediction size):\n"]
        md += [f"- {r.method}: {r.top5_importance}" for r in table.itertuples() if isinstance(
            getattr(r, "top5_importance", None), str)]
        md += ["", "Same top-1 prediction (images/volumes):\n", _md(agree.reset_index(names="method")), ""]
        wide = damages.pivot_table(index="damage", columns="method", values="unseen") if len(damages) else None
        if wide is not None:
            md += ["Unseen pair accuracy per damage (leave one damage out):\n",
                   _md(wide.reset_index().rename_axis(columns=None))]
            notes = damages.loc[damages["note"] != "", ["damage", "note"]].drop_duplicates()
            md += [f"\n- {r.damage}: {r.note}" for r in notes.itertuples()] + [""]
        md += [f"Selection rule on `{metric}`" + (" (no exam table yet: provisional)" if metric != "exam" else "")
               + f": **{choice}**\n"] + [f"- {x}" for x in log] + [""]
        print(f"\n== {dataset}: {', '.join(table['method'])}")
        print(table[[c for c in show if c in table]].round(3).to_string(index=False))
        print(agree.to_string())
        print(f"rule on {metric}: {choice}; " + "; ".join(log))
    out = root() / "compare.md"
    out.write_bytes("\n".join(md).encode())
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
