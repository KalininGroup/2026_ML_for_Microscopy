"""FIB-SEM pick accuracy against `key.csv`, run once after the variant was chosen (T033). Nothing is tuned after it.

For every method (the combiner variants `d2_v1`, `d2_v2`, `d3_v1`, `d3_v2` and the equal-rank baselines), the pick of
an image is its rank-1 slot in `$RESULTS_DIR/<user>/combiner/fibsem_<variant>/scores.parquet`. Reported per method:
- accuracy: share of the 169 images whose pick is the `proofread` slot;
- its spread over look-alike groups (`fibsem/groups.csv`, the groups the combiner's folds held out): a 95% bootstrap
  interval resampling whole groups, the mean of per-group accuracies (each lamella weighs the same), and the share of
  groups with no correct pick;
- which model the wrong picks went to (`model_1..3`);
- against the chosen method: images where the two picks differ, and how many of those each gets right.
References, not computed here: chance 25%; consensus (the label agreeing most with the other three) 28-36% depending
on the agreement measure; sam's random forest 82% (trained on the key, so not comparable).

Usage:
    uv run python scripts/fibsem_key_check.py [--chosen d2_v1] [--key PATH] [--out DIR]
The default key is the organisers' `key.csv`; the real-key outputs are written once and never overwritten.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from hack.common import paths

VARIANTS = ["d2_v1", "d2_v2", "d3_v1", "d3_v2"]
BASELINES = {"equal_rank_v1": "d2_v1", "equal_rank_v2": "d2_v2"}  # baseline -> variant folder holding its scores
N_BOOT = 10_000
CHANCE = 0.25


def picks(chosen: str) -> pd.DataFrame:
    """One row per image, one column per method: the picked slot."""
    root = paths.results("combiner")
    cols = {}
    for name, (folder, method) in ({v: (v, "combiner") for v in VARIANTS}
                                   | {b: (v, "equal_rank") for b, v in BASELINES.items()}).items():
        s = pd.read_parquet(root / f"fibsem_{folder}" / "scores.parquet")
        top = s[(s["method"] == method) & (s["rank"] == 1)]
        cols[name] = top.set_index("volume")["pred_id"].astype(str)
    out = pd.DataFrame(cols)
    # the chosen variant must be the frozen T013 combiner of the backup, pick for pick
    frozen = pd.read_csv(root / "fibsem" / "fibsem_picks.csv").set_index("image_id")["slot"].astype(str)
    if chosen == "d2_v1" and not frozen.reindex(out.index).equals(out["d2_v1"]):
        raise SystemExit("d2_v1 picks differ from the frozen combiner/fibsem/fibsem_picks.csv")
    return out


def bootstrap(correct: pd.Series, group: pd.Series, seed: int = 0) -> tuple[float, float]:
    """95% interval of image-level accuracy, resampling look-alike groups with replacement."""
    per = pd.DataFrame({"c": correct.astype(float), "g": group}).groupby("g")["c"].agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), size=(N_BOOT, len(per)))
    acc = per["sum"].to_numpy()[idx].sum(1) / per["count"].to_numpy()[idx].sum(1)
    return float(np.quantile(acc, 0.025)), float(np.quantile(acc, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chosen", default="d2_v1", help="the variant chosen by the selection rule (tasks/T033)")
    ap.add_argument("--key", type=Path, help="key file (default: the organisers' key.csv)")
    ap.add_argument("--out", type=Path, help="output folder (default $RESULTS_DIR/<user>/combiner/key_check)")
    args = ap.parse_args()
    real = args.key is None
    key_path = args.key or paths.fibsem_root() / "key.csv"
    out = args.out or paths.results("combiner", "key_check")
    if real and (out / "fibsem_key_check.csv").exists():
        raise SystemExit(f"{out / 'fibsem_key_check.csv'} exists: the key check runs once")
    out.mkdir(parents=True, exist_ok=True)

    p = picks(args.chosen)
    key = pd.read_csv(key_path).set_index("image_id")
    truth = key.apply(lambda r: r.index[r == "proofread"][0], axis=1)
    group = pd.read_csv(paths.results("fibsem", "groups.csv")).set_index("image_id")["group"]
    if not (set(p.index) == set(truth.index) == set(group.index)):
        raise SystemExit("picks, key and groups do not cover the same images")
    p, truth, group = p.sort_index(), truth.reindex(p.index.sort_values()), group.reindex(p.index.sort_values())

    rows, per_group = [], []
    ok_chosen = p[args.chosen] == truth
    for m in p.columns:
        ok = p[m] == truth
        lo, hi = bootstrap(ok, group)
        g = ok.groupby(group).mean()
        wrong_to = pd.Series([key.loc[i, p.loc[i, m]] for i in p.index[~ok]]).value_counts()
        differ = p[m] != p[args.chosen]
        rows.append({"method": m, "chosen": m == args.chosen, "n_images": len(ok), "correct": int(ok.sum()),
                     "accuracy": ok.mean(), "boot_lo": lo, "boot_hi": hi, "group_mean_accuracy": g.mean(),
                     "groups_all_wrong": float((g == 0).mean()), "n_groups": len(g),
                     **{f"wrong_to_{k}": int(wrong_to.get(k, 0)) for k in ("model_1", "model_2", "model_3")},
                     "differs_from_chosen": int(differ.sum()), "right_where_differs": int(ok[differ].sum()),
                     "chosen_right_where_differs": int(ok_chosen[differ].sum())})
        per_group.append(pd.DataFrame({"group": g.index, "method": m, "accuracy": g.to_numpy(),
                                       "n_images": group.value_counts().reindex(g.index).to_numpy()}))
    table = pd.DataFrame(rows)
    table.to_csv(out / "fibsem_key_check.csv", index=False)
    pd.concat(per_group).to_csv(out / "fibsem_key_check_groups.csv", index=False)
    p.assign(proofread=truth, group=group).to_csv(out / "fibsem_key_check_picks.csv")
    print(f"key: {key_path}{'' if real else ' (NOT the real key)'}; {len(p)} images, {group.nunique()} groups; "
          f"chance {CHANCE:.0%}, consensus 28-36%, sam's forest 82% (trained on the key)")
    show = ["method", "chosen", "correct", "accuracy", "boot_lo", "boot_hi", "group_mean_accuracy",
            "groups_all_wrong", "wrong_to_model_1", "wrong_to_model_2", "wrong_to_model_3", "differs_from_chosen",
            "right_where_differs", "chosen_right_where_differs"]
    print(table[show].round(3).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
