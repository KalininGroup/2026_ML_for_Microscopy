"""Review order (T037): which volume or image an expert should look at first, then which regions inside it.

Two levels, both read from scores or checks of one prediction at a time; no two masks are ever compared.

Level 1, `volume_order`: tiers, from the scores of the predictions of each volume.
- tier 1, "check the label": the best score is in the lowest `LOW_BEST` of the dataset. Even the best prediction
  looks poor, so the label itself probably needs fixing.
- tier 2, "choose": the gap between the best two scores is in the smallest `NEAR_TIE` of the dataset, or the two
  scoring methods pick different predictions. The score cannot choose; the expert chooses between two predictions.
- tier 3, "spot check": the rest.
Within tier 1, lowest best score first; tier 2, volumes with both signals first, then smallest gap; tier 3, lowest
best score first. The thresholds are percentiles within the dataset, so they hold for any score scale.

Level 2, `order_regions`: the flagged regions of the picked prediction, by check group (`CHECK_ORDER`), then largest
first. The groups follow what each check reads: the label alone first, the label against the nearby image next, and
last the checks whose flags are most often right labels (FIB-SEM class appearance, which often reacts to the image
rather than to the label, T011; cryo-ET objects with a faint wall, T019).

The order was written before it was tested; the test on damaged copies is `scripts/review_damage_test.py`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LOW_BEST = 0.2  # tier 1: best score in the lowest fifth of the dataset
NEAR_TIE = 1 / 3  # tier 2: gap to the second score in the smallest third of the dataset

# Score source as one setting: (method that picks, method it is compared with). T033 may change the first.
REVIEW_METHODS = {"cryoet": ("geomean", "combiner"), "placenta": ("geomean", "combiner"),
                  "fibsem": ("combiner", "equal_rank")}

# Check groups, looked at in this order; checks not listed come after all groups.
CHECK_ORDER: dict[str, list[list[str]]] = {
    "fibsem": [["sequence", "crack_out", "stray", "forbidden"],  # read the label only
               ["cracks", "edges"],  # label against the nearby image
               ["appearance"]],  # often the image, not the label
    # T035 checks; `population_*` are T019's per-object classes (wrong: the object's wall or shape is unlike the
    # tomogram's typical vesicle; hard_to_see: its wall is faint, so it may be right). Written before the 3D test.
    "cryoet": [["oversized", "fit_fail", "fragment"],  # label shape only
               ["precision", "completeness", "missed_ring", "population_wrong"],  # label against the image wall
               ["population_hard_to_see"]],  # faint walls: may well be right
    # Placenta, second rule: one group, largest first. The first rule (fragments, then weak edges) put the damaged spot
    # in the first 10 % less often than random order on copies (60 % vs 66 %, seed 0): picked placenta labels carry
    # hundreds of small fragments away from any damage. Re-tested on fresh copies (seed 1), tasks/T037.
    "placenta": [["fragment", "weak_edge"]],
}


def _pct_low(x: pd.Series) -> pd.Series:
    """Share of the volumes whose value is at most this one (1/n for the smallest); NaN counts as the smallest."""
    return x.rank(method="max", na_option="top", pct=True)


def volume_order(scores: pd.DataFrame, main: str, other: str | None = None) -> pd.DataFrame:
    """One row per volume, in review order. `scores` holds the columns `volume, pred_id, method, score, rank`
    (CONTRACTS.md `scores.parquet`, rank 1 = best); `main` picks, `other` is only compared with it."""
    s = scores[scores["method"] == main].sort_values(["volume", "rank"])
    first = s.groupby("volume").nth(0).set_index("volume")
    second = s.groupby("volume").nth(1).set_index("volume").reindex(first.index)
    r = pd.DataFrame({"picked": first["pred_id"], "runner_up": second["pred_id"],
                      "best_score": first["score"], "second_score": second["score"]})
    r["gap_to_second"] = r["best_score"] - r["second_score"]
    r["low_best_pct"] = _pct_low(r["best_score"])
    gap = r["gap_to_second"]
    r["gap_pct"] = gap.rank(method="max", pct=True)  # NaN (a single prediction) stays NaN: no tie possible
    alt = f"pick_by_{other}" if other else None
    if other:
        o = scores[(scores["method"] == other) & (scores["rank"] == 1)].set_index("volume")["pred_id"]
        r[alt] = o.reindex(r.index)
        r["methods_disagree"] = r[alt].notna() & (r[alt] != r["picked"])
    else:
        r["methods_disagree"] = False

    low = (r["low_best_pct"] <= LOW_BEST) | r["best_score"].isna()
    near = r["gap_pct"] <= NEAR_TIE
    dis = r["methods_disagree"]
    r["tier"] = np.where(low, 1, np.where(near | dis, 2, 3))

    actions, reasons = [], []
    for v, row in r.iterrows():
        why = []
        if pd.isna(row["best_score"]):
            why.append("no score for the best prediction")
        elif low[v]:
            why.append(f"best score {row['best_score']:.3g}, in the lowest {row['low_best_pct']:.0%}")
        if near[v]:
            why.append(f"gap to the second {row['gap_to_second']:.2g} ({row['runner_up']}), "
                       f"in the smallest {row['gap_pct']:.0%}")
        if dis[v]:
            why.append(f"{other} picks {row[alt]}")
        if row["tier"] == 1:
            actions.append(f"check the label of {row['picked']}")
        elif row["tier"] == 2:
            actions.append(f"choose between {row['picked']} and {row[alt] if dis[v] else row['runner_up']}")
        else:
            actions.append(f"spot check {row['picked']}")
            why.append(f"no signal (best in the lowest {row['low_best_pct']:.0%}, gap in the smallest "
                       f"{row['gap_pct']:.0%})")
        reasons.append("; ".join(why))
    r["action"], r["reason"] = actions, reasons

    both = (r["tier"] == 2) & near & dis
    key2 = np.where(r["tier"] == 2, np.where(both, 0, 1), 0)
    key3 = np.where(r["tier"] == 2, gap.fillna(np.inf), r["best_score"].fillna(-np.inf))
    r = r.assign(_k2=key2, _k3=key3).rename_axis("volume").reset_index()
    r = r.sort_values(["tier", "_k2", "_k3", "volume"], ignore_index=True).drop(columns=["_k2", "_k3"])
    r.insert(0, "review_rank", np.arange(1, len(r) + 1))
    return r


def check_group(checks: pd.Series, groups: list[list[str]]) -> pd.Series:
    """Group number of each check (1 = looked at first); unlisted checks get len(groups) + 1."""
    where = {c: i + 1 for i, g in enumerate(groups) for c in g}
    return checks.map(where).fillna(len(groups) + 1).astype(int)


def order_regions(regions: pd.DataFrame, groups: list[list[str]], size_col: str,
                  by: list[str] | None = None) -> pd.DataFrame:
    """Regions sorted by check group, then largest first, within each `by` group (default: the whole table), with
    `check_group` and `region_rank` (1 = look first)."""
    by = by or []
    g = regions.assign(check_group=check_group(regions["check"], groups))
    g = g.sort_values(by + ["check_group", size_col], ascending=[True] * len(by) + [True, False], ignore_index=True)
    g["region_rank"] = g.groupby(by).cumcount() + 1 if by else np.arange(1, len(g) + 1)
    return g


def review_list(volumes: pd.DataFrame, regions: pd.DataFrame | None, groups: list[list[str]],
                size_col: str) -> pd.DataFrame:
    """The expert list: one row per (volume, region of its picked prediction), in review order. `regions` holds
    `volume, prediction, check, <size_col>` and any location columns. A volume with no region keeps one row with
    empty region columns."""
    head = volumes[["review_rank", "tier", "action", "volume", "picked", "reason"]].rename(
        columns={"picked": "prediction"})
    if regions is None or not len(regions):
        return head.assign(region_rank=pd.NA, check=pd.NA)
    g = regions.merge(head[["volume", "prediction"]], on=["volume", "prediction"])
    g = order_regions(g, groups, size_col, by=["volume"])
    out = head.merge(g, on=["volume", "prediction"], how="left")
    out["region_rank"] = out["region_rank"].astype("Int64")
    out["check_group"] = out["check_group"].astype("Int64")
    out = out.sort_values(["review_rank", "region_rank"], ignore_index=True, na_position="last")
    first = ["review_rank", "tier", "action", "volume", "prediction", "reason", "region_rank", "check_group",
             "check", size_col]
    return out[first + [c for c in out.columns if c not in first]]
