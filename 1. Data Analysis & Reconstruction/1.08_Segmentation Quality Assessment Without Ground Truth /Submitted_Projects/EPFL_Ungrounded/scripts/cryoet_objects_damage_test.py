"""Damage test for the cryo-ET object features (hack.features.cryoet_objects): does the value drop when vesicles are
drawn as one or left out?

Uses `REFS` random predictions of each of the 42 tomograms **without** ground truth; no ground truth is read. Each
prediction is damaged through `hack.common.damage.damage` (levels from `KINDS["cryoet"]`):
- `merge_vesicles`: 1 or 4 pairs of neighbouring vesicles bridged into one, `REPEATS` times per level (vesicles of
  500 voxels or more sharing a slice, centres at most 58 voxels apart; before the T027 fix any component counted),
- `remove_vesicle`: 10 % or 30 % of the objects deleted, `REPEATS` times per level,
- side checks, strong level only, to see how the features take other errors: erode, dilate, miss, add, speckle, shift.

Pass rule, fixed before the first run (tasks/T027-cryoet-object-features.md): a feature passes if its value is strictly
lower after the damage in at least 80 % of the copies where the damage really happened, both levels pooled; a value
that cannot be measured after the damage (NaN) counts as a drop.
- `oversized_share`, `fit_fail_share`: on `merge_vesicles` copies with fewer connected components than the original;
- `missed_ring_strength`, `missed_ring_mass`: on `remove_vesicle` copies that lost an object of `MIN_SIZE` voxels or
  more (`_remove_objects` picks any component, specks included, so some copies lose no vesicle).
The share over all copies is printed next to it. `vesicle_recall` is shown for comparison, not judged.

Ring candidates come from the cache of scripts/cryoet_features.py (`results/<user>/global_score/rings/`).
Writes `results/<user>/global_score/cryoet_objects_damage.parquet` and prints the summary.

Usage:
    uv run python scripts/cryoet_objects_damage_test.py --workers 20
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import ndimage as ndi

from hack.common import paths
from hack.common.damage import KINDS, damage
from hack.common.roi import gt_rois, list_rois, load_roi
from hack.features.cryoet_objects import FEATURES, object_features
from hack.features.cryoet_wall import objects, vesicle_recall

NAMES = FEATURES + ["vesicle_recall"]
REFS = 2
REPEATS = 2
PASS = 0.8
LEVELS = KINDS["cryoet"]["label_damage"]
MAIN = ["merge_vesicles", "remove_vesicle"]
SIDE = {"erode": LEVELS["erode"][1], "dilate": LEVELS["dilate"][1], "miss": LEVELS["miss"][1],
        "add": LEVELS["add"][1], "speckle": LEVELS["speckle"][1], "shift": KINDS["cryoet"]["misregistration"]["shift"][1]}
RULE = {"oversized_share": "merge_vesicles", "fit_fail_share": "merge_vesicles",
        "missed_ring_strength": "remove_vesicle", "missed_ring_mass": "remove_vesicle"}


def _counts(mask: np.ndarray) -> tuple[int, int]:
    """Connected components (26-connected, any size) and objects of MIN_SIZE voxels or more."""
    return ndi.label(mask, np.ones((3, 3, 3), bool))[1], int(objects(mask).max())


def _row(volume, pid, kind, level, repeat, mask, bad, candidates, before) -> dict:
    comps, objs = _counts(bad)
    return ({"volume": volume, "pred_id": pid, "kind": kind, "level": level, "repeat": repeat,
             "changed": bool((bad != mask).any()), "size_change": bad.sum() / max(mask.sum(), 1) - 1,
             "components_before": before[0], "components": comps, "objects_before": before[1], "objects": objs}
            | object_features(bad, candidates) | {"vesicle_recall": vesicle_recall(bad, candidates)})


def run(volume: str) -> list[dict]:
    roi = load_roi("cryoet", volume)
    candidates = pd.read_csv(paths.results("global_score", "rings", f"{volume}.csv"))
    rng = np.random.default_rng(int(volume.removeprefix("CryoET")))
    unique = sorted(set(roi.pred_ids) - {pid for group in roi.duplicates() for pid in group[1:]})
    rows = []
    for pid in sorted(rng.choice(unique, min(REFS, len(unique)), replace=False).tolist()):
        mask = roi.prediction(pid)
        before = _counts(mask)
        rows.append(_row(volume, pid, "none", 0, 0, mask, mask, candidates, before))
        for kind in MAIN:
            for level in LEVELS[kind]:
                for rep in range(REPEATS):
                    rows.append(_row(volume, pid, kind, level, rep, mask, damage(mask, kind, level, rng),
                                     candidates, before))
        for kind, level in SIDE.items():
            rows.append(_row(volume, pid, kind, level, 0, mask, damage(mask, kind, level, rng), candidates, before))
    print(f"{volume}: {len(rows)} rows", flush=True)
    return rows


def summary(df: pd.DataFrame) -> None:
    key = ["volume", "pred_id"]
    before = df[df["kind"] == "none"].set_index(key)[NAMES]
    bad = df[df["kind"] != "none"].copy()
    base = before.loc[pd.MultiIndex.from_frame(bad[key])].to_numpy()
    after = bad[NAMES].to_numpy()
    drop = pd.DataFrame((after < base) | (np.isnan(after) & ~np.isnan(base)), columns=NAMES, index=bad.index)
    change = pd.DataFrame(after - base, columns=NAMES, index=bad.index)
    bad["effective"] = np.select(
        [bad["kind"] == "merge_vesicles", bad["kind"] == "remove_vesicle"],
        [bad["components"] < bad["components_before"], bad["objects"] < bad["objects_before"]], bad["changed"])

    print(f"\n{len(before)} predictions in {before.index.get_level_values(0).nunique()} tomograms, "
          f"{len(bad)} copies, {int(bad['effective'].sum())} where the damage happened")
    group = [bad["kind"], bad["level"]]
    eff = bad["effective"]
    print("\nCopies where the damage happened, of all copies")
    print(pd.DataFrame({"effective": eff.groupby(group).sum(), "all": eff.groupby(group).size()}).to_string())
    print("\nShare of copies where the value drops, copies where the damage happened")
    print(drop[eff].groupby([bad["kind"][eff], bad["level"][eff]]).mean().map("{:.0%}".format).to_string())
    print("\nShare of copies where the value drops, all copies")
    print(drop.groupby(group).mean().map("{:.0%}".format).to_string())
    print("\nMedian change (after - before), all copies")
    print(change.groupby(group).median().round(4).to_string())

    print(f"\nPass rule: drops in at least {PASS:.0%} of the effective copies of its damage, levels pooled")
    for name, kind in RULE.items():
        sel = (bad["kind"] == kind) & eff
        share, share_all = drop.loc[sel, name].mean(), drop.loc[bad["kind"] == kind, name].mean()
        print(f"  {name:22s} {kind:15s} {share:5.0%} of {int(sel.sum())} effective  ({share_all:.0%} of all)  "
              f"{'PASS' if share >= PASS else 'FAIL'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=20, help="tomograms in parallel")
    ap.add_argument("--summary-only", action="store_true", help="print the summary of the last run")
    args = ap.parse_args()
    out = paths.results("global_score", "cryoet_objects_damage.parquet")
    if not args.summary_only:
        volumes = [v for v in list_rois("cryoet") if v not in gt_rois("cryoet")]
        parts = Parallel(n_jobs=args.workers)(delayed(run)(v) for v in volumes)
        pd.DataFrame([r for p in parts for r in p]).to_parquet(out, index=False)
        print(f"-> {out}")
    summary(pd.read_parquet(out))


if __name__ == "__main__":
    main()
