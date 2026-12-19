"""Damage test for the placenta edge score and texture ratio: does the value drop when a known error is added to a prediction?

Uses `REFS` random predictions of each of the 18 volumes **without** ground truth; no ground truth is read. Each
prediction is damaged in six ways, at a mild and a strong level:
- `miss`: patches of tissue turned into background (5 %, 15 % of the tissue),
- `add`: patches of background turned into tissue (5 %, 15 % of the background),
- `erode`, `dilate`: the boundary moved inwards or outwards (2, 6 voxels),
- `speckle`: small random specks flipped both ways (2 %, 8 % of the volume),
- `shift`: the whole mask moved sideways (4, 12 voxels). Its size hardly changes, so a feature that only measures size
  cannot see this one.

Pass rule, fixed before the first run: at the strong level the value drops in at least 80 % of the copies.
The predictions are themselves imperfect, so a damage can now and then repair one; 100 % is not expected.

Writes `results/<user>/global_score/placenta_damage.parquet` and prints the summary.

Usage:
    uv run python scripts/placenta_damage_test.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from placenta_features import STEP

from hack.common import paths
from hack.common.damage import damage
from hack.common.io import dice, read_tiff
from hack.common.roi import gt_rois, list_rois, load_roi
from hack.features.placenta_image import gradient, image_features, texture

NAMES = ["edge", "texture_ratio"]
REFS = 2
PASS = 0.8
LEVELS = {"miss": (0.05, 0.15), "add": (0.05, 0.15), "erode": (2, 6), "dilate": (2, 6),
          "speckle": (0.02, 0.08), "shift": (4, 12)}
def run(volume: str) -> list[dict]:
    roi = load_roi("placenta", volume)
    image = np.array(roi.image()[::STEP], dtype=np.float32)
    tex, grad = texture(image), gradient(image)
    rng = np.random.default_rng(int(volume.removeprefix("WL")))
    unique = sorted(set(roi.pred_ids) - {pid for group in roi.duplicates() for pid in group[1:]})
    rows = []
    for pid in sorted(rng.choice(unique, REFS, replace=False).tolist()):
        mask = np.array(read_tiff(roi.pred_paths[pid])[::STEP]) > 0
        copies = [("none", 0, mask)] + [(k, lv, damage(mask, k, lv, rng)) for k, lvs in LEVELS.items() for lv in lvs]
        for kind, level, bad in copies:
            rows.append({"volume": volume, "pred_id": pid, "kind": kind, "level": level, "tissue": mask.mean(),
                         "size_change": bad.mean() / mask.mean() - 1, "dice": dice(mask, bad),
                         "dice_bg": dice(~mask, ~bad)} | image_features(tex, grad, bad))
    print(f"{volume}: done", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8, help="volumes in parallel")
    args = ap.parse_args()
    volumes = [v for v in list_rois("placenta") if v not in gt_rois("placenta")]
    with ProcessPoolExecutor(args.workers) as pool:
        df = pd.DataFrame([r for part in pool.map(run, volumes) for r in part])
    df.to_parquet(paths.results("global_score", "placenta_damage.parquet"), index=False)

    key = ["volume", "pred_id"]
    before = df[df["kind"] == "none"].set_index(key)[NAMES]
    bad = df[df["kind"] != "none"].copy()
    bad["strength"] = np.where(bad["level"] == bad["kind"].map(lambda k: LEVELS[k][1]), "strong", "mild")
    base = before.loc[pd.MultiIndex.from_frame(bad[key])].to_numpy()
    print(f"\n{len(before)} predictions, {len(volumes)} volumes, {int(bad[NAMES].isna().any(axis=1).sum())} copies "
          "with a feature that could not be measured (counted as a drop)")
    change = pd.DataFrame(bad[NAMES].fillna(0).to_numpy() / base - 1, columns=NAMES, index=bad.index)
    group = [bad["kind"], bad["strength"]]
    print("\nShare of copies where the value drops (* = passes, strong level only)")
    share = (change < 0).groupby(group).mean()
    text = share.map("{:.0%}".format)
    strong = share.index.get_level_values(1) == "strong"
    print(text.where(~((share >= PASS) & strong[:, None]), text + "*").to_string())
    print("\nMedian relative change, with the true size of the damage")
    print(change.groupby(group).median().join(bad.groupby(group)[["size_change", "dice", "dice_bg"]].median())
          .round(3).to_string())


if __name__ == "__main__":
    main()
