"""Damage test for the T019 population features: does the share of atypical objects rise when a known error is added?

Uses `REFS` random predictions of each cryo-ET tomogram **without** ground truth; no ground truth is read. Each
prediction is damaged with every cryo-ET label damage of `hack.common.damage.KINDS` (mild and strong levels) and the
`shift` misregistration. The typical vesicle (the reference rings) comes from the image and does not change.

Pass rule, fixed before the first run (2026-12-17): at the strong level, `atypical_share` rises in at least 80 % of
the copies for `dilate`, `erode`, `merge_vesicles`, `add`, `speckle` and `shift`. `wrong_share` is reported the same
way. `miss` and `remove_vesicle` are not expected to pass: fewer objects do not make the others atypical
(`vesicle_recall` and T027 cover them).

Writes `results/<user>/population/damage_test.parquet` and prints the summary.

Usage:
    uv run python scripts/cryoet_population_damage_test.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from hack.common import paths
from hack.common.damage import KINDS, damage
from hack.common.roi import gt_rois, list_rois, load_roi
from hack.features import cryoet_population as P
from hack.features.cryoet_wall import normalise

REFS = 2
PASS = 0.8
EXPECTED = ["dilate", "erode", "merge_vesicles", "add", "speckle", "shift"]
LEVELS = KINDS["cryoet"]["label_damage"] | {"shift": KINDS["cryoet"]["misregistration"]["shift"]}


def run(volume: str) -> list[dict]:
    roi = load_roi("cryoet", volume)
    z = normalise(roi.image())
    ref = P.reference(z, pd.read_csv(paths.results("global_score", "rings", f"{volume}.csv")))
    if not ref.ok:
        print(f"{volume}: too few strong rings, skipped", flush=True)
        return []
    rng = np.random.default_rng(int(volume.removeprefix("CryoET")))
    rows = []
    for pid in sorted(rng.choice(roi.pred_ids, REFS, replace=False).tolist()):
        mask = roi.prediction(pid)
        copies = [("none", 0, mask)] + [(k, lv, damage(mask, k, lv, rng)) for k, lvs in LEVELS.items() for lv in lvs]
        for i, (kind, level, bad) in enumerate(copies):
            t = P.describe(z, bad, ref)
            strength = "none" if kind == "none" else ("mild", "strong")[i % 2 == 0]
            rows.append({"volume": volume, "pred_id": pid, "kind": kind, "level": level, "strength": strength,
                         "size_change": bad.sum() / max(mask.sum(), 1) - 1, "n_objects": len(t)}
                        | P.prediction_features(t, ref))
    print(f"{volume}: done", flush=True)
    return rows


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    base = df.loc[df["kind"] == "none", ["volume", "pred_id", "n_objects"] + P.FEATURES]
    out = []
    for (kind, strength), g in df[df["kind"] != "none"].groupby(["kind", "strength"]):
        g = g.merge(base, on=["volume", "pred_id"], suffixes=("", "_0"))
        row = {"kind": kind, "strength": strength, "copies": len(g), "size_change": g["size_change"].median(),
               "objects_change": (g["n_objects"] / g["n_objects_0"] - 1).median()}
        for f in P.FEATURES:
            row[f"{f}_rises"] = (g[f] > g[f"{f}_0"]).mean()
            row[f"{f}_delta"] = (g[f] - g[f"{f}_0"]).median()
        out.append(row)
    s = pd.DataFrame(out)
    s["expected"] = s["kind"].isin(EXPECTED)
    s["pass"] = np.where(s["strength"] == "strong", s["atypical_share_rises"] >= PASS, np.nan)
    return s.sort_values(["expected", "kind", "strength"], ascending=[False, True, True])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    volumes = [v for v in list_rois("cryoet") if v not in set(gt_rois("cryoet"))]
    with ProcessPoolExecutor(args.workers) as pool:
        df = pd.DataFrame([r for rows in pool.map(run, volumes) for r in rows])
    out = paths.results("population", "damage_test.parquet")
    df.to_parquet(out, index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        print(summarise(df).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
