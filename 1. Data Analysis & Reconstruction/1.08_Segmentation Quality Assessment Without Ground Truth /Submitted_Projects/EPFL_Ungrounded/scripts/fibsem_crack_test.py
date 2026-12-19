"""Damage test of check 7, unlabelled cracks (T029).

Pass rule, fixed in tasks/T029-fibsem-missing-cracks.md before the first run: `unlabelled_crack_share` (higher is
better) drops in at least 80% of the `cracks_deleted` copies and of the `crack_as_vacuum` copies, and under every
image nuisance its median move stays under 0.25 times its interquartile range (IQR) across the originals, as in
`scripts/copy_reactions.py`.

Copies, each scored against the same label on the original image:
- for every label with cracks: `cracks_deleted` and `crack_as_vacuum` at the mild and strong levels of
  `hack.common.damage.KINDS["fibsem"]`, `--draws` times each (the pieces removed are drawn at random);
- for every image: each image nuisance (noise, blur, gamma, drift) at the mild and strong levels, scored with all four
  labels; the varied image is normalised again and its crack candidates recomputed.
`dark_lamella_share` (check 5), the old signal for missed cracks, is computed on the originals and the crack damages
for comparison (`--no-dark` skips it).

Never reads key.csv. Writes `$RESULTS_DIR/<user>/fibsem/crack_test.csv` (one row per copy) and prints the tables.

Usage:
    uv run python scripts/fibsem_crack_test.py [--jobs 8] [--limit 10] [--draws 2] [--no-dark]
"""

from __future__ import annotations

import argparse
import time
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from hack.common import paths
from hack.common.damage import KINDS, damage, vary_image
from hack.features import fibsem as F
from hack.features import fibsem_checks as C

CRACK_DAMAGES = ["cracks_deleted", "crack_as_vacuum"]
DROP_SHARE = 0.80
MOVE = 0.25  # IQR
FEATS = ["unlabelled_crack_share", "labelled_crack_support", "dark_lamella_share"]
AREA_BINS = [0, 2e4, 2e5, np.inf]  # nm^2 of crack changed by the damage
AREA_NAMES = ["< 0.02 um2", "0.02-0.2 um2", "> 0.2 um2"]


def _seed(*parts) -> int:
    return zlib.crc32("/".join(map(str, parts)).encode())


def _values(label, image, pixel_nm, cracks, dark: bool) -> dict[str, float]:
    v = C.unlabelled_cracks(label, image, pixel_nm, cracks).values
    out = {"unlabelled_crack_share": 0.0 - v["unlabelled_crack_share"],
           "labelled_crack_support": v["labelled_crack_support"]}
    if dark:
        area = label.size * pixel_nm**2
        out["dark_lamella_share"] = 0.0 - C.appearance(label, image, pixel_nm).values["dark_lamella_nm2"] / area
    return out


def run(image_id: str, draws: int, dark: bool) -> list[dict]:
    im = F.load_fibsem(image_id)
    px = im.pixel_nm
    cracks = C.crack_candidates(im.image, px)
    lab_kinds = KINDS["fibsem"]["label_damage"]
    rows = []
    for slot, label in im.labels.items():
        base = {"image_id": image_id, "slot": slot, "pixel_nm": px, "bit_depth": im.bit_depth}
        has_crack = bool((label == F.CRACK).any())
        rows.append(base | {"copy_kind": "original", "damage": "none", "strength": "", "draw": 0, "changed_nm2": 0.0}
                    | _values(label, im.image, px, cracks, dark))
        if not has_crack:
            continue
        for kind in CRACK_DAMAGES:
            for strength, level in zip(("mild", "strong"), lab_kinds[kind]):
                for j in range(draws):
                    rng = np.random.default_rng(_seed(image_id, slot, kind, strength, j))
                    bad = damage(label, kind, level, rng, pixel_nm=px)
                    changed = int((bad != label).sum())
                    if changed == 0:
                        continue
                    rows.append(base | {"copy_kind": "label_damage", "damage": kind, "strength": strength, "draw": j,
                                        "changed_nm2": changed * px**2}
                                | _values(bad, im.image, px, cracks, dark))
    for kind, levels in KINDS["fibsem"]["image_nuisance"].items():
        for strength, level in zip(("mild", "strong"), levels):
            rng = np.random.default_rng(_seed(image_id, kind, strength))
            img = F.normalise(vary_image(im.image, kind, level, rng))
            vc = C.crack_candidates(img, px)
            for slot, label in im.labels.items():
                rows.append({"image_id": image_id, "slot": slot, "pixel_nm": px, "bit_depth": im.bit_depth,
                             "copy_kind": "image_nuisance", "damage": kind, "strength": strength, "draw": 0,
                             "changed_nm2": 0.0} | _values(label, img, px, vc, False))
    return rows


def moves(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Change of each feature from the same label's original, over the feature's IQR across originals."""
    feats = [f for f in FEATS if f in df]
    orig = df[df.copy_kind == "original"].set_index(["image_id", "slot"])[feats]
    q = orig.quantile([0.25, 0.75])
    scale = (q.loc[0.75] - q.loc[0.25]).where(lambda s: s > 0, orig.std()).replace(0, np.nan)
    rest = df[df.copy_kind != "original"]
    base = orig.loc[pd.MultiIndex.from_frame(rest[["image_id", "slot"]])].to_numpy()
    d = pd.DataFrame(rest[feats].to_numpy() - base, index=rest.index, columns=feats)
    return d, scale


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="first N images only, for a quick check")
    ap.add_argument("--draws", type=int, default=2, help="copies per (label, crack damage, strength)")
    ap.add_argument("--no-dark", action="store_true", help="skip dark_lamella_share (check 5, slow)")
    args = ap.parse_args()

    ids = F.image_ids()[: args.limit]
    t = time.time()
    parts = Parallel(n_jobs=args.jobs, verbose=2)(delayed(run)(i, args.draws, not args.no_dark) for i in ids)
    df = pd.DataFrame([r for rs in parts for r in rs])
    out = paths.results("fibsem", "crack_test.csv")
    df.to_csv(out, index=False)

    d, scale = moves(df)
    meta = df.loc[d.index]
    pd.set_option("display.width", 220)
    print(f"{len(ids)} images, {len(df)} rows, {time.time() - t:.0f} s -> {out}")
    print("IQR across originals:", scale.to_dict())

    dam = meta.copy_kind == "label_damage"
    g = [meta.damage[dam], meta.strength[dam]]
    drop = (d[dam] < 0).where(d[dam].notna())
    print("\nCrack damages: copies, share where the feature drops, median move / IQR")
    tab = pd.concat({"n": d[dam].unlabelled_crack_share.groupby(g).size(),
                     **{f"drop {f}": drop[f].groupby(g).mean() for f in d},
                     **{f"med {f}": (d[dam][f] / scale[f]).groupby(g).median() for f in d}}, axis=1)
    print(tab.round(2).to_string())
    area = pd.cut(meta.changed_nm2[dam], AREA_BINS, labels=AREA_NAMES)
    print("\nunlabelled_crack_share drops, by crack area changed")
    print(drop.unlabelled_crack_share.groupby([meta.damage[dam], area], observed=False).agg(["size", "mean"])
          .round(2).to_string())

    nui = meta.copy_kind == "image_nuisance"
    gi = [meta.damage[nui], meta.strength[nui]]
    rel = d[nui][["unlabelled_crack_share", "labelled_crack_support"]].div(scale, axis=1)
    print("\nImage nuisances: median move / IQR, and 90th percentile of |move| / IQR")
    print(pd.concat({"med": rel.groupby(gi).median(), "q90 abs": rel.abs().groupby(gi).quantile(0.9)}, axis=1)
          .round(3).to_string())

    pooled = drop.unlabelled_crack_share.groupby(meta.damage[dam]).mean()
    worst = rel.unlabelled_crack_share.groupby(gi).median().abs().max()
    print("\nPass rule (unlabelled_crack_share):")
    for kind in CRACK_DAMAGES:
        share = pooled.get(kind, np.nan)
        print(f"  {kind}: drops in {share:.0%} of copies (need >= {DROP_SHARE:.0%}): "
              f"{'pass' if share >= DROP_SHARE else 'FAIL'}")
    print(f"  image nuisances: largest |median move| {worst:.3f} IQR (need < {MOVE}): "
          f"{'pass' if worst < MOVE else 'FAIL'}")


if __name__ == "__main__":
    main()
