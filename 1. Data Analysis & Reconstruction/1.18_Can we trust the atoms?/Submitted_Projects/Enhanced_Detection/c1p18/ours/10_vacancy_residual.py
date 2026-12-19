"""10 · Check on the vacancy stress test: how completely does 08_stress_tests.py remove the column?

The removal (binomial thinning, or subtraction at noise-00) can leave part of the column behind.
For every stress-test image this rebuilds the same vacancy image (same scenes, same seeds as 08),
measures the intensity left at the vacancy site and splits the fill rates of 08 into
"clean" sites (nothing left above the local background) and the rest.

    residual = (mean intensity within 1 px of the site after removal - local background)
             / (the same before removal - local background)
    local background = 10th percentile of the 9 x 9 box around the site in the untouched image
    clean site       = residual <= 0 (undefined when the site is not above background before
                       removal, e.g. all-zero counts at the highest noise; those count as not clean)

At high noise the residual is dominated by noise, so "clean" is a conservative subset, not proof
that the removal is exact elsewhere. Nothing here is tuned; it only re-reads 08's results.

    python ours/10_vacancy_residual.py --data data/prepared/ladder-500 --split test --scenes 100 \
        --stress outputs/ours/stress
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from atoms_challenge.data import read_manifest  # noqa: E402
from trustatoms import raw_scale  # noqa: E402

spec = importlib.util.spec_from_file_location("stress08", HERE / "08_stress_tests.py")
stress08 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stress08)


def scene_residuals(data, rows):
    out = []
    for it in stress08.scene_items(data, rows):          # identical vacancy images to 08
        x0, y0 = it["vac_xy"]
        lo, span = raw_scale(it["img"])
        h, w = it["img"].shape
        yy, xx = np.mgrid[:h, :w]
        disk = (xx - x0) ** 2 + (yy - y0) ** 2 <= 1.0
        box = (np.abs(xx - x0) <= 4) & (np.abs(yy - y0) <= 4)
        before, after = (it["img"] - lo) / span, (it["vac"] - lo) / span
        bg = np.percentile(before[box], 10)
        height = before[disk].mean() - bg               # column height above background, before removal
        out.append(dict(image_id=it["image_id"],
                        residual=float((after[disk].mean() - bg) / height) if height > 0 else np.nan))
    return out


def main(data, split, scenes, stress_dir, n_jobs=-1):
    stress_dir = Path(stress_dir)
    if not (stress_dir / "stress_per_image.csv").exists():
        raise SystemExit(f"{stress_dir}/stress_per_image.csv not found: run 08_stress_tests.py first")
    rows = read_manifest(data, split)
    by_scene = {}
    for r in rows:
        by_scene.setdefault(r["group_id"], []).append(r)
    chosen = sorted(by_scene)[:scenes]                    # same scene choice as 08
    res = Parallel(n_jobs=n_jobs)(delayed(scene_residuals)(data, by_scene[g]) for g in chosen)
    resid = pd.DataFrame([x for r in res for x in r])

    per = pd.read_csv(stress_dir / "stress_per_image.csv").merge(resid, on="image_id", how="inner")
    if per.image_id.nunique() != resid.image_id.nunique():
        raise SystemExit("stress_per_image.csv does not match the rebuilt vacancy images: rerun 08 first")
    per["clean_site"] = per.residual <= 0       # undefined residual (site not above background) counts as not clean
    per.to_csv(stress_dir / "vacancy_residual_per_image.csv", index=False)

    rows = []
    for enh, d in per.groupby("enhancer"):
        row = dict(enhancer=enh, images=len(d), undefined=int(d.residual.isna().sum()), clean_share=d.clean_site.mean(),
                   restored_all=d.vacancy_restored.mean(),
                   restored_clean=d[d.clean_site].vacancy_restored.mean(),
                   restored_residual=d[~d.clean_site].vacancy_restored.mean())
        c = d[d.clean_site & d.vacancy_restored]
        row["caught_clean"] = c.vacancy_caught.mean() if len(c) and enh != "raw" else np.nan
        rows.append(row)
    summary = pd.DataFrame(rows).set_index("enhancer")
    if "raw" in summary.index:
        summary["restored_clean_minus_raw"] = summary.restored_clean - summary.loc["raw", "restored_clean"]
    summary.to_csv(stress_dir / "vacancy_residual_summary.csv")

    lvl = per[per.enhancer == per.enhancer.iloc[0]].groupby("noise_level").agg(
        removal=("removal", "first"), clean_share=("clean_site", "mean"), median_residual=("residual", "median"))
    lvl = lvl.join(per.groupby(["noise_level", "enhancer"]).vacancy_restored.mean().unstack("enhancer")
                   .add_prefix("restored_all_"))
    lvl.to_csv(stress_dir / "vacancy_residual_per_level.csv")

    pd.set_option("display.width", 250)
    print(f"{resid.image_id.nunique()} vacancy images from {len(chosen)} scenes")
    print("\n=== Vacancy fill rate, split by whether the removal left anything at the site ===")
    print(summary.round(3).to_string())
    print("\n=== Per noise level ===")
    print(lvl.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--scenes", type=int, default=100)
    ap.add_argument("--stress", default="outputs/ours/stress")
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    main(a.data, a.split, a.scenes, a.stress, a.n_jobs)
