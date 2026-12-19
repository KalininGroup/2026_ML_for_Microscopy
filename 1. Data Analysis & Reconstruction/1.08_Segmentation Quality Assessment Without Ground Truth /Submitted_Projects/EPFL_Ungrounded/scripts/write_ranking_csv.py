"""Write the ranking CSVs the organisers asked for (cryo-ET and placenta).

What the organisers asked (docs/ORGANISER_ANSWERS.md, 2026-12-16): for each ROI, a ranked list of
its segmentation variants, best first. Not one ranking across ROIs. The CSV has a single column, `file`.

The exact layout is not confirmed yet, so this script can write both:
- `--layout combined` (default): one CSV per dataset, ROIs one after the other (sorted by name), best
  first inside each ROI. The ROI can be read back from each file name (`CryoET006_pred_188.tif`).
- `--layout per-roi`: one CSV per ROI.

Input: a scores table following CONTRACTS.md (`scores.parquet` or .csv) with columns
`dataset`, `volume`, `pred_id`, `method`, `score` (higher is better). Rows of other datasets or methods
are ignored. Ties are broken by pred_id, with a warning.

The script refuses to write if any prediction file in the data folder has no score, or if a score
points to a file that does not exist, so a submission always covers every file exactly once.

Usage:
    uv run python scripts/write_ranking_csv.py SCORES --method agreement
    uv run python scripts/write_ranking_csv.py SCORES --method agreement --layout per-roi --dataset cryoet
    uv run python scripts/write_ranking_csv.py --placeholder   # format check only, ranks by pred_id
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from hack.common import paths
from hack.common.io import PRED_RE

DATASETS = {"cryoet": paths.cryoet_root, "placenta": paths.placenta_root}


def list_predictions(dataset: str) -> pd.DataFrame:
    """Every prediction file of a dataset: columns file, volume, pred_id."""
    seg_dir = DATASETS[dataset]() / "segmentations"
    rows = []
    for p in sorted(seg_dir.iterdir()):
        m = PRED_RE.match(p.name)
        if m:
            rows.append({"file": p.name, "volume": m["vol"], "pred_id": int(m["pid"])})
    if not rows:
        raise FileNotFoundError(f"no prediction files in {seg_dir}")
    return pd.DataFrame(rows)


def read_scores(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = {"dataset", "volume", "pred_id", "method", "score"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} lacks columns {sorted(missing)} (see CONTRACTS.md)")
    return df


def rank_dataset(files: pd.DataFrame, scores: pd.DataFrame | None, dataset: str, method: str | None) -> pd.DataFrame:
    """Return `files` sorted by volume, then best score first. Checks that the two tables match."""
    if scores is None:  # placeholder: order by pred_id, only to check the format
        merged = files.assign(score=-files["pred_id"].astype(float))
    else:
        s = scores[(scores["dataset"] == dataset) & (scores["method"] == method)]
        s = s[["volume", "pred_id", "score"]].astype({"pred_id": int})
        if s.duplicated(["volume", "pred_id"]).any():
            raise ValueError(f"{dataset}/{method}: several scores for the same prediction")
        merged = files.merge(s, on=["volume", "pred_id"], how="outer", indicator=True)
        no_score = merged[merged["_merge"] == "left_only"]
        no_file = merged[merged["_merge"] == "right_only"]
        if len(no_score) or len(no_file):
            raise ValueError(
                f"{dataset}/{method}: {len(no_score)} files have no score "
                f"(e.g. {no_score['file'].head(3).tolist()}), "
                f"{len(no_file)} scores have no file "
                f"(e.g. {no_file[['volume', 'pred_id']].head(3).values.tolist()})"
            )
        merged = merged.drop(columns="_merge")
        if merged["score"].isna().any():
            raise ValueError(f"{dataset}/{method}: some scores are NaN")

    ties = merged.duplicated(["volume", "score"], keep=False)
    if ties.any() and scores is not None:
        vols = sorted(merged.loc[ties, "volume"].unique())
        print(f"warning: {dataset}: tied scores in {len(vols)} ROIs ({vols[:5]}...), broken by pred_id", file=sys.stderr)
    return merged.sort_values(["volume", "score", "pred_id"], ascending=[True, False, True], kind="stable")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", nargs="?", type=Path, help="scores.parquet or .csv (CONTRACTS.md)")
    ap.add_argument("--method", help="which method's scores to use")
    ap.add_argument("--dataset", choices=sorted(DATASETS), action="append", help="default: both")
    ap.add_argument("--layout", choices=["combined", "per-roi"], default="combined")
    ap.add_argument("--placeholder", action="store_true", help="no scores: rank by pred_id to check the format")
    ap.add_argument("--out", type=Path, help="output folder (default: results/<user>/submission/<method>)")
    args = ap.parse_args()

    if args.placeholder == (args.scores is not None):
        ap.error("give a scores file, or --placeholder, not both")
    if args.scores is not None and not args.method:
        ap.error("--method is required with a scores file")
    scores = read_scores(args.scores) if args.scores else None
    tag = args.method or "placeholder"
    out = args.out or paths.results("submission", tag)
    out.mkdir(parents=True, exist_ok=True)

    for dataset in args.dataset or sorted(DATASETS):
        ranked = rank_dataset(list_predictions(dataset), scores, dataset, args.method)
        if args.layout == "combined":
            target = out / f"{dataset}_ranking.csv"
            ranked[["file"]].to_csv(target, index=False)
            written = [target]
        else:
            written = []
            for vol, g in ranked.groupby("volume", sort=True):
                target = out / dataset / f"{vol}_ranking.csv"
                target.parent.mkdir(parents=True, exist_ok=True)
                g[["file"]].to_csv(target, index=False)
                written.append(target)
        n_roi = ranked["volume"].nunique()
        print(f"{dataset}: {len(ranked)} files in {n_roi} ROIs -> {written[0] if len(written) == 1 else out / dataset}")


if __name__ == "__main__":
    main()
