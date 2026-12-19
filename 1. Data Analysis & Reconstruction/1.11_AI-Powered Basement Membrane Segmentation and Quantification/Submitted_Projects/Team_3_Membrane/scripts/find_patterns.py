"""Group similar 1 um stretches of membrane, flag unusual ones, and save example pictures.

uv run python scripts/find_patterns.py --stretches results/stretches.csv --thickness results/thickness_quality.csv

--stretches comes from scripts/measure_gaps.py and --thickness from thickness/measure_tem_thickness.py.
Writes clusters.csv (the group of each stretch), pca.png (a map of the groups) and examples/ (the stretch is outlined in yellow).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bm.patterns import FEATURES, SHAPE_FEATURES, add_thickness_features, cluster_stretches

THICKNESS_PATH = Path(__file__).resolve().parents[1] / "outputs" / "thickness" / "thickness_quality.csv"

CROP_UM = 2.0  # width of the example pictures
CROP_PX = 600
MIN_EXAMPLE_NM = 500.0  # shorter stretches are hard to see in an example picture
MIN_STRETCHES = 30  # fewer than this cannot be split into 3 to 5 groups
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "patterns"
IMAGE_PATH = "entry1/measurement/event1/image1/image_2d/real"


def _clean_stem(image_name: str) -> str:
    """Strip the _Basal... suffix to get the clean .nxs stem."""
    return re.split(r"_[Bb]asal", image_name)[0]


def _read_clean_image(nxs_folder: Path, image_name: str) -> np.ndarray | None:
    """Read the clean TEM image for *image_name*."""
    stem = _clean_stem(image_name)
    nxs_path = nxs_folder / f"{stem}.nxs"
    if not nxs_path.exists():
        return None
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(nxs_path, "r") as f:
        return f[IMAGE_PATH][()]


def _save_crop(img: np.ndarray, stretch: pd.Series, path: Path) -> None:
    """Save a CROP_UM wide crop around *stretch*, with the stretch outlined in yellow."""
    px = stretch["pixel_size_nm"]
    half_px = round(CROP_UM * 1000 / (2 * px))
    top = max(0, int(stretch["center_row"]) - half_px)
    left = max(0, int(stretch["center_col"]) - half_px)
    crop = img[top : int(stretch["center_row"]) + half_px, left : int(stretch["center_col"]) + half_px]
    scale = CROP_PX / max(crop.shape)
    picture = cv2.cvtColor(cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)

    # Draw the stretch as a band that is a bit wider than the mask, and keep only the edge of the band.
    points = np.array([p.split(",") for p in stretch["path"].split()], dtype=float)
    points = np.round((points[:, ::-1] - (left, top)) * scale).astype(np.int32)
    band = np.zeros(picture.shape[:2], dtype=np.uint8)
    width = round(stretch["mask_width_mean_nm"] / px * scale) + 14
    cv2.polylines(band, [points], isClosed=False, color=255, thickness=width)
    contours, _ = cv2.findContours(band, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(picture, contours, -1, (0, 220, 255), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), picture)


def save_pca_plot(df: pd.DataFrame, path: Path) -> None:
    """Plot all stretches in two dimensions, coloured by group."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    for cid in sorted(df["cluster"].unique()):
        sub = df[df["cluster"] == cid]
        ax.scatter(sub["pc1"], sub["pc2"], s=20, label=f"cluster {cid}", alpha=0.7)

    outliers = df[df["outlier"]]
    if len(outliers):
        ax.scatter(
            outliers["pc1"], outliers["pc2"],
            s=60, marker="x", c="black", linewidths=1.5, label="outlier",
            zorder=5,
        )

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(fontsize=8)
    ax.set_title("Membrane stretches — PCA coloured by cluster")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _pick_examples(members: pd.DataFrame, n: int, used: list[tuple[str, float, float]]) -> pd.DataFrame:
    """Take the first *n* stretches from different images, none of them in a crop that is already in *used*."""
    picked = []
    images = set()
    for index, row in members.iterrows():
        half_px = CROP_UM * 1000 / (2 * row["pixel_size_nm"])
        shown = any(
            row["image"] == image and np.hypot(row["center_row"] - r, row["center_col"] - c) < half_px
            for image, r, c in used
        )
        if row["image"] in images or shown:
            continue
        picked.append(index)
        images.add(row["image"])
        used.append((row["image"], row["center_row"], row["center_col"]))
        if len(picked) == n:
            break
    return members.loc[picked]


def save_example_crops(df: pd.DataFrame, feats: list[str], nxs_folder: Path, out_dir: Path) -> None:
    """Save crops of the 3 most typical stretches of each group and of 6 unusual ones."""
    examples_dir = out_dir / "examples"
    grouped = df[df["cluster"] >= 0]
    scaled = (grouped[feats] - grouped[feats].mean()) / grouped[feats].std().replace(0, 1)
    used: list[tuple[str, float, float]] = []
    picks = []
    long_enough = grouped[grouped["length_nm"] >= MIN_EXAMPLE_NM]
    for cid, members in long_enough.groupby("cluster"):
        # Most typical first: closest to the average of the group.
        distance = ((scaled.loc[members.index] - scaled[grouped["cluster"] == cid].mean()) ** 2).sum(axis=1)
        picks.append((f"cluster{int(cid)}", _pick_examples(members.loc[distance.sort_values().index], 3, used)))
    picks.append(("outlier", _pick_examples(long_enough[long_enough["outlier"]], 6, used)))
    for label, rows in picks:
        for i, (_, row) in enumerate(rows.iterrows()):
            img = _read_clean_image(nxs_folder, row["image"])
            if img is not None:
                _save_crop(img, row, examples_dir / f"{label}_{i}.jpg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stretches",
        default="outputs/gaps/stretches.csv",
        help="Path to stretches.csv from scripts/measure_gaps.py",
    )
    parser.add_argument(
        "--nxs-folder",
        default="data/raw/TEM_nxs_files",
        help="Folder with clean .nxs TEM files for crops",
    )
    parser.add_argument("--out", default=str(OUT_DIR), help="Output folder (default: outputs/patterns)")
    parser.add_argument("--thickness", type=Path, default=THICKNESS_PATH,
                        help="thickness_quality.csv from thickness/measure_tem_thickness.py")
    parser.add_argument("--shape-only", action="store_true",
                        help="Cluster on shape only (waviness, bulges, branch points); no thickness")
    parser.add_argument("--exclude", default="",
                        help="Comma-separated image stems to leave out, e.g. Os80_IIb_01,Os80_IIb_10")
    args = parser.parse_args()
    out_dir = Path(args.out)

    df = pd.read_csv(args.stretches)
    print(f"Loaded {len(df)} stretches from {args.stretches}")
    if args.exclude:
        drop = {x.strip() for x in args.exclude.split(",") if x.strip()}
        df = df[~df["image"].map(_clean_stem).isin(drop)].reset_index(drop=True)
        print(f"Excluded {sorted(drop)} -> {len(df)} stretches left")

    if args.shape_only:
        feats = SHAPE_FEATURES
    else:
        feats = FEATURES
        df = add_thickness_features(df, args.thickness)
        n_with = df["thickness_median_nm"].notna().sum()
        print(f"Thickness joined: {n_with}/{len(df)} stretches have >= 5 nearby points")

    n_usable = int(df[feats].notna().all(axis=1).sum())
    if n_usable < MIN_STRETCHES:
        print(f"Only {n_usable} stretches, too few to group (needs {MIN_STRETCHES})")
        return

    df, pca, scaler, best_k, scores = cluster_stretches(df, features=feats)

    print("\n=== Silhouette scores ===")
    for k, s in sorted(scores.items()):
        tag = " <-- best" if k == best_k else ""
        print(f"  k={k}  silhouette={s:.4f}{tag}")

    df_clustered = df[df["cluster"] >= 0]
    df_unclustered = df[df["cluster"] == -1]

    print(f"\n=== Clusters (k={best_k}, n={len(df_clustered)}) ===")
    for cid in sorted(df_clustered["cluster"].unique()):
        sub = df_clustered[df_clustered["cluster"] == cid]
        images = sorted(sub["image"].unique())
        print(f"\n  Cluster {cid}  (n={len(sub)})")
        for feat in feats:
            print(f"    mean {feat}: {sub[feat].mean():.4f}")
        print(f"    images: {', '.join(_clean_stem(im) for im in images)}")

    if len(df_unclustered):
        print(f"\n=== Unclustered (no thickness): {len(df_unclustered)} stretches ===")
        for im in sorted(df_unclustered["image"].unique()):
            n = (df_unclustered["image"] == im).sum()
            print(f"  {_clean_stem(im)}: {n}")

    n_outliers = df_clustered["outlier"].sum()
    print(f"\n=== Outliers: {n_outliers} ===")
    if n_outliers:
        for _, row in df_clustered[df_clustered["outlier"]].iterrows():
            print(
                f"  {_clean_stem(row['image'])} "
                f"row={row['center_row']:.0f} col={row['center_col']:.0f} "
                f"wavy={row['waviness']:.3f} bulges={int(row['n_bulges'])} "
                f"bp={int(row['n_branch_points'])}"
                + (f" thick={row['thickness_median_nm']:.1f}" if 'thickness_median_nm' in row else "")
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_cols = [
        "image", "pixel_size_nm", "center_row", "center_col",
        *feats, "cluster", "outlier", "pc1", "pc2",
    ]
    df[csv_cols].to_csv(out_dir / "clusters.csv", index=False)
    print(f"\nSaved {out_dir / 'clusters.csv'}")

    save_pca_plot(df_clustered, out_dir / "pca.png")
    print(f"Saved {out_dir / 'pca.png'}")

    nxs_folder = Path(args.nxs_folder)
    if nxs_folder.exists():
        save_example_crops(df, feats, nxs_folder, out_dir)
        n_examples = len(list((out_dir / "examples").glob("*.jpg")))
        print(f"Saved {n_examples} example crops to {out_dir / 'examples'}/")
    else:
        print(f"Skipping crops — {nxs_folder} not found")


if __name__ == "__main__":
    main()
