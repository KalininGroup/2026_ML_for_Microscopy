"""Find gaps and measure irregularities in basement-membrane masks.

uv run python scripts/measure_gaps.py data/raw/TEM_nxs_files --masks results/masks --out outputs/gaps

Without --masks, the expert masks of the dataset are measured. Writes:
gaps.csv       one row per candidate gap
stretches.csv  one row per 1 um stretch of membrane: waviness, mask width, bulges, branch points
summary.csv    one row per image
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bm.continuity import find_gaps
from bm.irregularity import measure_segments

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "gaps"

MASK_PATH = "entry1/measurement/event2/image1/image_2d/real"
AXIS_PATH = "entry1/measurement/event2/image1/image_2d/axis_i"


def read_nxs_mask(path: Path) -> tuple[np.ndarray, float]:
    """Return (mask, pixel_size_nm) from an annotated .nxs file."""
    import h5py
    import hdf5plugin  # noqa: F401 — registers decompression codecs

    with h5py.File(path, "r") as f:
        mask = f[MASK_PATH][()].astype(np.uint8)
        axis = f[AXIS_PATH][()]
        units = f[AXIS_PATH].attrs.get("units", "nm")

    pixel_size_nm = float(axis[1] - axis[0])
    if units == "um":
        pixel_size_nm *= 1000.0
    return mask, pixel_size_nm


def find_mask_files(folder: Path) -> list[Path]:
    """Return sorted list of *_Basal*.nxs mask files."""
    return sorted(
        p for p in folder.glob("*.nxs")
        if "asal" in p.stem.lower()
    )


def read_external_mask(
    mask_path: Path, nxs_folder: Path,
) -> tuple[np.ndarray, float, str]:
    """Read a .npy or .png mask and find the matching .nxs for pixel size."""
    stem = mask_path.stem
    nxs_candidates = list(nxs_folder.glob(f"{stem}.nxs"))
    if not nxs_candidates:
        parts = stem.split("_")
        for n in range(len(parts), 0, -1):
            prefix = "_".join(parts[:n])
            nxs_candidates = list(nxs_folder.glob(f"{prefix}.nxs"))
            if nxs_candidates:
                break

    if not nxs_candidates:
        raise FileNotFoundError(
            f"No .nxs file found for {mask_path.name} in {nxs_folder}"
        )

    import h5py
    import hdf5plugin  # noqa: F401

    nxs_path = nxs_candidates[0]
    with h5py.File(nxs_path, "r") as f:
        axis = f["entry1/measurement/event1/image1/image_2d/axis_i"][()]
        units = f["entry1/measurement/event1/image1/image_2d/axis_i"].attrs.get(
            "units", "nm"
        )
    pixel_size_nm = float(axis[1] - axis[0])
    if units == "um":
        pixel_size_nm *= 1000.0

    if mask_path.suffix == ".npy":
        mask = np.load(mask_path).astype(np.uint8)
    else:
        from PIL import Image
        mask = (np.array(Image.open(mask_path)) > 0).astype(np.uint8)

    return mask, pixel_size_nm, nxs_path.stem


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    """Write *rows* to *path* as a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {path} ({len(rows)} rows)")


def process_one(
    name: str, mask: np.ndarray, pixel_size_nm: float,
) -> tuple[list[dict], list[dict], dict]:
    """Run analysis on one image, return (gap_rows, stretch_rows, summary)."""
    gaps = find_gaps(mask, pixel_size_nm)
    stretches = measure_segments(mask, pixel_size_nm, segment_nm=1000.0)

    gap_rows = [
        {
            "image": name,
            "length_nm": g["length_nm"],
            "mid_row": g["mid_row"],
            "mid_col": g["mid_col"],
            "pixel_size_nm": pixel_size_nm,
        }
        for g in gaps
    ]

    stretch_rows = [
        {"image": name, "pixel_size_nm": pixel_size_nm, **s}
        for s in stretches
    ]

    total_length_nm = sum(s["length_nm"] for s in stretches)
    total_length_um = total_length_nm / 1000.0
    waviness_vals = [s["waviness"] for s in stretches] if stretches else [1.0]

    summary = {
        "image": name,
        "pixel_size_nm": round(pixel_size_nm, 2),
        "membrane_length_um": round(total_length_um, 2),
        "n_gaps": len(gaps),
        "gaps_per_um": round(len(gaps) / total_length_um, 3) if total_length_um > 0 else 0,
        "median_waviness": round(float(np.median(waviness_vals)), 4),
        "max_waviness": round(float(np.max(waviness_vals)), 4),
        "n_bulges": sum(s["n_bulges"] for s in stretches),
        "n_branch_points": sum(s["n_branch_points"] for s in stretches),
    }

    return gap_rows, stretch_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        nargs="?",
        default="data/raw/TEM_nxs_files",
        help="Folder with .nxs files (default: data/raw/TEM_nxs_files)",
    )
    parser.add_argument(
        "--masks",
        default=None,
        help="Folder of predicted masks (.npy or .png). "
        "Pixel size read from matching .nxs in FOLDER.",
    )
    parser.add_argument(
        "--out",
        default=str(OUT_DIR),
        help="Output folder (default: outputs/gaps)",
    )
    args = parser.parse_args()

    nxs_folder = Path(args.folder)
    out_dir = Path(args.out)

    all_gaps: list[dict] = []
    all_stretches: list[dict] = []
    all_summaries: list[dict] = []

    if args.masks:
        mask_dir = Path(args.masks)
        mask_files = sorted(
            p for p in mask_dir.iterdir()
            if p.suffix in {".npy", ".png"}
        )
        for mf in mask_files:
            print(f"Processing {mf.name} ...")
            mask, px, name = read_external_mask(mf, nxs_folder)
            g, s, sm = process_one(name, mask, px)
            all_gaps.extend(g)
            all_stretches.extend(s)
            all_summaries.append(sm)
    else:
        mask_files = find_mask_files(nxs_folder)
        if not mask_files:
            print(f"No *Basal*.nxs files found in {nxs_folder}")
            return
        for mf in mask_files:
            name = mf.stem
            print(f"Processing {name} ...")
            mask, px = read_nxs_mask(mf)
            g, s, sm = process_one(name, mask, px)
            all_gaps.extend(g)
            all_stretches.extend(s)
            all_summaries.append(sm)

    gap_fields = ["image", "length_nm", "mid_row", "mid_col", "pixel_size_nm"]
    stretch_fields = [
        "image", "pixel_size_nm", "length_nm", "waviness",
        "mask_width_mean_nm", "mask_width_cv", "n_bulges",
        "n_branch_points", "center_row", "center_col", "path",
    ]
    summary_fields = [
        "image", "pixel_size_nm", "membrane_length_um", "n_gaps",
        "gaps_per_um", "median_waviness", "max_waviness",
        "n_bulges", "n_branch_points",
    ]

    write_csv(out_dir / "gaps.csv", all_gaps, gap_fields)
    write_csv(out_dir / "stretches.csv", all_stretches, stretch_fields)
    write_csv(out_dir / "summary.csv", all_summaries, summary_fields)

    print("\n=== summary.csv ===")
    widths = {k: max(len(k), max(len(str(r[k])) for r in all_summaries))
              for k in summary_fields}
    header = "  ".join(k.rjust(widths[k]) for k in summary_fields)
    print(header)
    print("-" * len(header))
    for row in all_summaries:
        print("  ".join(str(row[k]).rjust(widths[k]) for k in summary_fields))


if __name__ == "__main__":
    main()
