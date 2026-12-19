"""From electron micrographs to basement-membrane masks and measurements, in one command.

uv run python run.py examples --out my_results

1. The trained model marks the membrane in each image. The result is a mask.
2. thickness/measure_tem_thickness.py measures the thickness in the grey values of the image.
3. scripts/measure_gaps.py finds gaps and irregularities in the mask.
4. scripts/find_patterns.py groups similar stretches of membrane.

README.md describes the files it writes.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
from skimage.io import imsave

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from data import load_image  # noqa: E402
from predict import MODEL_PATH, load_model, predict, save_overlay  # noqa: E402

TOO_COARSE_NM = 15.0  # the model is unreliable on images that are more zoomed out than this


def find_images(inputs: list[Path]) -> list[Path]:
    """Return the .nxs images. In a folder, images that already have an expert mask are skipped."""
    images = []
    for path in inputs:
        if path.is_file():
            images.append(path)
        else:
            files = sorted(p for p in path.glob("*.nxs") if not p.name.startswith("."))
            annotated = {p.stem.split("_Basal")[0] for p in files if "_Basal" in p.stem}
            images += [p for p in files if p.stem.split("_Basal")[0] not in annotated]
    if not images:
        sys.exit("No .nxs images found.")
    if len({p.parent for p in images}) > 1:
        sys.exit("Put all images in the same folder.")
    return images


def step(script: str, *args: object) -> None:
    """Run one of the measuring scripts, and stop if it fails."""
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], check=True, stdout=subprocess.DEVNULL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", type=Path, nargs="+", help="TEM images (.nxs), or a folder of them")
    parser.add_argument("--out", type=Path, default=Path("my_results"))
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    images = find_images(args.images)
    out = args.out
    masks = out / "masks"
    for folder in (masks, out / "overlays"):
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.iterdir():  # masks of an earlier run would be measured again
            old.unlink()
    shutil.rmtree(out / "patterns", ignore_errors=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"1/4 Finding the membrane in {len(images)} images on the {device}", flush=True)
    model = load_model(args.model, device)
    coarse = []
    for path in images:
        image, pixel_size_nm = load_image(path)
        mask = predict(model, image, pixel_size_nm)
        print(f"    {path.stem}: {'found' if mask.any() else 'no membrane found'}", flush=True)
        save_overlay(out / "overlays" / f"{path.stem}.jpg", image, mask)
        if mask.any():
            imsave(masks / f"{path.stem}.png", mask.astype("uint8") * 255, check_contrast=False)
            if pixel_size_nm > TOO_COARSE_NM:
                coarse.append(path.stem)
    if not any(masks.iterdir()):
        sys.exit("No membrane found in any image, so there is nothing to measure.")

    folder = images[0].parent
    print("2/4 Measuring thickness", flush=True)
    step("thickness/measure_tem_thickness.py", folder, "--masks", masks, "--output", out, "--no-overlays")
    print("3/4 Finding gaps and irregularities", flush=True)
    step("scripts/measure_gaps.py", folder, "--masks", masks, "--out", out)
    print("4/4 Grouping similar stretches", flush=True)
    step("scripts/find_patterns.py", "--stretches", out / "stretches.csv", "--thickness", out / "thickness_quality.csv",
         "--nxs-folder", folder, "--exclude", ",".join(coarse), "--out", out / "patterns")

    # One row per image. `coarse_sampling` marks positions with too few pixels across the membrane.
    summary = pd.read_csv(out / "summary.csv")
    points = pd.read_csv(out / "thickness_quality.csv")
    points = points[points["coarse_sampling"] == 0]
    summary.insert(3, "thickness_median_nm", summary["image"].map(points.groupby("image")["thickness_nm"].median().round(1)))
    summary["too_zoomed_out"] = summary["image"].isin(coarse)
    summary.to_csv(out / "summary.csv", index=False)
    (out / "thickness_per_position.csv").unlink()  # the same points are in thickness_quality.csv
    (out / "image_summary.csv").unlink()

    # Totals over all images that are not too zoomed out.
    good = summary[~summary["too_zoomed_out"]]
    points = points[points["image"].isin(good["image"])]["thickness_nm"]
    length_um = good["membrane_length_um"].sum()
    overview = {
        "images": len(good),
        "images_left_out_because_too_zoomed_out": coarse,
        "membrane_length_um": round(float(length_um), 1),
        "thickness_median_nm": round(float(points.median()), 1) if len(points) else None,
        "thickness_middle_half_nm": [round(float(q), 1) for q in points.quantile([0.25, 0.75])] if len(points) else None,
        "candidate_gaps": int(good["n_gaps"].sum()),
        "candidate_gaps_per_um": round(float(good["n_gaps"].sum() / length_um), 3) if length_um else None,
    }
    clusters = out / "patterns" / "clusters.csv"
    if clusters.exists():
        table = pd.read_csv(clusters)
        overview["pattern_groups"] = int(table.loc[table["cluster"] >= 0, "cluster"].nunique())
        overview["unusual_stretches"] = int(table["outlier"].sum())
    (out / "overview.json").write_text(json.dumps(overview, indent=2) + "\n")
    print(json.dumps(overview, indent=2))
    print(f"Done. See {out}/")


if __name__ == "__main__":
    main()
