"""Finding the datasets, grouping candidate files by volume (ROI), and checking
them before anything is measured."""
from collections import Counter

import tifffile


# --------------------------------------------------------------------------
# Finding and reading files
# --------------------------------------------------------------------------
def find_volumes(folder, prefix):
    """{volume: {"gt": path or None, "image": path or None, "candidates": [paths]}}."""
    volumes = {}
    for d in sorted(p for p in folder.rglob("segmentations") if p.is_dir()):
        for f in sorted(d.glob(f"{prefix}*_pred_*.tif*")):
            v = f.stem.split("_pred_")[0]
            if v not in volumes:
                gt = next((d.parent / "sample_groundtruth").glob(f"{v}_gt.tif*"), None)
                image = next((d.parent / "image").glob(f"{v}.tif*"), None)
                volumes[v] = {"gt": gt, "image": image, "candidates": []}
            volumes[v]["candidates"].append(f)
        if volumes:
            break  # ignore further copies of the same dataset
    return volumes


def tiff_shape(path):
    """Shape of a TIFF without reading its pixels (singleton axes dropped)."""
    with tifffile.TiffFile(path) as tif:
        return tuple(n for n in tif.series[0].shape if n != 1)


# --------------------------------------------------------------------------
# Checks: report problems, never fix them
# --------------------------------------------------------------------------
def check_volumes(volumes):
    """Count the candidates of every ROI and compare each mask's size with its
    image. Returns a list of warnings; nothing is changed or skipped."""
    problems = []
    counts = Counter({v: len(d["candidates"]) for v, d in volumes.items()})
    sizes = Counter(counts.values())
    usual = sizes.most_common(1)[0][0]
    print("Candidates per ROI: " + ", ".join(f"{n} in {k} ROIs" for n, k in sorted(sizes.items())))
    for v, n in sorted(counts.items()):
        if n < usual:
            problems.append(f"{v}: only {n} candidates, most ROIs have {usual}")
    for v, d in volumes.items():
        if d["image"] is None:
            problems.append(f"{v}: no image found")
            continue
        try:
            expected = tiff_shape(d["image"])
        except Exception as err:
            problems.append(f"{v}: image could not be read ({type(err).__name__})")
            continue
        for f in d["candidates"]:
            try:
                shape = tiff_shape(f)
            except Exception:
                continue  # an unreadable mask is reported when it is measured
            if shape != expected:
                problems.append(f"{f.name}: size {shape} differs from its image {expected}")
    return problems
