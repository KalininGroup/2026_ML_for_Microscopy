"""Report native brass EDS evidence after selection, independently of AFM coverage."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from afmflow.adaptive_replay import digest, read_csv


def summarize(eds, x, y, radius):
    """Count valid spectra, assigned spectra and high-ratio assignments in a disk."""
    labels = eds["labels"]
    if labels.ndim != 2 or any(eds[k].shape != labels.shape for k in ("valid_mask", "low_yield_mask")):
        raise ValueError("Inconsistent EDS maps")
    if any(eds[k].dtype.kind != "b" for k in ("valid_mask", "low_yield_mask")):
        raise ValueError("Expected Boolean EDS masks")
    ny, nx = labels.shape
    if radius < 1 or not (radius <= x < nx - radius and radius <= y < ny - radius):
        raise ValueError("Expected a complete disk on the native grid")
    yy, xx = np.ogrid[:ny, :nx]
    disk = (xx - x)**2 + (yy - y)**2 <= radius**2
    valid = disk & eds["valid_mask"]
    assigned = valid & ~eds["low_yield_mask"] & np.isin(labels, (0, 1))
    size, n, k = (int(mask.sum()) for mask in (disk, valid, assigned))
    high = int(np.count_nonzero(assigned & (labels == 1)))
    if n / size < 0.8:
        status = "insufficient EDS coverage"
    elif k / n < 0.8:
        status = "unresolved"
    elif high / k >= 0.5:
        status = "higher Cu signal supported"
    else:
        status = "below Cu signal criterion"
    return dict(disk_pixels=size, valid_spectra=n, assigned=k, cu_higher=high,
                cu_higher_fraction=high / k if k else None, eds_status=status)


def report(run, plan):
    folder = run / "ml04"
    manifest = json.loads((plan / "request_manifest.json").read_text())
    table = plan / "request_plan.csv"
    if manifest["goal"] != "cu_with_relief" or manifest["frozen_plan_sha256"] != digest(table):
        raise ValueError("Expected an unchanged frozen brass joint plan")
    for filename in ("ml_features_04.npz", "ml_metadata_04.json"):
        expected = [v for k, v in manifest["input_sha256"].items() if Path(k).name == filename]
        if expected != [digest(folder / filename)]:
            raise ValueError(f"Mismatch with frozen input {filename}")
    meta = json.loads((folder / "ml_metadata_04.json").read_text())
    if meta["sample"] != "Brass" or meta["axis_order"] != ["y_pixel", "x_pixel"]:
        raise ValueError("Expected a native brass EDS grid")
    with np.load(folder / "ml_features_04.npz", allow_pickle=False) as z:
        eds = {k: z[k] for k in ("labels", "valid_mask", "low_yield_mask")}
        for length, key in zip(eds["labels"].shape, ("y_pixel", "x_pixel")):
            if not np.array_equal(z[key], np.arange(length)):
                raise ValueError(f"Expected zero-based {key}")
    if not np.isin(eds["labels"], [-1, 0, 1, 2]).all():
        raise ValueError("Unexpected brass labels")
    keys = ("priority", "category", "x_eds_pixel", "y_eds_pixel", "radius_pixels")
    rows = []
    for row in read_csv(table):
        counts = summarize(eds, *(int(row[k]) for k in keys[2:]))
        rows.append({**{k: row[k] for k in keys}, **counts})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "plan", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    rows = report(args.run, args.plan)
    if not rows:
        parser.error("Plan has no ROIs")
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Retrospective EDS signal only. No concentration or AFM conclusion.")
    for row in rows:
        print(row["priority"], row["category"], row["eds_status"])
