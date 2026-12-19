"""Validate the released TS014 fits, or replay them with the official 3-D scorer."""

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path


DEFAULT_TABLE = Path(__file__).resolve().parents[1] / "results" / "G04_L15_display_transforms_zyx.csv"
FIELDS = [f"TS{i:03d}" for i in range(1, 16) if i != 14]
AUXILIARY = {"TS006", "TS008"}
CENTRE = (33.5, 275.5, 275.5, 1.0)


def read_fits(path):
    """Check each high-to-medium matrix against its independently reported geometry."""
    fits = {}
    with path.open(encoding="utf-8-sig", newline="") as fp:
        for row in csv.DictReader(fp):
            if row["reference"] != "TS014":
                continue  # The same table also includes two TS014-to-TS016 transforms.
            field = row["source"]
            status = "auxiliary_initial_position" if field in AUXILIARY else "automatic"
            if field not in FIELDS or field in fits or row["status"] != status:
                raise ValueError(f"Unexpected, duplicate or incorrectly labelled field {field}")
            matrix = [[float(row[f"T{i}{j}"]) for j in range(4)] for i in range(4)]
            z, y, x = [float(row[f"centre_{a}_voxels"]) for a in "zyx"]
            xy, dz = float(row["xy_ratio"]), float(row["z_ratio"])
            angle = math.radians(float(row["clockwise_deg"]))
            c, s = xy * math.cos(angle), xy * math.sin(angle)
            expected = ((dz, 0, 0), (0, c, s), (0, -s, c), (0, 0, 0))
            for m, basis, target in zip(matrix, expected, (z, y, x, 1)):
                centre = sum(a * b for a, b in zip(m, CENTRE))
                if not all(math.isfinite(t) for t in m) or not (
                    abs(centre - target) < 1e-7 and all(abs(a - b) < 1e-9 for a, b in zip(m, basis))
                ):
                    raise ValueError(f"{field} matrix disagrees with its geometry")
            scores = (float(row["ssim"]), float(row["mean_projection_sad"]))
            if not (-1 <= scores[0] <= 1 and math.isfinite(scores[1]) and scores[1] >= 0):
                raise ValueError(f"Invalid reference score for {field}")
            fits[field] = matrix, scores
    if set(fits) != set(FIELDS):
        raise ValueError(f"Missing fits for {sorted(set(FIELDS) - set(fits))}")
    return fits


def find_inputs(root, fields):
    """Allow the original archive member names or the shorter local-cache names."""
    names = {}
    for field in ["TS014", *fields]:
        spacing = 40 if field == "TS014" else 11
        names[f"G04_L15_ts_{field[2:]}_{spacing}__00Apx_corrected_iter30.mrc"] = field
        names[f"{field}.mrc"] = field
    paths = {}
    for path in root.rglob("*.mrc"):
        if path.name in names and path.is_file():
            field = names[path.name]
            if field in paths:
                raise ValueError(f"Multiple files for {field}. Point --data at just one set.")
            paths[field] = path
    missing = set(names.values()) - set(paths)
    if missing:
        raise ValueError(f"No corrected_iter30 MRC for {sorted(missing)} under {root}")
    return paths


def open_volume(path, shape):
    import mrcfile

    mrc = mrcfile.mmap(path, mode="r")
    h = mrc.header
    if mrc.data.shape != shape or mrc.data.dtype != "<f4" or (h.mapc, h.mapr, h.maps) != (1, 2, 3):
        mrc.close()
        raise ValueError(f"Expected a float32 ZYX volume of shape {shape} at {path}")
    return mrc


def replay(args, fits, fields):
    import numpy as np

    if args.scorer_src:
        if not (args.scorer_src / "hackathon_alignment" / "compare.py").is_file():
            raise ValueError("--scorer-src must point to the organisers' src directory")
        sys.path.insert(0, str(args.scorer_src.resolve()))
    from hackathon_alignment.compare import check_correlations_3d

    paths = find_inputs(args.data, fields)
    measured = {}
    failures = []
    print("Field   Status            SSIM           SAD      SSIM delta     SAD delta", flush=True)
    with open_volume(paths["TS014"], (150, 1122, 1122)) as medium:
        for field in fields:
            matrix, reference = fits[field]
            with open_volume(paths[field], (68, 552, 552)) as high:
                # The official implementation normalises high-magnification slices in place.
                scores = check_correlations_3d(medium.data, (high.data.copy(), np.asarray(matrix)))
            ss, sad = measured[field] = tuple(map(float, scores))
            ds, dd = ss - reference[0], sad - reference[1]
            status = "auxiliary" if field in AUXILIARY else "automatic"
            print(f"{field}   {status:<10}  {ss:12.8f}  {sad:12.3f}  {ds:+14.3g}  {dd:+12.3g}", flush=True)
            if not (abs(ds) <= 1e-6 and abs(dd) <= 1.0):
                failures.append(field)
    print_means(measured)
    if failures:
        raise ValueError(f"Scores differ from the release beyond tolerance for {failures}")


def print_means(scores):
    for name, subset in [
        ("Automatic", [f for f in scores if f not in AUXILIARY]),
        ("All displayed", list(scores)),
    ]:
        if subset and (name == "Automatic" or AUXILIARY.intersection(subset)):
            ss, sad = [statistics.fmean(scores[f][i] for f in subset) for i in (0, 1)]
            print(f"{name} (n={len(subset)}): SSIM {ss:.8f}, mean projection SAD {sad:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="validate CSV and summarise stored scores only")
    mode.add_argument("--data", type=Path, help="directory containing extracted IsoNet MRC files")
    parser.add_argument("--field", choices=FIELDS, help="score one field instead of all 14")
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE, help="override the release CSV path")
    parser.add_argument("--scorer-src", type=Path, help="organisers' src directory if not installed")
    args = parser.parse_args()
    try:
        fits = read_fits(args.table)
        if args.check:
            if args.field or args.scorer_src:
                parser.error("--field and --scorer-src require --data")
            print("Validated 14 high-to-medium transforms. Stored scores only.")
            print_means({f: fits[f][1] for f in FIELDS})
        else:
            replay(args, fits, [args.field] if args.field else FIELDS)
    except (OSError, KeyError, ValueError, ImportError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
