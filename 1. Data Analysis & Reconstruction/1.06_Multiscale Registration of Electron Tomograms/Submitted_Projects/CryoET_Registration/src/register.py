"""Register the high-magnification G04_L15 fields to TS014."""

import argparse
import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Restrict nested BLAS parallelism during per-field searches.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import contours
import numpy as np
import tilts
from scipy import ndimage as ndi

import float_search as search
from float_search import IDS, raw, write_json


def score(t, T):
    """The scorer normalizes input slices in place. Pass a private copy-on-write mapping."""
    from hackathon_alignment import compare

    return tuple(map(float, compare.check_correlations_3d(raw("014"), (raw(t, writable=True), T))))


def field(t, output, coeff):
    import refine

    base = np.asarray(search.prior[t]["T_zyx"])
    initial_ssim, initial_sad = score(t, base)
    candidate = contours.locate(t, output)
    if candidate is None:
        # Keep the initial estimate for the map, exclude it from automatic comparisons.
        T = base
        status = "auxiliary_initial_position"
        ssim, sad = initial_ssim, initial_sad
    else:
        gray = refine.refit(t, coeff, candidate, output)
        proposal = refine.sweep(t, coeff, gray, output)
        T = np.asarray(proposal["T_zyx"])
        status = "automatic"
        ssim, sad = score(t, T)
        np.testing.assert_allclose(ssim, proposal["best"]["ssim"], rtol=0, atol=2e-7)
    contours.check(t, T)
    x, y, z = contours.xyz(T)
    record = dict(
        source="TS" + t,
        reference="TS014",
        status=status,
        centre_x_voxels=x,
        centre_y_voxels=y,
        centre_z_voxels=z,
        clockwise_deg=np.degrees(np.arctan2(T[1, 2], T[1, 1])),
        xy_ratio=contours.ratio(T),
        z_ratio=T[0, 0],
        ssim=ssim,
        mean_projection_sad=sad,
        **{f"T{i}{j}": T[i, j] for i in range(4) for j in range(4)},
    )
    diag = {"initial_ssim": initial_ssim, "initial_sad": initial_sad, "result": record}
    if status == "automatic":
        ctx = tilts.prepare(t)
        # Only odd stack indices are withheld during contour acceptance.
        ncc = tilts.evaluate(ctx, T)["ncc"]
        diag["tilt_ncc"] = ncc
        diag["withheld_mean"] = float(np.mean(ncc[1::2]))
        shifts = {}
        for axis in ("x", "y", "z"):
            for step in (-2, 2):
                shifted = T.copy()
                shifted["zyx".index(axis), 3] += step
                v = tilts.evaluate(ctx, shifted)["ncc"]
                shifts[f"{axis}{step:+d}"] = float(np.mean(v[1::2]))
        diag["withheld_shifted_means"] = shifts
    write_json(output / (t + "_result.json"), diag)
    print(t, status, ssim, sad, flush=True)
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--data", type=Path, required=True, help="Directory of files prepared by prepare.py"
    )
    cli.add_argument("--output", type=Path, required=True, help="Directory for new results")
    cli.add_argument(
        "--fields", nargs="+", choices=IDS, default=IDS, help="Fields to refine after global search"
    )
    cli.add_argument("--workers", type=int, default=1, help="Concurrent field jobs, limited by RAM")
    cli.add_argument(
        "--initial-only", action="store_true", help="Stop after 3D correlation and yaw estimation"
    )
    cli.add_argument(
        "--scorer-src", type=Path, help="Optional src folder of the official scorer checkout"
    )
    args = cli.parse_args()
    if not args.initial_only:
        if args.scorer_src is not None:
            if not (args.scorer_src / "hackathon_alignment" / "compare.py").is_file():
                cli.error("Expected hackathon_alignment/compare.py under --scorer-src")
            sys.path.insert(0, str(args.scorer_src.resolve()))
        try:
            from hackathon_alignment import compare
        except ImportError as exc:
            cli.error(f"Cannot load the challenge scorer ({exc}). See src/README.md.")
        print("Using scorer", compare.__file__, flush=True)
    if args.workers < 1 or len(set(args.fields)) != len(args.fields):
        cli.error("Use a positive worker count and unique field names")
    args.output.mkdir(exist_ok=True, parents=True)
    search.RAW = args.data
    search.RUN = args.output
    search.run_search()
    if args.initial_only:
        return
    tilts.initialize(args.data, args.output)
    coeff = ndi.spline_filter(raw("014"), order=3, output=np.float64, mode="constant")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda t: field(t, args.output, coeff), args.fields))
    with (args.output / "transforms.csv").open("w", encoding="utf8", newline="") as out:
        table = csv.DictWriter(out, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    auto = [r for r in rows if r["status"] == "automatic"]
    print(f"Automatic passes: {len(auto)}/{len(rows)}")
    if auto:
        for key in ("ssim", "mean_projection_sad"):
            print(key, np.mean([r[key] for r in auto]))


if __name__ == "__main__":
    main()
