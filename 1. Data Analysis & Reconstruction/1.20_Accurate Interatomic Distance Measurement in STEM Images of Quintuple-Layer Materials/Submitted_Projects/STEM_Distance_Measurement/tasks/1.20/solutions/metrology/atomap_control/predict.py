"""Label-free Atomap pipeline for 2D STEM TIFFs. See README.md."""

import os
from pathlib import Path

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[key] = "1"
# Respect caller cache locations so the source directory can be read-only.
os.environ["MPLBACKEND"] = "Agg"
import argparse
import contextlib
import csv
import time

import numpy as np
import tifffile
from hyperspy.signals import Signal2D
from atomap.atom_finding_refining import get_atom_positions
from atomap.api import Sublattice
from scipy.ndimage import gaussian_filter


def predict(img, pixel_A):
    img = np.ascontiguousarray(img, dtype=float)
    if not (img.ndim == 2 and np.isfinite(img).all() and pixel_A > 0):
        raise ValueError("invalid input")
    scale = 0.099172 / pixel_A
    clean = img - img.min()
    dog = gaussian_filter(clean, 3.1 * scale) - gaussian_filter(clean, 5 * scale)
    peaks = get_atom_positions(
        Signal2D(dog), separation=max(1, round(6 * scale)), threshold_rel=0.16
    )
    if not len(peaks):
        return []
    sub = Sublattice(peaks, image=clean)

    def neighbors():
        if len(peaks) > 1:
            sub.find_nearest_neighbors(nearest_neighbors=min(9, len(peaks)))

    def mask(frac):
        return (
            dict(percent_to_nn=frac)
            if len(peaks) > 1
            else dict(mask_radius=frac * 18 * scale)
        )

    def get_xy(a):
        return (float(a.pixel_x), float(a.pixel_y))

    def valid(a):
        x, y = get_xy(a)
        return 0 <= x < img.shape[1] and 0 <= y < img.shape[0]

    neighbors()
    states = []
    for a, p in zip(sub.atom_list, peaks, strict=True):
        err = ""
        try:
            a.refine_position_using_center_of_mass(clean, **mask(0.4))
            if not valid(a):
                raise ValueError("invalid centroid")
        except Exception as e:
            a.pixel_x, a.pixel_y = p
            err = "centroid:" + repr(e)
        states.append((get_xy(a), err))
    neighbors()
    result = []
    for a, p, (c, err) in zip(sub.atom_list, peaks, states, strict=True):
        a.sigma_x = a.sigma_y = 3 * scale
        try:
            a.refine_position_using_2d_gaussian(
                clean, rotation_enabled=True, **mask(0.4)
            )
            if not valid(a):
                raise ValueError("invalid fit")
            status = "fit" if a._gaussian_fitted else "atomap_com"
        except Exception as e:
            a.pixel_x, a.pixel_y = c
            status = "exception_com"
            err += " gaussian:" + repr(e)
        result.append((p, c, get_xy(a), status, err))
    return result


def run(inputs, out, start, end, step):
    with open(inputs) as f:
        rows = list(csv.DictReader(f))[start:end:step]
    assert rows and len(set(r["image_id"] for r in rows)) == len(rows)
    with contextlib.ExitStack() as stack:

        def writer(suffix, fields):
            f = stack.enter_context(
                open(out.with_name(out.stem + suffix + ".csv"), "x", newline="")
            )
            w = csv.writer(f)
            w.writerow(fields)
            return w, f

        writers = [
            writer(s, ["image_id", "x_px", "y_px"]) for s in ("_peaks", "_centroid", "")
        ]
        audit, af = writer("_fits", ["image_id", "index", "status", "error"])
        frames, ff = writer(
            "_frames",
            [
                "image_id",
                "predictions",
                "fit",
                "atomap_com",
                "exception_com",
                "errors",
                "seconds",
            ],
        )
        for r in rows:
            t = time.perf_counter()
            i = r["image_id"]
            img = tifffile.imread(inputs.parent / r["file"])
            result = predict(img, float(r["pixel_A"]))
            for j, row in enumerate(result):
                for (w, f), p in zip(writers, row[:3], strict=True):
                    w.writerow([i, *p])
                audit.writerow([i, j, *row[3:]])
            for w, f in writers:
                f.flush()
            af.flush()
            counts = [
                sum(row[3] == s for row in result)
                for s in ("fit", "atomap_com", "exception_com")
            ]
            line = [
                i,
                len(result),
                *counts,
                sum(bool(row[4]) for row in result),
                round(time.perf_counter() - t, 4),
            ]
            frames.writerow(line)
            ff.flush()
            print(*line, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int)
    p.add_argument("--step", type=int, choices=[1, 2], default=1)
    a = p.parse_args()
    run(a.inputs.resolve(), a.out.resolve(), a.start, a.end, a.step)
