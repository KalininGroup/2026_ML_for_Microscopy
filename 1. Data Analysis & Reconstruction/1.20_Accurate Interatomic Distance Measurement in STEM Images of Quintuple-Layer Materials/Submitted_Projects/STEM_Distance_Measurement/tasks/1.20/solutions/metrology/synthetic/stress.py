"""Fresh thin-cell abTEM sweeps. No measured specimen, CIF or calibrated dose."""

import csv
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from generate import lattice, PX, SITES

CHANGES = ("gap", "within", "inplane")
DELTAS = (0, -3, 3, -7, 7)
SEEDS = range(720000, 720010)
NX, NY = 36, 96


def scan(pitch, ds, depth):
    """Build the potential from the changed geometry before each scan, in Å."""
    import abtem
    from ase import Atoms

    abtem.config.set(
        {
            "device": "cpu",
            "fft": "numpy",
            "dask.lazy": False,
            "diagnostics.progress_bar": False,
        }
    )
    repeat = ds.sum()
    heights = np.r_[0.0, ds.cumsum()[:-1]]
    atoms = Atoms(cell=(pitch * 3, repeat * 3, 8.0), pbc=True)
    for b in range(3):
        for l, species in enumerate(("Se", "In", "Se", "In", "Se")):
            for c in range(3):
                x = (c + ((b - l) % 3) / 3) * pitch
                for z in depth[l]:
                    atoms.append(
                        Atoms(species, positions=[[x, b * repeat + heights[l], z]])[0]
                    )
    assert len(atoms) == 90
    potential = abtem.Potential(
        atoms, gpts=(180, 480), slice_thickness=4.0, device="cpu"
    ).build(lazy=False)
    probe = abtem.Probe(energy=200e3, semiangle_cutoff=22, device="cpu")
    probe.grid.match(potential)
    detector = abtem.AnnularDetector(inner=55, outer=100)
    y, x = np.indices((NY, NX))
    points = np.c_[x.ravel() * pitch / NX, y.ravel() * repeat / NY]
    ids = np.arange(0, len(points), 257)
    positions = np.vstack([points, points[ids] + [pitch / 3, repeat]])
    out = []
    for j in range(0, len(positions), 24):
        result = probe.scan(
            potential,
            scan=abtem.CustomScan(positions[j : j + 24]),
            detectors=detector,
            max_batch=8,
            lazy=False,
        )
        out.extend(np.asarray(result.array).ravel())
    v = np.asarray(out)
    assert np.isfinite(v).all() and (v > 0).all()
    err = np.max(abs(v[len(points) :] - v[ids])) / v.max()
    assert err < 0.01
    return v[: len(points)].reshape(NY, NX), err


def acquire(tile, pitch, repeat, origin, u, n, blur, dose, jitter, read, row, seed):
    cell = np.vstack([np.roll(tile, i * NX // 3, axis=1) for i in range(3)])
    field = gaussian_filter(
        cell, (100 * blur * NY / repeat, 100 * blur * NX / pitch), mode="wrap"
    )
    y, x = np.indices((256, 256))
    xy = np.stack([x, y], axis=-1).astype(float) - origin
    if seed:
        r = np.random.default_rng(seed)
        xy[:, :, 0] += r.normal(0, jitter, (256, 1))
    ix, iy = (xy @ u) * PX * NX / pitch, (xy @ n) * PX * NY / repeat
    a = map_coordinates(field, [iy, ix], order=3, mode="grid-wrap").astype(float)
    if seed:
        # Contrast proxy anchored to supplied training IDs 0..179 (high-noise
        # median percentiles). Do not interpret these counts as thin-cell yield.
        lo, hi = np.percentile(a, [1, 99])
        mean = np.maximum(0.0, 0.031 + 0.15 * (a - lo) / (hi - lo))
        electrons = dose * (PX / 100) ** 2
        a = r.poisson(mean * electrons) / electrons
        a += 0.15 * (r.normal(0, read, a.shape) + r.normal(0, row, (256, 1)))
    lo, hi = np.percentile(a, [1, 99])
    assert hi > lo and np.isfinite(a).all()
    return ((a - lo) / (hi - lo)).astype("f")


def render(root):
    from contextlib import ExitStack
    from time import monotonic

    start = monotonic()
    weights = root / "frozen.npz"
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == (
        "66b98b48caeae575c6bc472a9e7d972c32e4ccd4163c271d4fb5f347bbe7715c"
    )
    print("PID", os.getpid(), "frozen", weights)
    with ExitStack() as stack:
        writers = {}
        for tag in ("thin", "counts"):
            folder = root / "simulation" / tag
            (folder / "images").mkdir(parents=True)
            meta, lab = [
                csv.writer(
                    stack.enter_context((folder / f"{name}.csv").open("x", newline=""))
                )
                for name in ("inputs", "labels")
            ]
            meta.writerow(
                (
                    "image_id file pixel_A geometry_id phase change delta_pm replicate "
                    "ux uy nx ny pitch_pm d12_pm d23_pm d34_pm d45_pm gap_pm seed noise_seed "
                    "blur_A dose_proxy jitter_px read_frac row_frac translation_error"
                ).split()
            )
            lab.writerow("image_id x_px y_px site layer atom_id".split())
            writers[tag] = (folder, meta, lab)
        for seed in SEEDS:
            rng = np.random.default_rng(seed + 10000)
            depth = rng.uniform(-0.6, 0.6, (5, 2)) + [2.0, 6.0]
            blur = rng.uniform(0.2, 0.6)
            params = [
                10 ** rng.uniform(4, 5),
                rng.uniform(0, 0.5),
                rng.uniform(0, 0.05),
                rng.uniform(0, 0.03),
            ]
            gid = f"probe{seed}"
            for k, change in enumerate(CHANGES):
                for i, d in enumerate(DELTAS):
                    p, l, b, c, u, n, pitch, ds = lattice(
                        np.random.default_rng(seed), change, d
                    )
                    (origin,) = p[(b == 0) & (l == 0) & (c == 0)]
                    if k == 0 or d != 0:
                        tile, err = scan(pitch / 100, ds / 100, depth)
                        if d == 0:
                            zero = tile, err
                    else:
                        tile, err = zero
                    for tag, (folder, meta, lab) in writers.items():
                        key = f"{tag}_{gid}_{change}_{d}"
                        noise = seed * 100 + k * 10 + i if tag == "counts" else 0
                        a = acquire(
                            tile, pitch, ds.sum(), origin, u, n, blur, *params, noise
                        )
                        name = f"images/{key}.tif"
                        Image.fromarray(a).save(folder / name)
                        actual = params if noise else [0] * 4
                        meta.writerow(
                            [
                                key,
                                name,
                                PX / 100,
                                gid,
                                "beta",
                                change,
                                d,
                                0,
                                *u,
                                *n,
                                pitch,
                                *ds,
                                seed,
                                noise,
                                blur,
                                *actual,
                                err,
                            ]
                        )
                        for j in np.flatnonzero(((p >= -0.5) & (p <= 255.5)).all(1)):
                            lab.writerow(
                                [
                                    key,
                                    *p[j],
                                    SITES[l[j]],
                                    f"L{l[j] + 1}",
                                    f"{b[j]}.{l[j] + 1}.{c[j]}",
                                ]
                            )
                    print(
                        gid,
                        change,
                        d,
                        "translation",
                        float(err),
                        "elapsed",
                        round(monotonic() - start, 1),
                        "cpu",
                        round(time.process_time(), 1),
                        flush=True,
                    )


if __name__ == "__main__":
    render(Path(sys.argv[1]).resolve())
