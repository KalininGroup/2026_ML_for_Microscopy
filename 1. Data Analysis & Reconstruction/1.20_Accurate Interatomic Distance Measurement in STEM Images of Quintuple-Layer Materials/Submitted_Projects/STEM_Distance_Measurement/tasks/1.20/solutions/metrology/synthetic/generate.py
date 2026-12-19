"""Projected motif geometry in pm, then render. No image warping."""

import csv
import os
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PX = 9.9172
SITES = np.array(["Se_outer", "In", "Se_center", "In", "Se_outer"])
F = np.array(
    [
        0.0,
        0.14869102119509575,
        0.3520120121882478,
        0.5553330031813999,
        0.7040240243764957,
        1.0,
    ]
)
SIGNS = [0, -1, 1, -2, 2, -5, 5, -10, 10, -20, 20]
BASE = dict(pilot=100000, train=200000, dev=300000, test=400000, review=500000)


def check():
    if not sys.platform.startswith("linux"):
        return
    m = int(
        next(
            x.split()[1] for x in open("/proc/meminfo") if x.startswith("MemAvailable:")
        )
    )
    psi = lambda name: float(
        Path("/proc/pressure", name).read_text().split()[1].split("=")[1]
    )
    if (
        os.getloadavg()[0] > 12
        or m < 128 * 1024**2
        or psi("memory") > 1
        or psi("io") > 10
        or psi("cpu") > 35
        or shutil.disk_usage(".").free < 500 * 2**30
    ):
        sys.exit("Pressure stop")


def lattice(r, change, delta):
    theta = r.uniform(-np.pi / 2, np.pi / 2)
    u = np.array([np.cos(theta), np.sin(theta)])
    n = np.array([-u[1], u[0]])
    pitch = 689.3285 / 2 * r.uniform(0.985, 1.015)
    ds = np.diff(F) * 907.892 * r.uniform(0.99, 1.01)
    ds *= r.uniform(0.985, 1.015, 5)
    origin = 127.5 + (u * r.uniform(-170, 170) + n * r.uniform(-440, 440)) / PX
    if change == "gap":
        ds[4] += delta
    if change == "within":
        ds[:4] += delta
    if change == "inplane":
        pitch += delta
    b, l, c = np.indices((9, 5, 19)).reshape(3, -1)
    b -= 4
    c -= 9
    x = (c + ((b - l) % 3) / 3) * pitch
    y = b * ds.sum() + np.r_[0.0, ds.cumsum()][l]
    p = origin + (x[:, None] * u + y[:, None] * n) / PX
    if change == "disorder":
        p += r.uniform(0.4, 1.7) * np.clip(r.standard_normal(p.shape), -2, 2)
    if change == "random":
        # Hard-core random sites. Layer codes only indicate the nominal site class.
        pts = np.empty((160, 2))
        m = 0
        for z in r.uniform(-24, 279, (1200, 2)):
            if np.all(np.sum((pts[:m] - z) ** 2, axis=1) > 14**2):
                pts[m] = z
                m += 1
                if m == len(pts):
                    break
        assert m == len(pts)
        p, l, b, c = pts, r.integers(0, 5, m), np.zeros(m, int), np.arange(m)
    return p, l, b, c, u, n, pitch, ds


def render(p, l, seed, clean):
    r = np.random.default_rng(seed)
    blur = r.uniform(0.2, 0.6)
    sigma = np.hypot(0.26, blur) * 100 / PX
    gain = np.array([1.0, r.uniform(1.2, 1.85), r.uniform(0.82, 1.18), 0.0, 1.0])
    gain[3] = gain[1]
    a = np.zeros((256, 256))
    t = np.arange(256)
    R = int(np.ceil(5 * sigma))
    for (x, y), g in zip(p, gain[l]):
        if min(x, y, 255 - x, 255 - y) < -R:
            continue
        i, j = int(np.rint(x)), int(np.rint(y))
        X, Y = slice(max(0, i - R), i + R + 1), slice(max(0, j - R), j + R + 1)
        h = lambda z: np.exp(-0.5 * (z / sigma) ** 2)
        a[Y, X] += g * np.outer(h(t[Y] - y), h(t[X] - x))
    dose = 10 ** r.uniform(4, 5)
    if not clean:
        # Common random numbers across sign, Gaussian shot-noise approximation.
        a += 0.15
        a += np.sqrt(a / (0.12 * dose * (PX / 100) ** 2)) * r.standard_normal(a.shape)
        a += r.uniform(0, 0.05) * r.standard_normal(a.shape) + r.uniform(
            0, 0.03
        ) * r.standard_normal((256, 1))
    lo, hi = np.percentile(a, [1, 99])
    return ((a - lo) / (hi - lo)).astype("f"), blur, 0 if clean else dose


def generate(folder, split, indices):
    start = time.monotonic()
    print(os.getpid(), split, indices, np.__version__, flush=True)
    check()
    (folder / "images").mkdir(parents=True)
    with (
        (folder / "inputs.csv").open("x") as f,
        (folder / "labels.csv").open("x") as h,
        (folder / "atoms.csv").open("x") as g,
    ):
        inp, lab, atom = map(csv.writer, (f, h, g))
        inp.writerow(
            "image_id file pixel_A geometry_id phase change delta_pm replicate ux uy nx ny pitch_pm d12_pm d23_pm d34_pm d45_pm gap_pm seed noise_seed blur_A dose_proxy".split()
        )
        lab.writerow("image_id x_px y_px site layer atom_id".split())
        atom.writerow("image_id block row col".split())
        count = 0
        for index in indices:
            seed = BASE[split] + index
            gid = f"{split}{index:04d}"
            changes = ["gap", "within", "inplane"]
            if split == "train" and index >= 24:
                changes = ["disorder" if index < 624 else "random"]
            for k, change in enumerate(changes):
                for delta in SIGNS if len(changes) > 1 else [0]:
                    check()
                    iid = f"{gid}_{change}_{delta}"
                    p, l, b, c, u, n, pitch, ds = lattice(
                        np.random.default_rng(seed), change, delta
                    )
                    noise = seed * 100 + 10 * k
                    a, blur, dose = render(p, l, noise, index % 10 == 0)
                    assert np.isfinite(a).all() and a.std() > 0.01
                    name = f"images/{iid}.tif"
                    Image.fromarray(a).save(folder / name)
                    if change == "random":
                        u = n = ["", ""]
                        pitch = ""
                        ds = [""] * 5
                    inp.writerow(
                        [
                            iid,
                            name,
                            PX / 100,
                            gid,
                            "random" if change == "random" else "beta",
                            change,
                            delta,
                            0,
                            *u,
                            *n,
                            pitch,
                            *ds,
                            seed,
                            noise,
                            blur,
                            dose,
                        ]
                    )
                    for j in np.flatnonzero(((p >= -0.5) & (p <= 255.5)).all(1)):
                        lab.writerow(
                            [
                                iid,
                                *p[j],
                                SITES[l[j]],
                                f"L{l[j] + 1}",
                                f"{b[j]}.{l[j] + 1}.{c[j]}",
                            ]
                        )
                        atom.writerow([iid, b[j], l[j] + 1, c[j]])
                    count += 1
    print(
        count,
        "images",
        time.monotonic() - start,
        "s",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak RSS KiB",
    )


if __name__ == "__main__":
    generate(
        Path(sys.argv[1]).resolve(),
        sys.argv[2],
        range(int(sys.argv[3]), int(sys.argv[4])),
    )
