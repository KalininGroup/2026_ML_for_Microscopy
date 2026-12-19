"""One held-out projected motif control. Only use after FREEZE. No CIF or fitted depth."""

from pathlib import Path
import os, resource, time, csv, hashlib

start = time.monotonic()
import sys

w = Path(sys.argv[1]).resolve()
if not (w / "FREEZE").is_file():
    raise SystemExit("HELD until FREEZE")
resource.setrlimit(resource.RLIMIT_CPU, (500, 520))
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
import abtem
from ase import Atoms
from PIL import Image
from generate import F, SITES

abtem.config.set(
    {
        "device": "cpu",
        "fft": "numpy",
        "dask.lazy": False,
        "diagnostics.progress_bar": False,
    }
)
P = 6.893285 / 2
D = 27.23676 / 3
px = 0.099172
blur = 0.4
nx, ny = 36, 96
a = np.deg2rad(17.0)
u = np.array([np.cos(a), np.sin(a)])
n = np.array([-u[1], u[0]])
origin = np.array([127.23, 127.71])
offset = np.array([0.37 * P, 0.19 * D])


def periodic_cell(delta):
    R = D + delta / 100
    xyz = []
    species = []
    for b in range(3):
        for l, s in enumerate(["Se", "In", "Se", "In", "Se"]):
            for c in range(3):
                x = (c + ((b - l) % 3) / 3) * P
                y = b * R + F[l] * D
                for z in [2.0, 6.0]:
                    xyz.append((x, y, z))
                    species.append(s)
    return Atoms(species, positions=xyz, cell=(3 * P, 3 * R, 8.0), pbc=True)


def unit_scan(delta):
    R = D + delta / 100
    atoms = periodic_cell(delta)
    pot = abtem.Potential(atoms, gpts=(180, 480), slice_thickness=4.0, device="cpu")
    pot = pot.build(lazy=False)
    probe = abtem.Probe(energy=200e3, semiangle_cutoff=22, device="cpu")
    probe.grid.match(pot)
    det = abtem.AnnularDetector(inner=55, outer=100)
    Y, X = np.indices((ny, nx))
    positions = np.c_[X.ravel() * P / nx, Y.ravel() * R / ny]
    # Check the combined translation by (P/3,R) using independent direct probes.
    ids = np.arange(0, len(positions), 257)
    scan = np.vstack((positions, positions[ids] + [P / 3, R]))
    out = []
    for j in range(0, len(scan), 24):
        z = abtem.CustomScan(scan[j : j + 24])
        val = probe.scan(pot, scan=z, detectors=det, max_batch=8, lazy=False)
        out.extend(np.asarray(val.array).ravel())
    v = np.array(out)
    assert np.isfinite(v).all() and (v > 0).all()
    err = np.max(abs(v[len(positions) :] - v[ids])) / v.max()
    print(delta, "direct translation check max relative to peak", err, flush=True)
    assert err < 0.01
    tile = v[: len(positions)].reshape(ny, nx)
    # Continuous shift of one third pitch corresponds to exactly 12 scan samples.
    cell = np.vstack([np.roll(tile, b * nx // 3, axis=1) for b in range(3)])
    return gaussian_filter(cell, (blur * ny / R, blur * nx / P), mode="wrap"), tile


def project(cell, delta):
    R = D + delta / 100
    iy, ix = np.indices((256, 256))
    xy = (np.stack([ix, iy], axis=-1) - origin) * px
    gx, gy = (xy @ u + offset[0]) * nx / P, (xy @ n + offset[1]) * ny / R
    im = map_coordinates(cell, [gy, gx], order=3, mode="grid-wrap")
    lo, hi = np.percentile(im, [1, 99])
    assert hi > lo and np.isfinite(im).all()
    return ((im - lo) / (hi - lo)).astype("f")


def columns(delta):
    R = D + delta / 100
    for b in range(-4, 5):
        for l in range(5):
            for c in range(-9, 10):
                x = (c + ((b - l) % 3) / 3) * P
                y = b * R + F[l] * D
                q = origin + ((x - offset[0]) * u + (y - offset[1]) * n) / px
                if np.all((q >= -0.5) & (q <= 255.5)):
                    yield b, l, c, q


def main():
    folder = w / "simulation" / "multislice"
    (folder / "images").mkdir(parents=True)
    with (
        (folder / "inputs.csv").open("x") as f,
        (folder / "labels.csv").open("x") as h,
        (folder / "atoms.csv").open("x") as g,
    ):
        inp, lab, atom = map(csv.writer, (f, h, g))
        inp.writerow(
            "image_id file pixel_A geometry_id phase change delta_pm replicate ux uy nx ny pitch_pm d12_pm d23_pm d34_pm d45_pm gap_pm seed noise_seed blur_A dose_proxy renderer".split()
        )
        lab.writerow("image_id x_px y_px site layer atom_id".split())
        atom.writerow("image_id block row col".split())
        for delta in [0, -5, 5]:
            cell, tile = unit_scan(delta)
            np.save(folder / f"tile_{delta}.npy", tile)
            im = project(cell, delta)
            iid = f"multi0000_gap_{delta}"
            name = f"images/{iid}.tif"
            Image.fromarray(im).save(folder / name)
            ds = np.diff(F) * D * 100
            ds[-1] += delta
            inp.writerow(
                [
                    iid,
                    name,
                    px,
                    "multi0000",
                    "beta",
                    "gap",
                    delta,
                    0,
                    *u,
                    *n,
                    P * 100,
                    *ds,
                    600000,
                    60000000,
                    blur,
                    0,
                    "idealized_multislice",
                ]
            )
            for b, l, c, q in columns(delta):
                lab.writerow([iid, *q, SITES[l], f"L{l + 1}", f"{b}.{l + 1}.{c}"])
                atom.writerow([iid, b, l + 1, c])
            print(
                iid,
                "elapsed",
                time.monotonic() - start,
                "cpu",
                time.process_time(),
                "RSS bytes",
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                flush=True,
            )
    print("PID", os.getpid(), "abTEM", abtem.__version__)


if __name__ == "__main__":
    main()
