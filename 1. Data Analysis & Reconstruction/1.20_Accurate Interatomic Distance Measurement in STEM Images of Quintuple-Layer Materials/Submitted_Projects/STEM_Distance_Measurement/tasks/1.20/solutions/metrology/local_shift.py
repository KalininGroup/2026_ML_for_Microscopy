"""One changed gap in an otherwise periodic field. Synthetic counterexample only."""

import argparse
import hashlib
import subprocess
from pathlib import Path

import numpy as np
from exchange import coords, inputs, points, write
from geometry import distances, geometry, match
from PIL import Image
from predict import predict
from score import evaluate, interval
from synthetic.generate import PX, SITES, lattice, render


def generate(folder):
    (folder / "images").mkdir(parents=True)
    records, labels = [], []
    for seed in range(730000, 730012):
        xy, l, b, c, u, n, pitch, ds = lattice(np.random.default_rng(seed), "gap", 0)
        left = np.argmin(np.where(l == 4, np.linalg.norm(xy - 127.5, axis=1), np.inf))
        right = np.argmin(
            np.where(
                (b == b[left] + 1) & (l == 0),
                np.linalg.norm(xy - xy[left], axis=1),
                np.inf,
            )
        )
        assert np.all((xy[[left, right]] > 12) & (xy[[left, right]] < 243))
        ids = [f"{i}.{j + 1}.{k}" for i, j, k in zip(b, l, c, strict=True)]
        for condition in ("clean", "shared"):
            for delta in (0, -7, 7):
                p = xy.copy()
                p[left] -= delta * n / PX
                a, _, _ = render(p, l, seed * 100, condition == "clean")
                iid = f"local{seed}_{condition}_{delta}"
                name = f"images/{iid}.tif"
                Image.fromarray(a).save(folder / name)
                records.append(
                    [
                        iid,
                        name,
                        PX / 100,
                        seed,
                        "beta",
                        "gap",
                        delta,
                        condition,
                        ids[left],
                        ids[right],
                        *n,
                        ds[4],
                    ]
                )
                for j in np.flatnonzero(((p >= -0.5) & (p <= 255.5)).all(axis=1)):
                    labels.append([iid, *p[j], SITES[l[j]], f"L{l[j] + 1}", ids[j]])
    write(
        folder / "inputs.csv",
        "image_id file pixel_A geometry_id phase change delta_pm replicate left right nx ny gap",
        records,
    )
    write(folder / "labels.csv", "image_id x_px y_px site layer atom_id", labels)


def targeted(folder, methods, dest):
    labels = points(folder / "labels.csv")
    pred = {key: points(path) for key, path in methods.items()}
    zero, rows = {}, []
    for m in inputs(folder):
        iid = m["image_id"]
        key = m["replicate"], m["geometry_id"]
        delta = int(m["delta_pm"])
        group = labels[iid]
        ids = [r["atom_id"] for r in group]
        i, j = ids.index(m["left"]), ids.index(m["right"])
        g = coords(group)
        normal = np.array([m["nx"], m["ny"]], float)
        layer = np.array([int(r["layer"][1:]) for r in group])
        geom = geometry(g, layer, PX / 100, True)
        ix = np.flatnonzero((geom[0] == i) & (geom[1] == j) & (geom[2] == 2))
        assert len(ix) == 1
        truth = float(m["gap"]) + delta
        np.testing.assert_allclose(
            distances(g, geom, PX / 100)[ix], truth, atol=1e-8, rtol=0
        )
        obs = []
        for data in pred.values():
            q, _ = match(coords(data[iid]), g, PX / 100)
            obs.append((q[j] - q[i]) @ normal * PX)
        if not delta:
            zero[key] = (g, np.array(obs))
            continue
        base, ref = zero[key]
        diff = (g - base) * PX
        diff[i] += delta * normal
        np.testing.assert_allclose(diff, 0.0, atol=1e-9)
        response = np.asarray(obs) - ref
        for method, value in zip(methods, response, strict=True):
            rows.append(
                [
                    *key,
                    delta,
                    method,
                    value,
                    abs(value - delta),
                    np.isfinite(response).all(),
                ]
            )
    write(
        dest / "targeted.csv",
        "condition seed delta_pm method measured_pm abs_error_pm common",
        rows,
    )
    summary = []
    for condition in ("clean", "shared"):
        for method in methods:
            eligible = [r for r in rows if r[0] == condition and r[3] == method]
            assert len(eligible) == 24
            shared = [r for r in eligible if r[-1]]
            by_seed = {}
            for _, seed, d, _, measured, error, _ in shared:
                by_seed.setdefault(seed, []).append(error)
            blocks = {k: (sum(v), len(v)) for k, v in by_seed.items()}
            summary.append(
                [
                    condition,
                    method,
                    len(eligible),
                    sum(np.isfinite(r[4]) for r in eligible),
                    len(shared),
                    np.mean([np.sign(r[2]) * r[4] for r in shared]),
                    np.mean([r[5] for r in shared]),
                    *interval(blocks),
                ]
            )
    write(
        dest / "local.csv",
        "condition method eligible found common signed_recovery_pm response_mae_pm lo95 hi95",
        summary,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("atompy", type=Path)
    args = parser.parse_args()
    assert (
        hashlib.sha256(args.weights.read_bytes()).hexdigest()
        == "66b98b48caeae575c6bc472a9e7d972c32e4ccd4163c271d4fb5f347bbe7715c"
    )
    root = args.out.resolve()
    root.mkdir()
    folder = root / "simulation/local"
    generate(folder)
    atom = root / "atomap/local.csv"
    atom.parent.mkdir()
    subprocess.run(
        [
            args.atompy,
            Path(__file__).parent / "atomap_control/predict.py",
            folder / "inputs.csv",
            atom,
        ],
        check=True,
    )
    base = root / "unet/local/atomap"
    net = root / "unet/local/v0_37"
    predict(folder, base, cached=atom)
    predict(folder, net, weights=args.weights)
    predict(folder, net, cached=net / "centroid.csv")
    methods = {
        "Atomap": atom,
        "Atomap_local": base / "local.csv",
        "Atomap_fit": base / "adaptive.csv",
    }
    methods.update(
        {
            f"v0_37_{s}": net / f"{s}.csv"
            for s in ("peak", "centroid", "periodic", "local", "adaptive")
        }
    )
    dest = root / "results/local"
    evaluate(folder, inputs(folder), methods, dest)
    targeted(folder, methods, dest)
    print((dest / "local.csv").read_text())


if __name__ == "__main__":
    main()
