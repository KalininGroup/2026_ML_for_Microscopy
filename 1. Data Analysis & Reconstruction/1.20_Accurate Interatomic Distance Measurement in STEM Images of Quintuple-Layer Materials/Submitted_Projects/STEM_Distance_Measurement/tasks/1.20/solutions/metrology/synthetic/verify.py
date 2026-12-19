import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def inspect(root):
    read = lambda file: list(csv.DictReader((root / file).open()))
    groups = defaultdict(dict)
    atoms = defaultdict(list)
    labels, ids = read("labels.csv"), read("atoms.csv")
    assert len(labels) == len(ids)
    for a, b in zip(labels, ids):
        assert a["image_id"] == b["image_id"]
        t = tuple(int(b[k]) for k in ["block", "row", "col"])
        if "atom_id" in a:
            assert a["atom_id"] == ".".join(map(str, t))
        assert (
            a["layer"] == f"L{t[1]}"
            and a["site"] == ["", "Se_outer", "In", "Se_center", "In", "Se_outer"][t[1]]
        )
        atoms[a["image_id"]].append((*t, float(a["x_px"]), float(a["y_px"])))
    seen = set()
    rows = read("inputs.csv")
    for r in rows:
        i = r["image_id"]
        assert i not in seen and float(r["pixel_A"]) == 0.099172
        seen.add(i)
        a = np.asarray(Image.open(root / r["file"]))
        assert (
            a.shape == (256, 256)
            and a.dtype == np.float32
            and np.isfinite(a).all()
            and a.std() > 0.01
        )
        L = np.array(atoms[i])
        assert len(L) > 40 and (L[:, 3:] >= -0.5).all() and (L[:, 3:] <= 255.5).all()
        if r["change"] in ["random", "disorder"]:
            continue
        u, n = np.array([r[k] for k in ["ux", "uy", "nx", "ny"]], float).reshape(2, 2)
        assert np.allclose(np.array([u, n]) @ np.array([u, n]).T, np.eye(2))
        b, l, c, x, y = L.T
        yproj = L[:, 3:] @ n * 9.9172
        xproj = L[:, 3:] @ u * 9.9172
        med = []
        for j in range(1, 6):
            z = []
            for block in np.unique(b):
                p = (b == block) & (l == j)
                q = (b == block + (j == 5)) & (l == j % 5 + 1)
                if p.any() and q.any():
                    z.append(yproj[q].mean() - yproj[p].mean())
            assert z and np.ptp(z) < 1e-8
            med.append(np.mean(z))
        assert np.ptp(xproj - (c + ((b - l + 1) % 3) / 3) * float(r["pitch_pm"])) < 1e-8
        k = (r["geometry_id"], r["change"], r["replicate"])
        delta = int(r["delta_pm"])
        assert delta not in groups[k]
        groups[k][delta] = (
            np.array(med + [float(r["pitch_pm"])]),
            r["noise_seed"],
            hashlib.sha256(a).digest(),
        )
    assert seen == set(atoms) and len(list((root / "images").glob("*.tif"))) == len(
        rows
    )
    worst = 0
    for (_, change, _), v in groups.items():
        assert sorted(v) == [-20, -10, -5, -2, -1, 0, 1, 2, 5, 10, 20]
        assert len(set(m[2] for m in v.values())) == 11
        for d, (dist, noise, _) in v.items():
            assert noise == v[0][1]
            err = (
                dist
                - v[0][0]
                - d * (np.array(["within"] * 4 + ["gap", "inplane"]) == change)
            )
            worst = max(worst, np.max(abs(err)))
    print(
        root,
        len(rows),
        "images",
        len(labels),
        "columns",
        len(groups),
        "sign groups",
        worst,
        "pm maximum spacing residual",
    )
    assert worst < 1e-8
    return (
        seen,
        {r["geometry_id"] for r in rows},
        {r["seed"] for r in rows},
        {r["noise_seed"] for r in rows},
    )


if __name__ == "__main__":
    totals = [set() for _ in range(4)]
    for name in sys.argv[1:]:
        for old, new in zip(totals, inspect(Path(name))):
            assert not (old & new)
            old.update(new)
