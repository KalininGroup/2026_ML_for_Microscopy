"""Read a scan and binary proposals only. All scoring and errors use the full ZYX grid."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile

from regions import Grid
from volumes.estimate import expand
from volumes.rank import evaluate


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def put(p, obj):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def write(p, rows):
    assert len(rows)
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(p.suffix + ".part")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


def run(args):
    if not 2 <= len(args.masks) <= 32:
        raise ValueError("Supply between 2 and 32 candidate masks")
    image = tifffile.imread(args.image).astype(np.float32, copy=False)
    if image.ndim != 3 or min(image.shape) < 2 or not np.isfinite(image).all():
        raise ValueError("Expected a finite 3D image")

    def pairs():
        for j, f in enumerate(args.masks, 1):
            m = tifffile.imread(f)
            if m.shape != image.shape or m.min() < 0 or not np.isfinite(m).all():
                raise ValueError(f"Invalid values or grid in {f.name}")
            if m.dtype.kind == "f":
                if m.max() > 1:
                    raise ValueError("Floating-point masks must be probabilities")
                binary = m >= 0.5
            else:
                binary = m > 0
            yield str(j), binary

    rows, arrays = evaluate(args.modality, args.image.stem, image, pairs())
    first = rows[0]
    chosen = first["candidate"]
    proposal = expand(arrays[chosen], image.shape)
    pred = expand(arrays["prediction"], image.shape)
    grid = Grid(args.modality, image.shape)
    counts = grid.bin(proposal != pred)
    regions = list(
        grid.queue(
            counts,
            dict(dataset=args.modality, case=args.image.stem, candidate=chosen),
            limit=1,
        )
    )
    if (
        sum(int(r["expected_errors"]) for r in regions)
        != first["pred_extra"] + first["pred_missing"]
    ):
        raise ArithmeticError("Inconsistent region counts")
    for row in rows:
        row.update(
            rank=row["joint_rank"],
            selected=int(row["joint_rank"] == 1),
            score=row["joint"],
        )
    write(args.out / "rankings.csv", rows)
    write(args.out / "regions.csv", regions)
    for name, m in [
        ("decision", pred),
        ("extra", proposal & ~pred),
        ("missing", ~proposal & pred),
    ]:
        tifffile.imwrite(
            args.out / (name + ".tif"),
            m.astype(np.uint8),
            photometric="minisblack",
            compression="deflate",
            metadata={"axes": "ZYX"},
        )
    put(
        args.out / "review.json",
        dict(
            selected=chosen,
            files=[p.name for p in args.masks],
            rule=first["rule"],
            fallback=first["rule"] == "base",
            experimental=True,
            grid_zyx=list(image.shape),
            block_zyx=grid.tile,
            code={
                p.name: sha(p)
                for p in (
                    Path(__file__),
                    Path(__file__).with_name("rank.py"),
                    Path(__file__).with_name("estimate.py"),
                )
            },
        ),
    )
    return int(chosen)
