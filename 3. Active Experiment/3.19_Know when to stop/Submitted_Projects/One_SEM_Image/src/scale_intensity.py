"""Freeze a stricter control on the locations of changes to unanimous BSE decisions."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import scale_votes as v
from common import PAPER, dump, read_csv, require, sha, table
from scale_detector import ranks
from scipy.ndimage import correlate1d

OUTPUT = PAPER / "runs/scale-intensity"
FRAMES = PAPER / "study/scale-direct/inputs/frames"

BASE = ("raw", "box5", "local5", "box9", "local9")
NAMES = tuple(f"{k}_{order}" for k in BASE for order in ["high", "low"])
DIRECTIONS = ("addition", "removal")
Row = dict[str, Any]


def features(image: np.ndarray) -> dict[str, np.ndarray]:
    """Compute integer intensity and contrast scores with replicated edges.

    Scaling by the fixed window area preserves both the order and ties.
    """
    require(image.ndim == 2 and image.dtype == np.uint8, "Invalid BSE frame")
    raw = image.astype(np.int32)
    result = {"raw": raw}
    for size in (5, 9):
        kernel = np.ones(size, dtype=np.int32)
        total = correlate1d(raw, kernel, axis=0, mode="nearest")
        total = correlate1d(total, kernel, axis=1, mode="nearest")
        result[f"box{size}"] = total
        result[f"local{size}"] = size**2 * raw - total
    return result


def requested() -> list[Row]:
    """Keep the original conditional purchases before any labels are loaded."""
    index = read_csv(v.CONTROL / "actions.csv")
    chosen = [
        r
        for r in index
        if r["purchased"] == "1"
        and (r["terminal"], r["rule"]) in {("both", "conflict"), ("se", "extended")}
    ]
    require(len(chosen) == 34 and len({r["case"] for r in chosen}) == 19, "Different requests")
    return chosen


def images(rows: list[Row], out: Path) -> None:
    """Copy the nineteen original short BSE images, omitting every tracing and SE image."""
    target = out / "frames.npz"
    ids = sorted({r["ids"].split(";")[0] for r in rows})
    data = {k: np.load(FRAMES / f"{k}.npy", allow_pickle=False) for k in ids}
    require(
        len(data) == 19 and all(x.shape == (1024, 1024) for x in data.values()), "Missing frames"
    )
    np.savez_compressed(target, **data)


def load_votes() -> dict[str, Row]:
    """Validate the provenance of the six first-frame hard predictions per case."""
    return {r["case"]: r for r in read_csv(v.OUTPUT / "index.csv")}


def choices(
    hard: dict[str, np.ndarray], report: str, image: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Freeze all first-image alternatives at the original signed quotas on unanimous pixels.

    Args:
        hard: Full-resolution BSE votes and the fixed masks produced with a second view.
        report: Original fusion or SE-only readout.
        image: The initial short BSE crop.

    Returns:
        For each direction, the eligible set, locations selected there and the ten rankings.
    """
    votes = np.sum([hard[n] for n in v.NAMES], axis=0, dtype=np.uint8)
    values = features(image)
    answer = {}
    for direction, n in zip(DIRECTIONS, (0, len(v.NAMES)), strict=True):
        region = votes == n
        flip = hard[report][region] != bool(n)
        k = int(flip.sum())
        codes = np.stack(
            [ranks(sign * values[name][region], k) for name in BASE for sign in (1, -1)]
        )
        answer[direction] = region, flip, codes
    return answer


def membership(
    index: Row, order: Row, images: Any
) -> tuple[list[Row], dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Hash the eligible sets, paid edits and every tied ranking before scoring."""
    target = v.OUTPUT / "votes" / index["file"]
    frame = order["ids"].split(";")[0]
    require(target.name == frame + ".bin", "Changed first observation")

    hard, _ = v.decode(target.read_bytes())
    image = images[frame]
    options = choices(hard, order["terminal"], image)
    rows = []
    for direction, (region, flip, code) in options.items():
        rows.append(
            {
                "case": order["case"],
                "terminal": order["terminal"],
                "direction": direction,
                "id": frame,
                "image": hashlib.sha256(image.tobytes()).hexdigest(),
                "region": hashlib.sha256(region.tobytes()).hexdigest(),
                "size": int(region.sum()),
                "quota": int(flip.sum()),
                "flip": hashlib.sha256(flip.tobytes()).hexdigest(),
                **{
                    k: hashlib.sha256(a.tobytes()).hexdigest()
                    for k, a in zip(NAMES, code, strict=True)
                },
            }
        )
    return rows, options


def run(out: Path) -> None:
    """Bind the no-tracing decisions to the first-image pixels by digest."""
    require(not out.exists(), "Expected new intensity directory")
    support = load_votes()
    actions = requested()
    out.mkdir(parents=True)
    images(actions, out)
    rows = []
    with np.load(out / "frames.npz", allow_pickle=False) as data:
        for record in actions:
            packed, _ = membership(support[record["case"]], record, data)
            rows.extend(packed)
    table(out / "membership.csv", rows)
    dump(
        out / "sealed.json",
        {
            "membership": sha(out / "membership.csv"),
            "frames": sha(out / "frames.npz"),
            "votes": sha(v.OUTPUT / "sealed.json"),
        },
    )
    print(
        "Signed", len(rows) * len(NAMES), "BSE intensity controls over", len(actions), "requests"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUTPUT)
    run(cli.parse_args().out)
