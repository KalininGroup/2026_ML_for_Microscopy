"""Record the two-detector choices for all fixed, single-fit grid pairs without labels."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Any

import numpy as np
import scale_guard as guard
from common import DATA, PAPER, dump, read_csv, read_json, require, sha, table
from field_replay import Dataset, Replay
from scale_map import CELLS, SEEDS, MapBank, digest_mask, restore
from scale_replay import MAPS, verify_bank
from scale_slot_data import fold, price
from scale_votes import OUTPUT as VOTES

OUTPUT = PAPER / "runs/scale-readers"
SIDES = (256, 512)
READOUTS = ("bse", "both", "se")
PAIRS = tuple(itertools.product(SEEDS, repeat=2))
Row = dict[str, Any]
Counts = dict[tuple[int, int, str], int]


def trials() -> list[Row]:
    """Require the complete original ensemble experiment and the declared grid order."""
    require(SEEDS == [1701, 1702, 1703], "Unrecognised experiment")

    events = read_json(DATA / "episodes.json")
    require(len(events) == len({r["identifier"] for r in events}) == 133, "Unexpected cases")
    return list(events)


def packed(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Pack hard decisions separately for each seed in BSE, fusion and SE order."""
    require(
        p.shape == q.shape
        and p.ndim == 3
        and p.shape[0] == 3
        and p.shape[1] == p.shape[2]
        and p.shape[1] % 8 == 0
        and p.dtype == q.dtype == np.float32
        and all(np.all((v >= 0) & (v <= 1)) for v in (p, q)),
        "Invalid probability arrays",
    )
    both = (p.astype(np.float64) + q) >= 1.0
    return np.packbits(np.stack((p >= 0.5, both, q >= 0.5), axis=1).reshape(3, 3, -1), axis=2)


def expose(
    e: Row, bank: MapBank, frames: dict[int, np.ndarray] | np.ndarray
) -> dict[int, np.ndarray]:
    """Collect both detectors as paid alternatives, untouched by the later stopping rule."""

    def load(roi: str, view: str) -> np.ndarray:
        """Load a view only for the region selected by the replay."""
        require(roi == e["roi"] and view in ("bse_low", "se_low"), "Wrong view")
        return frames[e["views"][view]["row"]]

    require(bank.fold == fold(e), "Specimen overlap")
    stream = Replay(e, load)
    p, q = (stream.request(k).image for k in ("bse_low", "se_low"))
    require(abs(stream.cost / CELLS - float(price(e, "both"))) < 1e-10, "Wrong charge")
    return {n: packed(bank.get(p, n, n).fitted, bank.get(q, n, n).fitted) for n in SIDES}


def decode(e: Row, votes: Row, arrays: dict[int, np.ndarray]) -> tuple[Counts, list[Row]]:
    """Check all six low-BSE areas against the previously deposited trial-level votes."""
    require(e["identifier"] == votes["case"] and fold(e) == votes["fold"], "Mismatched voter")
    counts: Counts = {}
    records = []
    for n, raw in arrays.items():
        require(
            n in SIDES and raw.dtype == np.uint8 and raw.shape == (3, 3, n * n // 8), "Grid drift"
        )
        for (i, k), (j, reader) in itertools.product(enumerate(SEEDS), enumerate(READOUTS)):
            grid = np.unpackbits(raw[i, j]).reshape(n, n).view(np.bool_)
            out = restore(grid)
            value = int(out.sum())
            if reader == "bse":
                require(int(votes[f"g{n}_{k}"]) == value, "Different initial estimate")
            counts[n, k, reader] = value
            records.append(
                {
                    "case": e["identifier"],
                    "fold": fold(e),
                    "side": n,
                    "seed": k,
                    "report": reader,
                    "mask": digest_mask(out),
                    "pixels": value,
                }
            )
    require(len(counts) == 18, "Missing detector")
    return counts, records


def actions(e: Row, counts: Counts) -> list[Row]:
    """Only provide the terminal alternative when this pair has requested both images."""
    rows = []
    for a, b in PAIRS:

        def measurement(key: str, i: int = a, j: int = b) -> tuple[int, int]:
            """Read the two area counts for a detector strategy."""
            return counts[256, i, key], counts[512, j, key]

        for report, rule in itertools.product(("se", "both"), guard.POLICIES):
            r = guard.play(e, "compact", report, rule, measurement)
            rows.append({"seed256": a, "seed512": b, **r})
    return rows


def replay(events: list[Row], root: Path) -> tuple[list[Row], list[Row]]:
    """Redraw every single-pair order using the frozen bits and paid-image ledger."""
    votes = {r["case"]: r for r in read_csv(VOTES / "index.csv")}
    require(len(votes) == 133, "Missing voter")
    with np.load(root / "masks.npz", allow_pickle=False) as data:
        grids = {n: data[f"g{n}"] for n in SIDES}
    require(all(x.shape[0] == len(events) for x in grids.values()), "Missing grid cases")
    reports = []
    orders = []
    for i, e in enumerate(events):
        values, rows = decode(e, votes[e["identifier"]], {n: v[i] for n, v in grids.items()})
        reports.extend(rows)
        orders.extend(actions(e, values))
    require(
        len(reports) == 18 * len(events) and len(orders) == 72 * len(events), "Observation loss"
    )
    return reports, orders


def run(out: Path, *, starter_only: bool = False) -> None:
    """Freeze fitted detector votes, terminal choices and stopping actions before scoring."""
    require(not out.exists(), "Choose a fresh deposit")
    frames: dict[int, np.ndarray] | np.ndarray
    series = trials()
    for flag in (True,) if starter_only else (True, False):
        verify_bank(MAPS, series, standard=flag, crossed=False)
    if starter_only:
        src = Dataset(DATA / "starter")
        frames = {
            e["views"][v]["row"]: src.image(e["roi"], v)
            for e in series
            if e["standard"]
            for v in ("bse_low", "se_low")
        }
        series = [e for e in series if e["standard"]]
    else:
        source = DATA / "images.npy"

        frames = np.load(source, mmap_mode="r", allow_pickle=False)
    banks = {k: MapBank(MAPS / k, k) for k in ("01", "02", "12")}
    all_bits = [expose(e, banks[fold(e)], frames) for e in series]
    out.mkdir(parents=True)
    np.savez_compressed(
        out / "masks.npz",
        g256=np.stack([b[256] for b in all_bits]),
        g512=np.stack([b[512] for b in all_bits]),
    )
    observations, orders = replay(series, out)
    table(out / "readings.csv", observations)
    table(out / "actions.csv", orders)
    dump(
        out / "sealed.json",
        {
            "starter_only": starter_only,
            "bank": sha(MAPS / "complete.json"),
            "outputs": {f: sha(out / f) for f in ("masks.npz", "readings.csv", "actions.csv")},
        },
    )
    print(len(observations), "readings and", len(orders), "paid decisions")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUTPUT)
    cli.add_argument("--starter-only", action="store_true")
    args = cli.parse_args()
    run(args.out, starter_only=args.starter_only)
