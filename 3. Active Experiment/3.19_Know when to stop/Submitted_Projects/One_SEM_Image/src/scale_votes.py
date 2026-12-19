"""Freeze six-vote BSE agreements and tied first-frame rankings before scoring."""

from __future__ import annotations

import argparse
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from common import DATA, PAPER, dump, read_json, require, sha, table
from field_replay import Replay
from scale_centre import OUTPUT as CENTRES
from scale_centre import split
from scale_detector import ranks
from scale_guard import CONTROL
from scale_map import CELLS, SEEDS, MapBank, Surface, interpolate, restore
from scale_replay import MAPS, verify_bank
from scale_slot_data import fold, price

OUTPUT = PAPER / "runs/scale-votes"
SIDES = (256, 512)
NAMES = tuple(f"g{n}_{i}" for n in SIDES for i in SEEDS)
SCORES = (*NAMES, "mean256", "mean512", "mean", "max", "min")
PAID = ("both", "se")
HARD = (*NAMES, "low256", "low512", *PAID)
LAYERS = len(HARD) + len(PAID) * len(SCORES) * 2
Row = dict[str, Any]


def pooled(a: np.ndarray, b: np.ndarray, *, side: int = 1024) -> np.ndarray:
    """Place the exact two-grid midpoint by pooled rank, preserving all agreements."""
    x, y = restore(a >= 0.5, side), restore(b >= 0.5, side)
    scores = (interpolate(a, side) + interpolate(b, side)) * 0.5
    mask = split(x, y, scores)["pooled"]
    require(2 * int(mask.sum()) == int(x.sum()) + int(y.sum()), "Unequal midpoint areas")
    return mask


def alternatives(hard: dict[str, np.ndarray], scores: dict[str, np.ndarray]) -> np.ndarray:
    """Write all trace-free, equal-quota masks for two paid reports.

    Args:
        hard: Six replicated BSE maps, the two hard ensemble reports and paid placements.
        scores: Real-valued first-image maps for the competing rankings.

    Returns:
        For each paid option, score and pixel, 1 means strictly above the addition
        cutoff or below the removal cutoff. 2 identifies every pixel tied there.
        Pools are disjoint so the same array stores the two choices.
    """
    base = hard[NAMES[0]]
    out = np.zeros((len(PAID), len(SCORES), *base.shape), np.uint8)
    require(
        set(HARD) == hard.keys()
        and set(SCORES) == scores.keys()
        and all(a.dtype == bool and a.shape == base.shape for a in hard.values())
        and all(a.shape == base.shape and np.isfinite(a).all() for a in scores.values()),
        "Invalid score family",
    )
    votes = np.sum([hard[n] for n in NAMES], axis=0, dtype=np.uint8)
    for count in (0, len(NAMES)):
        region = votes == count
        quotas = [int((hard[k][region] != bool(count)).sum()) for k in PAID]
        for j, name in enumerate(SCORES):
            values = scores[name][region]
            if count:
                values = -values
            for i, k in enumerate(quotas):
                out[i, j, region] = ranks(values, k)
    return out


def encode(hard: dict[str, np.ndarray], options: np.ndarray) -> bytes:
    """Use a fixed-length, two-bit encoding followed by lossless compression."""
    header = np.packbits(np.stack([hard[k] for k in HARD])).tobytes()
    strict = np.packbits(options == 1).tobytes()
    ties = np.packbits(options == 2).tobytes()
    return zlib.compress(header + strict + ties, level=3)


def decode(payload: bytes) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Recover a full set of frozen choices without loading serialised objects."""
    reader = zlib.decompressobj()
    raw = reader.decompress(payload, LAYERS * CELLS // 8 + 1)
    require(
        len(raw) * 8 == LAYERS * CELLS and reader.eof and not reader.unused_data, "Bad vote packet"
    )
    bits = np.unpackbits(np.frombuffer(raw, np.uint8)).reshape(LAYERS, 1024, 1024)
    header = dict(zip(HARD, bits[: len(HARD)].view(bool), strict=True))
    strict, ties = bits[len(HARD) :].reshape(2, len(PAID), len(SCORES), 1024, 1024)
    require(not (strict & ties).any(), "A score cannot be both strict and tied")
    return header, strict + 2 * ties


def _evidence(
    bse: list[Surface], se: list[Surface]
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Construct two paid masks and eleven ranking surfaces from the paid probabilities."""
    single = [p for grid in bse for p in grid.fitted]
    hard = {k: restore(v >= 0.5) for k, v in zip(NAMES, single, strict=True)}
    scores = {k: interpolate(v) for k, v in zip(NAMES, single, strict=True)}
    both = []
    for n, r, t in zip(SIDES, bse, se, strict=True):
        hard[f"low{n}"] = restore(r.probability >= 0.5)
        scores[f"mean{n}"] = interpolate(r.probability)
        both.append((r.probability.astype(np.float64) + t.probability) * 0.5)
    scores["mean"] = (scores["mean256"] + scores["mean512"]) * 0.5
    scores["max"] = np.maximum.reduce([scores[k] for k in NAMES])
    scores["min"] = np.minimum.reduce([scores[k] for k in NAMES])
    hard["both"] = pooled(both[0], both[1])
    hard["se"] = pooled(se[0].probability, se[1].probability)
    return hard, scores


def _case(e: Row, bank: MapBank, images: np.ndarray, out: Path) -> Row:
    """Charge both short frames for each counterfactual, independently of the warning."""

    def load(roi: str, view: str) -> np.ndarray:
        """Expose only the chosen detector on this field."""
        require(roi == e["roi"] and view in ("bse_low", "se_low"), "Different trial")
        return images[e["views"][view]["row"]]

    stream = Replay(e, load)
    p, q = (stream.request(k).image for k in ("bse_low", "se_low"))
    require(abs(stream.cost / CELLS - float(price(e, "both"))) < 1e-10, "Wrong paired cost")
    hard, scores = _evidence(
        [bank.get(p, n, n) for n in SIDES], [bank.get(q, n, n) for n in SIDES]
    )
    bits = alternatives(hard, scores)
    file = out / "votes" / f"{e['views']['bse_low']['file_id']}.bin"
    with file.open("xb") as f:
        f.write(encode(hard, bits))
    return {
        "case": e["identifier"],
        "fold": fold(e),
        "file": file.name,
        "sha256": sha(file),
        "dwell": stream.cost / CELLS,
        **{k: int(a.sum()) for k, a in hard.items()},
    }


def run(out: Path) -> None:
    """Create the complete offline decision deposit without opening a reference."""
    require(not out.exists(), "Use pinned inputs and a fresh destination")

    series = read_json(DATA / "episodes.json")

    for mode in (True, False):
        verify_bank(MAPS, series, standard=mode, crossed=False)
    images = np.load(DATA / "images.npy", mmap_mode="r", allow_pickle=False)
    banks = {k: MapBank(MAPS / k, k) for k in ("01", "02", "12")}
    (out / "votes").mkdir(parents=True)
    records = []
    for e in series:
        records.append(_case(e, banks[fold(e)], images, out))
        if len(records) % 20 == 0:
            print("Deposited", len(records), "of", len(series), flush=True)
    require(len(records) == len({r["file"] for r in records}) == 133, "Missing reports")
    table(out / "index.csv", records)
    dump(
        out / "sealed.json",
        {
            "index": sha(out / "index.csv"),
            "bank": sha(MAPS / "complete.json"),
            "guard": sha(CONTROL / "sealed.json"),
            "centres": sha(CENTRES / "sealed.json"),
            "count": len(records),
            "rankings": list(SCORES),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUTPUT)
    run(cli.parse_args().out)
