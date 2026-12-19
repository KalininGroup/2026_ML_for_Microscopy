"""Freeze detector decisions and competing spatial rankings after both short exposures."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from common import DATA, PAPER, dump, read_json, require, sha, table
from field_replay import Dataset, Replay
from measure import key
from scale_map import CELLS, MapBank, digest_mask, map_name, restore
from scale_replay import verify_bank
from scale_slot_data import fold, price
from scale_trigger_inputs import BASE

OUTPUT = PAPER / "runs/scale-detectors"
SIDES = (256, 512)
Row = dict[str, Any]


def ranks(p: np.ndarray, k: int) -> np.ndarray:
    """Encode the top k of a vector as definite selections and cutoff ties."""
    require(p.ndim == 1 and 0 <= k <= len(p), "Invalid detector quota")
    if k in (0, len(p)):
        return np.full(p.shape, int(k > 0), dtype=np.uint8)
    threshold = np.partition(p, len(p) - k)[len(p) - k]
    return (p > threshold).astype(np.uint8) + 2 * (p == threshold).astype(np.uint8)


def choices(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Pack three fixed masks and two two-bit selectors per cell, without reference labels.

    Bits 0 to 2 are the BSE, SE and pooled hard labels. Bits 3 and 4 indicate
    a definite BSE ranking selection and a boundary tie. Bits 5 and 6 do the
    same for SE. Selectors operate separately inside each one-sided dispute.
    """
    require(
        p.ndim == 2
        and p.shape == q.shape
        and p.shape[0] == p.shape[1]
        and all(np.all((z >= 0) & (z <= 1)) for z in (p, q)),
        "Expected two equal probability grids",
    )
    b, s = p >= 0.5, q >= 0.5
    fused = p.astype(np.float64) + q >= 1
    require(np.array_equal(b[b == s], fused[b == s]), "Fusion changed an agreement")
    bits = b.astype(np.uint8) + 2 * s.astype(np.uint8) + 4 * fused.astype(np.uint8)
    for dispute in (b & ~s, s & ~b):
        k = int(np.count_nonzero(fused[dispute]))
        bits[dispute] |= ranks(p[dispute], k) << 3
        bits[dispute] |= ranks(q[dispute], k) << 5
    return bits


def _read(
    e: Row,
    bank: MapBank,
    starter: Dataset,
    images: np.ndarray | None,
    series: dict[int, list[np.ndarray]],
) -> list[Row]:
    """Record mask choices from the two short exposures on both grids.

    Args:
        e: Field metadata and available exposures.
        bank: Three-seed predictions for this specimen fold.
        starter: Loader for the challenge images.
        images: Image stack for the additional settings.
        series: Lists that collect decision maps by grid side.

    Returns:
        The index and acquisition charge for each prediction grid.

    Raises:
        ValueError: The detector order or dwell differs from the proposed comparison.
    """

    def get(roi: str, view: str) -> np.ndarray:
        """Load the requested short BSE or SE image of the same region."""
        require(roi == e["roi"] and view in ("bse_low", "se_low"), "Unexpected exposure")
        if e["standard"]:
            return np.asarray(starter.image(roi, view))
        if images is None:
            raise ValueError("Missing complete image library")
        return np.asarray(images[e["views"][view]["row"]])

    stream = Replay(e, get)
    frames = [stream.request(v).image for v in ("bse_low", "se_low")]
    require(
        stream.requested == ["bse_low", "se_low"]
        and abs(stream.cost / CELLS - float(price(e, "both"))) < 1e-12,
        "Invalid bill",
    )
    rows = []
    for side in SIDES:
        p, q = (bank.get(frame, side, side).probability for frame in frames)
        bits = choices(p, q)
        sources = [
            bank.index["entries"][map_name(key(frame), side, side, 0)]["sha256"]
            for frame in frames
        ]
        rows.append(
            {
                "case": e["identifier"],
                "fold": fold(e),
                "side": side,
                "position": len(series[side]),
                "cost_proxy": stream.cost,
                "bse_id": e["views"]["bse_low"]["file_id"],
                "se_id": e["views"]["se_low"]["file_id"],
                "bse_scores": sources[0],
                "se_scores": sources[1],
                **{
                    name + "_mask": digest_mask(restore((bits & (1 << i)) != 0))
                    for i, name in enumerate(("bse", "se", "both"))
                },
            }
        )
        series[side].append(bits)
    return rows


def run(out: Path, *, starter_only: bool) -> None:
    """Check paid exposures and write a compact seal independent of the tracings."""
    require(not out.exists(), "Expected fresh output and pinned test")

    episodes = read_json(DATA / "episodes.json")
    verify_bank(BASE, episodes, standard=True, crossed=False)
    images = None
    if not starter_only:
        verify_bank(BASE, episodes, standard=False, crossed=False)

        images = np.load(DATA / "images.npy", mmap_mode="r", allow_pickle=False)
    starter = Dataset(DATA / "starter")
    banks = {k: MapBank(BASE / k, k) for k in ("01", "02", "12")}
    series: dict[int, list[np.ndarray]] = {t: [] for t in SIDES}
    rows = [
        r
        for e in episodes
        if e["standard"] or not starter_only
        for r in _read(e, banks[fold(e)], starter, images, series)
    ]
    require(len(rows) == (24 if starter_only else 266), "Incomplete coverage")
    out.mkdir(parents=True)
    table(out / "index.csv", rows)
    np.savez_compressed(
        out / "decisions.npz", grid256=np.stack(series[256]), grid512=np.stack(series[512])
    )
    dump(
        out / "sealed.json",
        {
            "bank": sha(BASE / "complete.json"),
            "starter_only": starter_only,
            "count": len(rows),
            "index": sha(out / "index.csv"),
            "bits": sha(out / "decisions.npz"),
        },
    )
    print("Paired exposures sealed at both resolutions", len(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUTPUT)
    cli.add_argument("--starter-only", action="store_true")
    args = cli.parse_args()
    run(args.out, starter_only=args.starter_only)
