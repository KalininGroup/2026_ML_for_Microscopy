"""Assign an exact binary mask to an unchanged two-grid SEM report."""

from __future__ import annotations

import argparse
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from common import DATA, PAPER, dump, read_json, require, sha, table
from field_replay import Dataset, Replay
from scale_map import CELLS, MapBank, area_mask, digest_mask, interpolate, restore
from scale_replay import MAPS, _loader, verify_bank
from scale_slot_data import fold
from scale_stop import decide

Row = dict[str, Any]

OUTPUT = PAPER / "runs/scale-centre"


VARIANTS = ("a", "b", "centre", "pooled", "global", "rank256", "rank512", "native512")
PACK = (*VARIANTS, "ties")


def best_half(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Take a deterministically ranked half and flag only ties split by this choice."""
    require(
        values.ndim == 1 and values.size % 2 == 0 and np.isfinite(values).all(),
        "Expected an even number of finite scores",
    )
    if not values.size:
        return np.zeros(0, bool), np.zeros(0, bool)
    k = values.size // 2
    border = np.partition(values, k)[k]
    chosen = values > border
    tied = values == border
    chosen[np.flatnonzero(tied)[: k - int(chosen.sum())]] = True
    require(int(chosen.sum()) == k, "Directional quota mismatch")
    return chosen, tied if (tied & ~chosen).any() else np.zeros(values.shape, bool)


def split(a: np.ndarray, b: np.ndarray, score: np.ndarray) -> dict[str, np.ndarray]:
    """Preserve hard agreements and take half from each direction of disagreement.

    Args:
        a: First Boolean mask on the reference support.
        b: Second mask with an even number of pixels in each directional difference.
        score: Equal-weight mean of the interpolated probabilities.

    Returns:
        The equal-distance centre, the pooled half-selection and split cutoff ties.
    """
    require(
        a.dtype == b.dtype == bool
        and a.ndim == 2
        and a.shape == b.shape == score.shape
        and np.isfinite(score).all(),
        "Unexpected centre geometry or score",
    )
    centre = a & b
    pooled = centre.copy()
    ties = np.zeros_like(centre)
    for region in (a & ~b, b & ~a):
        centre[region], ties[region] = best_half(score[region])
    pooled[a ^ b] = best_half(score[a ^ b])[0]
    return {"centre": centre, "pooled": pooled, "ties": ties}


def construct(p: np.ndarray, q: np.ndarray) -> dict[str, np.ndarray]:
    """Produce all fixed readouts from co-registered coarse and fine probabilities."""
    require(
        p.ndim == 2
        and q.shape == (2 * p.shape[0], 2 * p.shape[0])
        and p.shape[0] == p.shape[1]
        and all(np.all((v >= 0) & (v <= 1)) for v in (p, q)),
        "Expected aligned, nested probability grids",
    )
    side = q.shape[0] * 2
    a, b = restore(p >= 0.5, side), restore(q >= 0.5, side)
    ka, kb = interpolate(p, side), interpolate(q, side)
    mean = (ka + kb) / 2
    fraction = (int(a.sum()) + int(b.sum())) / (2 * a.size)
    return {
        "a": a,
        "b": b,
        **split(a, b, mean),
        "global": area_mask(mean, fraction),
        "rank256": area_mask(ka, fraction),
        "rank512": area_mask(kb, fraction),
        "native512": area_mask(kb, float(b.mean())),
    }


def attach(
    stream: Replay, bank: MapBank, rule: str = "conflict"
) -> tuple[Row, dict[str, np.ndarray]]:
    """Run the original scalar policy, then localise it using only previously paid images.

    The centre mask of a rejected report is retained only for forced reporting checks.
    """
    action = decide(stream, bank, rule)
    frames = [stream.request(v).image for v in action["requested"]]
    require(
        stream.requested == action["requested"] and stream.cost == action["cost_proxy"],
        "Mask attachment changed the bill",
    )

    def surface(n: int) -> np.ndarray:
        """Average the three fitted probability maps for the requested image and grid."""
        scores = [bank.get(im, n, n).probability for im in frames]
        return np.mean(scores, axis=0, dtype=np.float64)

    masks = construct(surface(256), surface(512))
    require(
        all(float(masks[k].mean()) == action["after"][k] for k in ("a", "b"))
        and float(masks["centre"].mean()) == action["prediction_fraction"],
        "Mask attachment changed a measurement",
    )
    return action, masks


def archived(*, starter_only: bool) -> dict[tuple[str, str], Row]:
    """Return original paid actions, including the two unconditional alternatives."""
    source = {}
    for cohort in ("starter", "stress"):
        if starter_only and cohort == "stress":
            continue
        path = PAPER / "runs/scale-v1" / f"actions-{cohort}" / "reports.json"
        for r in read_json(path):
            k = r["case"], r["policy"]
            require(k not in source, "Duplicate action")
            source[k] = r
    return source


def encode(masks: dict[str, np.ndarray]) -> bytes:
    """Pack Boolean layers in fixed order with a deterministic byte representation."""
    return zlib.compress(b"".join(np.packbits(masks[k]).tobytes() for k in PACK), level=3)


def decode(payload: bytes) -> dict[str, np.ndarray]:
    """Read only the declared Boolean layers, never serialised Python objects."""
    reader = zlib.decompressobj()
    raw = reader.decompress(payload, CELLS * len(PACK) // 8 + 1)
    require(
        reader.eof and not reader.unused_data and len(raw) * 8 == CELLS * len(PACK),
        "Unexpected centre payload",
    )
    return dict(
        zip(
            PACK,
            np.unpackbits(np.frombuffer(raw, np.uint8)).reshape(-1, 1024, 1024).astype(bool),
            strict=True,
        )
    )


def _deposit(
    e: Row,
    bank: MapBank,
    ds: Dataset,
    frames: np.ndarray | None,
    records: dict[tuple[str, str], Row],
    out: Path,
) -> list[Row]:
    """Save both available readings and check which one the policy chose.

    Args:
        e: Acquisition and detector menu for one field.
        bank: Predictions for the held-out specimen.
        ds: Starter image loader.
        frames: Image stack for the additional acquisition settings.
        records: Decisions indexed by case and policy.
        out: Destination for the candidate masks.

    Returns:
        The one-view and two-view mask records, including which path was used.

    Raises:
        ValueError: A decision, fold or request differs from the original replay.
    """
    loader = ds.image if e["standard"] else _loader([e], frames)
    case = e["identifier"]
    # Execute the metered online decision first. Only the unused comparator is then needed.
    first, ms = attach(Replay(e, loader), bank)
    base = "both" if first["purchase"] else "first"
    saved = records[case, "conflict"]
    require(all(v == saved[k] for k, v in first.items()), "Changed online outcome")
    result = []
    for policy in ("first", "both"):
        known = records[case, policy]
        if policy == base:
            action, masks = first, ms
        else:
            action, masks = attach(Replay(e, loader), bank, policy)
        require(
            all(v == known[k] for k, v in action.items() if k != "policy")
            and known["fold"] == fold(e)
            and known["image_ids"] == [e["views"][v]["file_id"] for v in known["requested"]],
            "Invalid fixed comparator",
        )
        file_name = f"{int(e['views']['bse_low']['file_id'])}-{policy}.bin"
        path = out / "masks" / file_name
        with path.open("xb") as stream:
            stream.write(encode(masks))
        result.append(
            {
                "case": case,
                "path": policy,
                "online": int(policy == base),
                "file": file_name,
                "sha256": sha(path),
                "digest": digest_mask(masks["centre"]),
            }
        )
    return result


def run(out: Path, *, starter_only: bool) -> None:
    """Seal both readouts before opening any reference masks."""
    require(not out.exists(), "Expected fresh output and pinned study")

    episodes = read_json(DATA / "episodes.json")
    verify_bank(MAPS, episodes, standard=True, crossed=False)
    images = None
    if not starter_only:
        verify_bank(MAPS, episodes, standard=False, crossed=False)

        images = np.load(DATA / "images.npy", mmap_mode="r", allow_pickle=False)
    ds = Dataset(DATA / "starter")
    records = archived(starter_only=starter_only)
    banks = {k: MapBank(MAPS / k, k) for k in ("01", "02", "12")}
    (out / "masks").mkdir(parents=True)
    rows = [
        r
        for e in episodes
        if e["standard"] or not starter_only
        for r in _deposit(e, banks[fold(e)], ds, images, records, out)
    ]
    require(len(rows) == (24 if starter_only else 266), "Incomplete deposit")
    table(out / "index.csv", rows)
    dump(
        out / "sealed.json",
        {"count": len(rows), "starter_only": starter_only, "index": sha(out / "index.csv")},
    )
    print("Sealed centre masks", len(rows), "including", len(rows) // 2, "online decisions")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUTPUT)
    cli.add_argument("--starter-only", action="store_true")
    args = cli.parse_args()
    run(args.out, starter_only=args.starter_only)
