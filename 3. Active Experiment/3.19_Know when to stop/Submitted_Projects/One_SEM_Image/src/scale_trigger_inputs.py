"""Compute competing signals from the first paid BSE frame, without opening the tracings."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from common import DATA, PAPER, dump, read_json, require, sha, table
from field_replay import Dataset, Replay
from measure import key
from scale_map import CELLS, MapBank, Surface, map_name
from scale_replay import verify_bank
from scale_slot_data import fold

BASE = PAPER / "runs/scale-v1/maps"
OUTPUT = PAPER / "study/scale-trigger/signals"
Row = dict[str, Any]


def signals(surfaces: dict[int, Surface]) -> Row:
    """Compare four readings of instability on the identical frame.

    Returns the two ensemble percentages, all seed percentages, the ambiguity
    means and the panel scores. Surface probabilities remain unmodified.
    """
    require(set(surfaces) == {256, 512}, "Missing reader")
    out: Row = {}
    for side in (256, 512):
        view = surfaces[side]
        p = view.probability
        require(
            p.shape == (side, side)
            and view.fitted.shape == (3, side, side)
            and np.array_equal(p, view.fitted.mean(axis=0, dtype=np.float64).astype(np.float32)),
            "Unrecognised ensemble",
        )
        single = (view.fitted >= 0.5).mean(axis=(1, 2), dtype=np.float64) * 100
        out[f"area{side}"] = 100 * float((p >= 0.5).mean())
        for i, v in enumerate(single):
            out[f"seed{side}_{i}"] = float(v)
        q = p.astype(np.float64)
        out[f"ambiguity{side}"] = float(np.minimum(q, 1 - q).mean())
        out[f"range{side}"] = float(np.ptp(single))
    out["D"] = abs(out["area256"] - out["area512"])
    out["S"] = max(out["range256"], out["range512"])
    out["Q"] = abs((out["area256"] + out["area512"]) / 2 - 50)
    out["P"] = (out["ambiguity256"] + out["ambiguity512"]) / 2
    return out


def _case(e: Row, bank: MapBank, starter: Dataset, images: np.ndarray | None) -> Row:
    """Measure the warning signals from one paid short BSE image.

    Args:
        e: Acquisition menu for the selected case.
        bank: Predictions from its specimen fold.
        starter: Loader for the challenge images.
        images: Registered images at additional acquisition settings.

    Returns:
        Two-grid warning signals and the identifiers of the paid image and predictions.

    Raises:
        ValueError: The procedure requests another region or an additional exposure.
    """

    def get(roi: str, view: str) -> np.ndarray:
        """Reject any request for a different region or detector."""
        require(roi == e["roi"] and view == "bse_low", "Unexpected additional view")
        if e["standard"]:
            return np.asarray(starter.image(roi, view))
        if images is None:
            raise ValueError("Full source images missing")
        return np.asarray(images[e["views"][view]["row"]])

    stream = Replay(e, get)
    frame = stream.request("bse_low").image
    sig = signals({t: bank.get(frame, t, t) for t in (256, 512)})
    require(stream.requested == ["bse_low"], "Unpaid frame")
    image_id = key(frame)
    return {
        "case": e["identifier"],
        "fold": fold(e),
        "crop": image_id,
        "grid256": bank.index["entries"][map_name(image_id, 256, 256, 0)]["sha256"],
        "grid512": bank.index["entries"][map_name(image_id, 512, 512, 0)]["sha256"],
        "initial_us": stream.cost / CELLS,
        **sig,
    }


def run(out: Path, *, starter_only: bool) -> None:
    """Rebuild the competing scores and seal the first-image signals with provenance."""
    require(not out.exists(), "Expected fresh output and original design")

    episodes = read_json(DATA / "episodes.json")
    verify_bank(BASE, episodes, standard=True, crossed=False)
    images = None
    if not starter_only:
        verify_bank(BASE, episodes, standard=False, crossed=False)

        images = np.load(DATA / "images.npy", mmap_mode="r", allow_pickle=False)
    starter = Dataset(DATA / "starter")
    banks = {k: MapBank(BASE / k, k) for k in ("01", "02", "12")}
    rows = [
        _case(e, banks[fold(e)], starter, images)
        for e in episodes
        if e["standard"] or not starter_only
    ]
    require(len(rows) == (12 if starter_only else 133), "Population drift")
    out.mkdir(parents=True)
    table(out / "signals.csv", rows)
    dump(
        out / "sealed.json",
        {
            "bank": sha(BASE / "complete.json"),
            "count": len(rows),
            "signals": sha(out / "signals.csv"),
        },
    )
    print("Verified", len(rows), "first-frame requests")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--starter-only", action="store_true")
    args = cli.parse_args()
    run(args.out, starter_only=args.starter_only)
