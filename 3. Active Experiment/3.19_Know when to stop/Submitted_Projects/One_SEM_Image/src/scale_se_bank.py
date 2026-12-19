"""Bind all short SE-only replays to the original grid and library comparisons."""

from __future__ import annotations

import hashlib
import itertools
from typing import TYPE_CHECKING, Any

import numpy as np
import scale_slot_data as sd
import scale_slots as sl
from common import PAPER, read_csv, read_json, require
from scale_map import CELLS, digest_mask, restore
from scale_slot_score import check_bill

if TYPE_CHECKING:
    from pathlib import Path


PRED = sl.ROOT / "predictions"
OUTPUT = PAPER / "runs/scale-se-repeat"
Row = dict[str, Any]


def counts(root: Path, episodes: list[Row]) -> dict[tuple[str, int, str], int]:
    """Recover the ensemble counts after verifying every mask and paired invoice."""
    receipt = read_json(root / "sealed.json")
    require(
        receipt["repeat_controls"] == 4256 and receipt["se_masks"] == 2128,
        "Unrecognised repeat bank",
    )

    cases = {e["identifier"]: e for e in episodes}
    values = {}
    for pool, side in itertools.product(sl.POOLS, sl.SIDES):
        name = f"{pool}-{side}"
        tags = read_csv(root / f"{name}.csv")
        with np.load(root / f"{name}.npz", allow_pickle=False) as pack:
            matrix = pack["masks"]
        require(
            matrix.dtype == np.uint8
            and matrix.shape == (532, side**2 // 8)
            and len(tags) == 532
            and {(t["case"], int(t["seed"])) for t in tags}
            == set(itertools.product(cases, sd.READERS)),
            "Incomplete SE bank",
        )
        for i, r in enumerate(tags):
            case = r["case"]
            e = cases[case]
            raw = matrix[i]
            require(
                int(r["index"]) == i
                and r["pool"] == pool
                and int(r["side"]) == side
                and r["reported"] == "se"
                and r["action"] == "both"
                and hashlib.sha256(raw.tobytes()).hexdigest() == r["grid_sha256"],
                "Changed SE grid",
            )
            check_bill(r, e)
            grid = np.unpackbits(raw).reshape(side, side).view(np.bool_)
            require(digest_mask(restore(grid)) == r["mask"], "Shifted support")
            if int(r["seed"]) == 0:
                values[pool, side, case] = int(grid.sum()) * (CELLS // side**2)
    require(len(values) == 532, "Reader coverage error")
    return values
