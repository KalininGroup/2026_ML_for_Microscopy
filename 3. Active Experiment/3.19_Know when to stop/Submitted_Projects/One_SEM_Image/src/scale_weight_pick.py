"""Choose detector weights for each target setting from reciprocal donor fits only."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from common import (
    DATA,
    PAPER,
    check_files,
    dump,
    read_csv,
    read_json,
    require,
    samples,
    sha,
    table,
)
from field_replay import Dataset
from scale_map import digest_mask, restore
from scale_slot_data import fold, price
from scale_slots import FOLDS
from scale_weight import ANCHORS, BANK, DESIGNS, SIDE, choose, counts, decision, donors

Row = dict[str, Any]
OUT = PAPER / "study/scale-v1/weight-lookup"
PINS = PAPER / "study/scale-traces.json"


def check_bank(bank: Path) -> tuple[list[Row], np.ndarray]:
    """Verify exposure identities and all 1,197 hard-mask hashes before using counts."""
    seal = read_json(bank / "sealed.json")
    require(set(seal["outputs"]) == {"codes.npz", "index.csv"}, "Weight bank inputs changed")
    check_files(bank, seal["outputs"], {"codes.npz", "index.csv"})

    rows = read_csv(bank / "index.csv")
    source = {e["identifier"]: e for e in read_json(DATA / "episodes.json")}
    with np.load(bank / "codes.npz", allow_pickle=False) as data:
        curves = data["switch"]
    require(
        curves.shape == (399, SIDE, SIDE)
        and len(rows) == len({(r["fold"], r["case"]) for r in rows}) == 399,
        "Unexpected coverage",
    )
    result = []
    for i, r in enumerate(rows):
        e = source[r["case"]]
        f = r["fold"]
        allowed = samples(f)
        require(
            f in FOLDS
            and samples(r["train"]) == allowed - {e["specimen"]}
            and (f == r["train"]) == (fold(e) == f)
            and r["images"]
            == "+".join(str(e["views"][v]["file_id"]) for v in ("bse_low", "se_low"))
            and r["dwell"] == str(price(e, "both")),
            "Unexpected membership or invoice",
        )
        a = curves[i]
        require(
            all(
                digest_mask(restore(decision(a, k))) == r[v]
                for k, v in zip(ANCHORS, ("low", "both", "se"), strict=True)
            ),
            "Anchor mismatch",
        )
        result.append(
            {
                **r,
                "specimen": e["specimen"],
                "roi": e["roi"],
                "sem": e["sem"],
                "voltage": e["voltage"],
                "index": i,
            }
        )
    return result, curves


def calibrate(rows: list[Row], curves: np.ndarray, f: str) -> list[Row]:
    """Access only labels of A and B while generating C's lookup.

    The same full setting key is used for export at all three granularities.
    Only the declared components of that key affect the lookups.
    """
    dataset = Dataset(DATA / "starter")
    pins = read_json(PINS)
    allowed = samples(f)
    pool = []
    labels: dict[str, int] = {}
    settings = set()
    for r in rows:
        if r["fold"] != f:
            continue
        if r["train"] == f:
            settings.add((r["sem"], r["voltage"]))
            continue
        require(
            r["specimen"] in allowed and samples(r["train"]) == allowed - {r["specimen"]},
            "Foreign training row",
        )
        roi = r["roi"]
        if roi not in labels:
            mask = dataset.label(roi)
            require(digest_mask(mask) == pins[roi], "Unverified training mask")
            labels[roi] = int(mask.sum())
        pool.append({**r, "counts": counts(curves[r["index"]]) * 4, "truth": labels[roi]})
    require(len(labels) == 8, "Missing training field")
    outputs = []
    for scope in DESIGNS:
        cache: dict[tuple[str, ...], dict[str, Any]] = {}
        for sem, kv in sorted(settings):
            used, selected = donors(f, pool, scope, sem, kv)
            cases = tuple(sorted(x["case"] for x in selected))
            for family, grid in (("three", ANCHORS), ("dense", tuple(range(101)))):
                key = (family, *cases)
                if key not in cache:
                    w, rate, loss = choose(selected, grid)
                    cache[key] = {
                        "se_weight": w,
                        "calibration_miss": str(rate),
                        "calibration_mae": str(loss),
                    }
                outputs.append(
                    {
                        "fold": f,
                        "sem": sem,
                        "voltage": kv,
                        "requested": scope,
                        "used": used,
                        "family": family,
                        **cache[key],
                        "training_cases": len(cases),
                        "members": "|".join(cases),
                    }
                )
    return outputs


def run(bank: Path, out: Path) -> None:
    """Finish and hash the training-only choices for each fold before any evaluation."""
    require(not out.exists(), "Expected new destination")
    rows, curves = check_bank(bank)
    tables = [row for f in FOLDS for row in calibrate(rows, curves, f)]
    out.mkdir(parents=True)
    table(out / "lookup.csv", tables)
    dump(
        out / "sealed.json",
        {
            "source": sha(bank / "sealed.json"),
            "table": sha(out / "lookup.csv"),
            "rows": len(tables),
        },
    )
    print("Sealed", len(tables), "training-only decisions")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--bank", type=Path, default=BANK)
    args = cli.parse_args()
    run(args.bank, args.out)
