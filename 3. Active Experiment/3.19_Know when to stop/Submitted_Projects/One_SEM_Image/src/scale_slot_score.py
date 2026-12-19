"""Verify every issued mask and invoice before examining training-slot contrasts."""

from __future__ import annotations

import argparse
import hashlib
import itertools
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
import scale_slot_data as sd
import scale_slots as sl
from common import DATA, PAPER, SAMPLES, dump, read_csv, read_json, require, sha, table
from field_replay import Dataset
from integrity import references
from prediction_data import prediction_hash, read_grids
from scale_forecast import ROUTES
from scale_map import CELLS, digest_mask, restore

Row = dict[str, Any]

Key = tuple[str, int, str, str, int]
STUDY = PAPER / "study/scale-v1"
DEFAULT = STUDY / "slots"


def mask_metrics(raw: np.ndarray, side: int, record: Row, reference: np.ndarray) -> Row:
    """Reconstruct registered pixels exactly from packed decisions on the network grid."""
    require(
        raw.dtype == np.uint8
        and raw.shape == (side**2 // 8,)
        and hashlib.sha256(raw.tobytes()).hexdigest() == record["grid_sha256"],
        "Corrupt packed grid",
    )
    grid = np.unpackbits(raw).reshape(side, side).view(np.bool_)
    mask = restore(grid)
    require(
        mask.shape == reference.shape
        and reference.dtype == np.bool_
        and digest_mask(mask) == record["mask"],
        "Mask mismatch",
    )
    true = int(np.count_nonzero(reference))
    issued = int(np.count_nonzero(mask))
    tp = int(np.count_nonzero(mask & reference))
    signed = 100 * (issued - true) / CELLS
    return {
        "pixels": issued,
        "traced": true,
        "tp": tp,
        "fp": issued - tp,
        "fn": true - tp,
        "signed_pp": signed,
        "error_pp": abs(signed),
        "wrong": int(abs(signed) > 5),
        "iou": tp / (true + issued - tp) if true + issued else 1.0,
    }


def check_bill(item: Row, e: Row) -> float:
    """A closed exposure set, with every purchase charged exactly once."""
    action = item["action"]
    ids = [str(e["views"][v]["file_id"]) for v in ROUTES[action]]
    cost = float(sd.price(e, action))
    require(
        action in sd.routes(e)
        and item["fold"] == sd.fold(e)
        and item["image_ids"] == ";".join(ids)
        and item["requested"] == ";".join(ROUTES[action])
        and abs(float(item["cost_proxy"]) / CELLS - cost) < 1e-12,
        "Wrong exposure or price",
    )
    return cost


def _sealed(root: Path, base: Path, pred: Path) -> Row:
    """Check all six deposits against their pre-score seals and training receipts."""
    sl.check(root, DATA, base)
    request = read_json(pred / "request.json")
    seal = read_json(pred / "sealed.json")
    files = {f"{p}-{g}.json" for p, g in itertools.product(sd.LIBRARIES, sl.SIDES)}
    require(
        request["frames"] == read_json(DATA / "manifest.json")["outputs"]["images.npy"]
        and request["episodes"] == sha(DATA / "episodes.json")
        and request["fit"] == sha(root / "complete.json")
        and request["base"] == sha(base / "complete.json")
        and seal["request"] == sha(pred / "request.json")
        and set(seal["arms"]) == files
        and seal["count"] == sd.MASKS,
        "Mixed inference jobs",
    )

    for f in files:
        stem = Path(f).stem
        require(
            read_json(pred / f)
            == {
                "request": seal["request"],
                "outputs": {
                    f"{stem}.{s}": prediction_hash(pred / f"{stem}.{s}") for s in ("npy", "csv")
                },
            },
            "Changed decisions",
        )
    return dict(seal)


def controls() -> dict[Key, Row]:
    """Collect every stored matching hard decision, including individual starter seeds."""
    out = {}
    for cohort in ("starter", "stress"):
        path = STUDY / cohort

        mapping = {f"{a}_{s}": (a, s) for a, s in itertools.product(ROUTES, sl.SIDES)}
        for r in read_csv(path / "fields.csv"):
            if r["policy"] in mapping:
                action, side = mapping[r["policy"]]
                key = ("compact", side, r["case"], action, int(r["seed"]))
                require(key not in out, "Duplicate control")
                out[key] = r
    require(len(out) == 6 * (12 * 4 + 121), "Incomplete control ledger")
    return out


def _verify_control(row: Row, ctrl: Row) -> None:
    """Detect any change in the original measurement after direct end-to-end refitting support."""
    require(
        all(row[k] == ctrl[k] for k in ("mask", "requested", "image_ids"))
        and float(row["cost_proxy"]) == float(ctrl["cost_proxy"])
        and row["pixels"] / CELLS == float(ctrl["prediction_fraction"])
        and row["traced"] / CELLS == float(ctrl["reference_fraction"])
        and abs(row["iou"] - float(ctrl["iou"])) < 1e-14,
        "Original control did not reproduce",
    )


def observe(pred: Path, series: list[Row]) -> dict[Key, Row]:
    """Compute each case before any ranking comparison, with no silent exclusions."""
    refs = references(DATA, Dataset(DATA / "starter"))
    cases = {e["identifier"]: e for e in series}
    keys = sd.expected_keys(series)
    prior = controls()
    out: dict[Key, Row] = {}
    for pool, side in itertools.product(sd.LIBRARIES, sl.SIDES):
        stem = f"{pool}-{side}"
        raw = read_grids(pred / f"{stem}.npy")
        records = read_csv(pred / f"{stem}.csv")
        require(len(records) == len(raw) == 1608, "Incomplete arm")
        for i, r in enumerate(records):
            k = (pool, side, r["case"], r["action"], int(r["seed"]))
            require(
                k in keys
                and k not in out
                and int(r["index"]) == i
                and r["pool"] == pool
                and int(r["side"]) == side,
                "Wrong case or training arm",
            )
            e = cases[r["case"]]
            bill = check_bill(r, e)
            scored = mask_metrics(np.asarray(raw[i]), side, r, refs[e["roi"]])
            row = {
                **r,
                "train_kv": sd.LIBRARIES[pool] // 1000,
                "specimen": e["specimen"],
                "roi": e["roi"],
                "sem": e["sem"],
                "test_kv": e["voltage"] // 1000,
                "dwell": bill,
                "standard": int(e["standard"]),
                "complete": int(len(e["views"]) == 4),
                **scored,
            }
            if k in prior:
                _verify_control(row, prior.pop(k))
            out[k] = row
    require(not prior and set(out) == keys, "Missing control or test decision")
    return out


def score_group(rows: list[Row]) -> Row:
    """Average conditions inside physical fields, retaining the raw tolerance count."""
    by_field: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        by_field[r["roi"]].append(r)
    require(rows and len({r["case"] for r in rows}) == len(rows), "Empty group or double count")

    def mean(k: str) -> float:
        """Weight the distinct fields equally within the selected group."""
        return fmean(fmean(float(r[k]) for r in group) for group in by_field.values())

    return {
        "fields": len(by_field),
        "n": len(rows),
        "mae": mean("error_pp"),
        "worst": max(float(r["error_pp"]) for r in rows),
        "bias": mean("signed_pp"),
        "wrong": sum(int(r["wrong"]) for r in rows),
        "miss_rate": mean("wrong"),
        "iou": mean("iou"),
        "us": mean("dwell"),
    }


def summarise(measured: dict[Key, Row], groups: dict[str, list[Row]]) -> list[Row]:
    """Use one field as the averaging unit in every nonempty specimen and subgroup."""
    res = []
    for name, cohort in groups.items():
        actions = ("low",) if name.startswith("all_short") else tuple(ROUTES)
        for specimen in (*SAMPLES, "macro"):
            selected = [e["identifier"] for e in cohort if specimen in ("macro", e["specimen"])]
            if not selected:
                continue
            for pool, side, action, seed in itertools.product(
                sd.LIBRARIES, sl.SIDES, actions, sd.READERS
            ):
                reports = [measured[pool, side, uid, action, seed] for uid in selected]
                res.append(
                    {
                        "group": name,
                        "specimen": specimen,
                        "pool": pool,
                        "train_kv": sd.LIBRARIES[pool] // 1000,
                        "side": side,
                        "action": action,
                        "seed": seed,
                        **score_group(reports),
                    }
                )
    return res


def run(root: Path, base: Path, pred: Path, out: Path) -> None:
    """Write all scores, denominators and hashes in a fresh directory."""
    require(not out.exists(), "Choose a new score folder")
    _sealed(root, base, pred)
    es = sd.population()
    groups = sd.cohorts(es)
    readings = observe(pred, es)
    summary = summarise(readings, groups)
    membership = [
        {
            "group": group,
            "case": e["identifier"],
            "roi": e["roi"],
            "sem": e["sem"],
            "voltage": e["voltage"],
        }
        for group, cohort in groups.items()
        for e in cohort
    ]
    out.mkdir(parents=True)
    table(out / "observations.csv", list(readings.values()))
    table(out / "groups.csv", membership)
    table(out / "summary.csv", summary)
    dump(
        out / "result.json",
        {
            "prediction_seal": sha(pred / "sealed.json"),
            "controls": len(controls()),
            "entries": len(readings),
            "outputs": {
                f: sha(out / f) for f in ("observations.csv", "groups.csv", "summary.csv")
            },
        },
    )
    print(
        len(readings),
        "observations",
        len(summary),
        "summary rows",
        len(controls()),
        "controls matched",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fits", type=Path, default=sl.ROOT)
    cli.add_argument("--base", type=Path, default=sl.BASE)
    cli.add_argument("--predictions", type=Path, default=sl.ROOT / "predictions")
    cli.add_argument("--out", type=Path, default=DEFAULT)
    args = cli.parse_args()
    run(args.fits, args.base, args.predictions, args.out)
