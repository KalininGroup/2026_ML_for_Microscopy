"""Choose and seal the pricing and single-image controls before joining test scores."""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from common import DATA, PAPER, dump, read_csv, read_json, require, samples, sha, table
from controller import LOW
from field_replay import Dataset, Replay
from scale_forecast import (
    PRICE,
    ROUTES,
    Donor,
    Schedule,
    Setting,
    average,
    choose,
    field_type,
    instrument,
    invoice,
    one_image,
    setting,
    supported,
    training_fields,
    variation,
)
from scale_map import CELLS, digest_mask
from scale_receipts import members, verify_one

Row = dict[str, Any]
Signal = dict[str, Fraction | None]

RUN = PAPER / "runs/scale-inner-v1"
BASE = PAPER / "runs/scale-v1"
FOLDS = ("01", "02", "12")


def verify_receipts(root: Path, base: Path) -> list[Row]:
    """Independently regenerate every training schedule with no GPU dependency."""
    records = read_csv(root / "fits.csv")
    pairs = read_csv(base / "fits.csv")
    require(
        len(records) == len({row["checkpoint_sha256"] for row in records}) == 9
        and {(row["train"], int(row["side"]), int(row["seed"])) for row in records}
        == {(s, 512, k) for s in "012" for k in (1701, 1702, 1703)},
        "Different inner comparison",
    )
    fitting = read_json(root / "complete.json")
    require(
        fitting["fits"] == 9,
        "Changed inner inputs",
    )
    inventory = read_csv(base / "data/inventory.csv")
    mapping = read_csv(base / "data/train.csv")
    result = []
    for row in records:
        cohort = members(inventory, row["train"], mapping)
        audit = verify_one(root, row, cohort)
        require(
            [
                x["schedule_sha256"]
                for x in pairs
                if x["train"] == row["train"] and x["side"] == "256" and x["seed"] == row["seed"]
            ]
            == [row["schedule_sha256"]],
            "Incorrect paired schedule",
        )
        result.append(audit)
    return result


def signatures(path: Path, source: dict[str, Row]) -> Signal:
    """Check all short image IDs and the computed variance fractions."""
    rows = read_csv(path)
    require(
        len(rows) == len(source) and {r["case"] for r in rows} == source.keys(), "Wrong R rows"
    )
    observed = {}
    for r in rows:
        key = r["case"]
        n, d = int(r["numerator"]), int(r["denominator"])
        require(
            int(r["file_id"]) == source[key]["views"][LOW]["file_id"] and 0 <= n <= d,
            "Incorrect BSE signature",
        )
        observed[key] = Fraction(n, d) if d else None
    return observed


def calibration(
    fold: str, bank: Path, source: dict[str, Row], signal: Signal, dataset: Any
) -> tuple[dict[str, list[Donor]], list[Row]]:
    """Read labels exclusively for the two calibration specimens in this fold."""
    catalogue = read_csv(bank / (fold + ".csv"))
    pool = samples(fold)
    allowed = {key: e for key, e in source.items() if e["specimen"] in pool}
    require(
        len(catalogue) == len(ROUTES) * len(allowed)
        and {(r["case"], r["option"]) for r in catalogue}
        == {(key, act) for key in allowed for act in ROUTES},
        "Missing or out-of-fold donor",
    )
    pins = PAPER / "study/scale-traces.json"

    expected = read_json(pins)
    labels = {}
    for roi in sorted({e["roi"] for e in allowed.values()}):
        truth = dataset.label(roi)
        require(digest_mask(truth) == expected[roi], "Changed donor tracing")
        labels[roi] = int(truth.sum())
    errors: dict[str, Schedule] = defaultdict(dict)
    models: dict[str, str] = {}
    report = []
    with (bank / (fold + ".bin")).open("rb") as stream:
        for record in catalogue:
            key, option, train = record["case"], record["option"], record["train"]
            e = allowed[key]
            require(
                samples(train) == pool - {e["specimen"]}
                and record["file_ids"]
                == "+".join(str(e["views"][v]["file_id"]) for v in ROUTES[option]),
                "Unpaired weights or images",
            )
            packed = stream.read(CELLS // 32)
            require(len(packed) == CELLS // 32, "Short mask")
            a = np.unpackbits(np.frombuffer(packed, dtype=np.uint8)).reshape(512, 512)
            mask = a.astype(bool).repeat(2, 0).repeat(2, 1)
            require(
                int(mask.sum()) == int(record["pixels"]) and digest_mask(mask) == record["digest"],
                "Changed calibration mask",
            )
            loss = 100 * abs(int(mask.sum()) - labels[e["roi"]]) / CELLS
            models[key] = train
            errors[key][option] = loss
            report.append(
                {"fold": fold, **record, "true_pixels": labels[e["roi"]], "error_pp": loss}
            )
        require(stream.read(1) == b"", "Trailing bits")
    rows = [Donor(models[k], e, signal[k], errors[k]) for k, e in allowed.items()]
    return training_fields(fold, rows), report


def decide(
    fold: str, episodes: list[Row], signal: Signal, fields: dict[str, list[Donor]]
) -> tuple[list[Row], list[Row]]:
    """Charge the exact target invoice after choosing from donor-only evidence."""
    shared = {e["identifier"] for e in supported(episodes)}
    test = [e for e in episodes if e["specimen"] not in samples(fold)]
    actions: list[Row] = []
    membership = []
    panels: dict[Setting, list[Row]] = defaultdict(list)

    def commit(design: str, rule: str, group: list[Row], pred: Schedule, used: list[str]) -> None:
        """Record the predicted errors, prices and chosen schedule for each field.

        Args:
            design: Calibration design.
            rule: Schedule-selection criterion.
            group: Observations receiving a common decision.
            pred: Estimated losses for the candidate schedules.
            used: Calibration observations contributing to the choice.
        """
        costs = average([invoice(e) for e in group])
        option = choose(pred, costs)
        tag = hashlib.sha256("\n".join(used).encode()).hexdigest()
        membership.append(
            {
                "fold": fold,
                "design": design,
                "rule": rule,
                "panel": group[0]["identifier"],
                "sources": tag,
                "count": len(used),
                "donors": "|".join(used),
            }
        )
        for e in group:
            charges = invoice(e)
            actions.append(
                {
                    "case": e["identifier"],
                    "set": "starter" if e["standard"] else "stress",
                    "fold": fold,
                    "specimen": e["specimen"],
                    "sem": e["sem"],
                    "voltage": e["voltage"],
                    "roi": e["roi"],
                    "design": design,
                    "rule": rule,
                    "panel_size": len(group),
                    "option": option,
                    "requested": ";".join(ROUTES[option]),
                    "invoice_us": charges[option],
                    "sources": tag,
                    **{f"expected_{k}": pred[k] for k in ROUTES},
                    **{f"expense_{k}": costs[k] for k in ROUTES},
                    "expected_total": pred[option] + PRICE * costs[option],
                }
            )

    for e in test:
        if e["identifier"] in shared:
            panels[setting(e)].append(e)
        for ctrl in ("nearest", "pooled", "starter"):
            prediction, used = one_image(fields, signal[e["identifier"]], ctrl)
            commit("individual", ctrl, [e], prediction, used)
    for hw, panel in sorted(panels.items()):
        kinds = {field_type(e) for e in panel}
        for pooled in (False, True):
            pred, used = instrument(fields, hw, kinds, shared, pooled=pooled)
            commit("panel", "pooled" if pooled else "setting", panel, pred, used)
    return actions, membership


def check_purchases(
    rows: list[Row],
    episodes: dict[str, Row],
    dataset: Any,
    signal: Signal,
    fields: dict[str, list[Donor]],
) -> None:
    """Reacquire the 12 starter decisions using the actual metered reveal interface."""
    for action in rows:
        e = episodes[action["case"]]
        if not e["standard"]:
            continue
        stream = Replay(e, dataset.image)
        initial = stream.request(LOW)
        observed = variation(initial.image)
        require(observed == signal[action["case"]], "Invalid low-image feature")
        if action["design"] == "individual":
            forecast, _ = one_image(fields, observed, action["rule"])
            costs = {
                k: sum(float(stream.available[v]) * 1e6 for v in recipe)
                for k, recipe in ROUTES.items()
            }
            require(choose(forecast, costs) == action["option"], "Live purchase differs")
        sequence = ROUTES[action["option"]]
        for extra in sequence[1:]:
            stream.request(extra)
        require(
            tuple(stream.requested) == sequence
            and abs(stream.cost / CELLS - action["invoice_us"]) < 1e-10,
            "Unpaid observation",
        )


def run(out: Path, *, root: Path = RUN, base: Path = BASE) -> None:
    """Seal both transfer rules before the separate scorer can open outcomes."""
    bank = root / "bank"
    proof = read_json(bank / "sealed.json")
    require(
        not out.exists()
        and set(proof["outputs"])
        == {"signal.csv", *(f"{fold}.{ext}" for fold in FOLDS for ext in ("bin", "csv"))},
        "Incomplete transfer observations or existing destination",
    )

    receipts = verify_receipts(root, base)
    dataset = Dataset(DATA / "starter")
    series = read_json(DATA / "episodes.json")
    source = {e["identifier"]: e for e in series}
    require(len(series) == len(source) == 133 and len(supported(series)) == 114, "Changed cohort")
    signal = signatures(bank / "signal.csv", source)
    inputs, orders, history = [], [], []
    for fold in FOLDS:
        fields, report = calibration(fold, bank, source, signal, dataset)
        schedules, groups = decide(fold, series, signal, fields)
        check_purchases(schedules, source, dataset, signal, fields)
        inputs.extend(report)
        orders.extend(schedules)
        history.extend(groups)
    require(len(orders) == 3 * 133 + 2 * 114 and len(inputs) == 798, "Incorrect coverage")
    out.mkdir(parents=True)
    for k, data in (
        ("orders", orders),
        ("membership", history),
        ("donors", inputs),
        ("fits", receipts),
    ):
        table(out / f"{k}.csv", data)
    dump(
        out / "sealed.json",
        {"bank": sha(bank / "sealed.json"), "outputs": {f.name: sha(f) for f in out.iterdir()}},
    )
    print(f"Sealed {len(orders)} choices using {len(inputs)} donor masks")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=RUN)
    cli.add_argument("--base", type=Path, default=BASE)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.out, root=args.root, base=args.base)
