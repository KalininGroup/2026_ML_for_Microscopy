"""Report one field's mean predicted probability without fitting a threshold or issuing a mask."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
from common import DATA, SAMPLES, dump, read_json, require, samples, sha, table
from controller import LOW, TOLERANCE
from field_replay import CFG, PREDICTIONS, Dataset, Replay, check_receipt, fold_id
from integrity import references
from measure import SIDE, Cached, Predictor, key
from observe import check_starter
from score import flatten, stress_table, summarize

Row = dict[str, Any]


def fraction(probability: np.ndarray) -> dict[str, float]:
    """Separate the two signed adjustments to the conventional hard count."""
    p = probability.astype(np.float64)
    require(p.shape == (SIDE, SIDE) and np.all((p >= 0) & (p <= 1)), "Invalid probability map")
    hard = p >= 0.5
    add = float(p[~hard].sum() / p.size)
    subtract = float((1 - p[hard]).sum() / p.size)
    value = float(p.mean())
    count = float(hard.mean())
    require(abs(value - (count + add - subtract)) < 1e-14, "Probability counts disagree")
    return {
        "prediction_fraction": value,
        "hard_fraction": count,
        "added_pp": 100 * add,
        "subtracted_pp": 100 * subtract,
        "soft_minus_hard_pp": 100 * (value - count),
        "uncertain_area_pp": 100 * float(((p >= 0.4) & (p < 0.6)).mean()),
    }


def estimate(entry: Row, stream: Replay, predict: Predictor) -> Row:
    """Pay for one short BSE exposure, then report a scalar without accessing a reference."""
    require(not stream.requested, "Expected a new replay")
    image = stream.request(LOW).image
    probability = predict(image).probability
    bill = float(entry["views"][LOW]["dwell_s"]) * 1e6 * 1024**2
    require(stream.requested == [LOW] and float(stream.cost) == bill, "Incorrect payment")
    return {
        "roi": entry["roi"],
        "specimen": entry["specimen"],
        "case": entry.get("identifier", entry["roi"]),
        "policy": "direct_area",
        "accepted": True,
        "requested": LOW,
        "action": "accept",
        "cost_proxy": bill,
        "simultaneous_us": bill / 1024**2,
        "image_sha256": key(image),
        **fraction(probability),
    }


def extra_inputs() -> tuple[list[Row], np.ndarray]:
    """Verify the complete study inputs required by the optional repeated-condition analysis."""
    episodes = [e for e in read_json(DATA / "episodes.json") if not e["standard"]]
    require(len(episodes) == len({e["identifier"] for e in episodes}) == 121, "Extension size")
    return episodes, np.load(DATA / "images.npy", allow_pickle=False, mmap_mode="r")


def predict_fold(
    ds: Dataset,
    test: list[Row],
    engine: Predictor,
    extension: tuple[list[Row], np.ndarray] | None,
) -> list[Row]:
    """Use the same acquired-input interface for the starter crop and the additional conditions."""
    if extension is None:
        return [estimate(e, Replay(e, ds.image), engine) for e in test]
    episodes, imgs = extension
    ids = {e["roi"] for e in test}
    rows = []
    for entry in episodes:
        if entry["roi"] not in ids:
            continue
        require(entry["specimen"] == test[0]["specimen"], "Wrong specimen")

        def loader(roi: str, view: str, frame: Row = entry) -> np.ndarray:
            """Read the requested acquisition from the current region."""
            require(roi == frame["roi"] and view == LOW, "Unrequested field or detector")
            return imgs[frame["views"][view]["row"]]

        rows.append(estimate(entry, Replay(entry, loader), engine))
    return rows


def acquire(
    out: Path,
    arm: str,
    pool: str,
    cache: Path | None,
    trials: Path | None,
    device: str,
    *,
    extra: bool,
) -> None:
    """Seal the reports in all three folds before opening test labels."""
    require((cache is None) != (trials is None), "Choose one inference source")
    check_starter()
    ds = Dataset(DATA / "starter")
    require(not ds.synthetic and len(ds.regions) == 12, "Invalid challenge set")
    extension = extra_inputs() if extra else None
    out.mkdir(parents=True, exist_ok=False)
    rows, sources = [], {}
    for specimen, train, test in ds.folds():
        group = fold_id({e["specimen"] for e in train})
        require(samples(group) == set(SAMPLES) - {specimen} and len(test) == 4, "Wrong split")
        engine: Predictor
        if trials is not None:
            import fit  # noqa: PLC0415 - CPU replay uses only NumPy and SciPy
            from infer import Ensemble  # noqa: PLC0415 - neural dependencies are optional

            fit.configure(1701)
            engine = Ensemble(trials, arm, pool, group, device)
            sources[group] = engine.receipts
        else:
            assert cache is not None
            sources[group] = check_receipt(cache, arm, pool, group)["training"]
            engine = Cached(cache, arm, pool, group)
        rows.extend(predict_fold(ds, test, engine, extension))
        del engine
    require(len(rows) == len({r["case"] for r in rows}) == (121 if extra else 12), "Coverage")
    dump(out / "decisions.json", rows)
    table(out / "decision_trace.csv", rows)
    dump(
        out / "acquired.json",
        {
            "cohort": "extra" if extra else "starter",
            "arm": arm,
            "pool": pool,
            "source": "image" if trials else "frozen",
            "training": sources,
            "decisions": sha(out / "decisions.json"),
            "trace": sha(out / "decision_trace.csv"),
        },
    )


def score(rows: list[Row], refs: dict[str, np.ndarray]) -> list[Row]:
    """Score only the direct fraction. Mark segmentation overlap as undefined."""
    result = []
    for row in rows:
        truth = float(refs[row["roi"]].mean())
        error = 100 * (row["prediction_fraction"] - truth)
        hard = 100 * (row["hard_fraction"] - truth)
        require(
            row["requested"] == LOW
            and row["accepted"] is True
            and row["action"] == "accept"
            and abs((error - hard) - row["soft_minus_hard_pp"]) < 1e-11
            and math.isfinite(error),
            "Inconsistent scalar report",
        )
        result.append(
            {
                **row,
                "reference_fraction": truth,
                "signed_error_pp": error,
                "error_pp": abs(error),
                "wrong_stop": abs(error) > TOLERANCE,
                "hard_error_pp": abs(hard),
                "hard_wrong": abs(hard) > TOLERANCE,
                "iou": None,
            }
        )
    return result


def evaluate(out: Path) -> None:
    """Use the official specimen averages, with an extra field reduction for repeated images."""
    meta = read_json(out / "acquired.json")

    ds = Dataset(DATA / "starter")
    results = score(read_json(out / "decisions.json"), references(DATA, ds))
    target = out / "scores"
    target.mkdir()
    table(target / "roi_results.csv", results)
    if meta["cohort"] == "extra":
        metrics = stress_table(results)
    else:
        summary = summarize(results, TOLERANCE)
        dump(target / "summary.json", summary)
        metrics = flatten(results, summary)
    table(target / "metrics.csv", metrics)
    macro = next(r for r in metrics if r["specimen"] == "macro")
    wrong = sum(r["wrong_stop"] for r in results)
    dump(
        target / "manifest.json",
        {
            "acquired": sha(out / "acquired.json"),
            "outputs": {f.name: sha(f) for f in target.iterdir()},
            "mae_pp": macro["mae_pp"],
            "maximum_pp": max(r["error_pp"] for r in results),
            "wrong_observations": wrong,
        },
    )
    print(
        meta["cohort"],
        meta["arm"],
        meta["pool"],
        macro["mae_pp"],
        "pp",
        wrong,
        "of",
        len(results),
        "wrong",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--arm", choices=CFG["arms"], default=CFG["primary"])
    cli.add_argument("--pool", choices=CFG["pools"], default="compact")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--cache", type=Path)
    group.add_argument("--trials", type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--extra", action="store_true", help="Only the other 121 acquisition groups")
    cli.add_argument("--reveal", action="store_true")
    args = cli.parse_args()
    source = None if args.trials else args.cache or PREDICTIONS
    acquire(args.out, args.arm, args.pool, source, args.trials, args.device, extra=args.extra)
    if args.reveal:
        evaluate(args.out)
