"""Measure fixed acquisition schedules at 512 and 1024 before opening the test masks."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import fit
import numpy as np
import torch
from common import DATA, dump, read_json, require, samples, table
from controller import HIGH, LOW, SE
from field_replay import Dataset, Replay
from scale_fit import RUN, SC
from scale_map import SEEDS, Surface, hard
from scale_native_fit import ROOT, SIDES, cells, verify_fit
from scale_native_score import OUTPUT, additional_grids, other_grid, policies, score
from scale_predict import compact_frames, models, predictions, validate_episodes
from scale_replay import Records

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from network import Measurement

Row = dict[str, Any]


def measure(
    record: Records,
    e: Row,
    side: int,
    load: Callable[[str, str], np.ndarray],
    predict: Callable[[np.ndarray, int, int], Surface],
) -> None:
    """Compare readings of the same paid images without access to the target.

    Args:
        record: Output masks and acquisition log.
        e: Metadata for one held-out field at one setting.
        side: Side length used to train all three networks.
        load: Registered crop supplied only through the organiser's Replay interface.
        predict: Ensemble applied to an acquired crop at the requested readout side.
    """
    low, fusion, replace, high, cross = policies(side)
    first = Replay(e, load)
    image = first.request(LOW).image
    bse = predict(image, side, 0)
    other = predict(image, other_grid(side), 0)
    for name, result in ((low, bse), (cross, other)):
        _save(record, e, first, name, result)

    if e["standard"]:
        for name, (grid, tile) in additional_grids(side).items():
            _save(record, e, first, name, predict(image, grid, tile))

    se = predict(first.request(SE).image, side, 0)
    _save(record, e, first, fusion, bse, se)
    _save(record, e, first, replace, se)

    long = Replay(e, load)
    long.request(LOW)
    _save(record, e, long, high, predict(long.request(HIGH).image, side, 0))


def record_all(
    root: Path,
    base: Path,
    device: str,
    *,
    starter_only: bool = False,
    destination: Path | None = None,
) -> None:
    """Generate one prediction per case, fixed schedule and seed before scoring.

    Args:
        root: New 18-fit comparison. Prediction logs go here.
        base: Original compact scale study.
        device: PyTorch device for inference.
        starter_only: Read the 48 challenge crops without the extended image archive.
        destination: New directory for predictions made separately from scoring.

    Raises:
        ValueError: The fitted splits or the starter field identities changed.
    """
    history = [verify_fit(root, base, *key) for key in cells()]
    require(len({v["checkpoint_sha256"] for v in history}) == len(history), "Duplicate fit")
    events = read_json(DATA / "episodes.json")
    if starter_only:
        events, images = compact_frames(base / "data", events)
    else:
        images = np.load(DATA / "images.npy", mmap_mode="r")
    validate_episodes(events, starter_only=starter_only)
    starter = Dataset(DATA / "starter")
    if destination is not None:
        destination.mkdir(parents=True, exist_ok=False)
        table(destination / "fits.csv", history)
    log = Records((destination or root) / "predictions")
    timings = []
    fit.configure(1701)
    torch.use_deterministic_algorithms(mode=True)
    for side in SIDES:
        for fold in SC["folds"]:
            times: list[float] = []
            predict = _predictor(models(root, fold, side, device), device, times)
            for e in events:
                if e["specimen"] in samples(fold):
                    continue

                def load(roi: str, view: str, event: Row = e) -> np.ndarray:
                    """Use the unmodified starter loader on all benchmark images."""
                    require(roi == event["roi"], "Changed field")
                    frame = images[event["views"][view]["row"]]
                    if event["standard"]:
                        raw = starter.image(roi, view)
                        require(np.array_equal(raw, frame), "Starter pixels differ")
                        return np.asarray(raw)
                    return np.asarray(frame)

                times.clear()
                measure(log, e, side, load, predict)
                low, cross, *diagnostics, se, high = times
                expected = len(additional_grids(side)) if e["standard"] else 0
                require(len(diagnostics) == expected, "Wrong number of readouts")
                timings.append(
                    {
                        "train_side": side,
                        "fold": fold,
                        "case": e["identifier"],
                        "starter": e["standard"],
                        "low_ms": low,
                        "other_grid_ms": cross,
                        "se_ms": se,
                        "long_ms": high,
                    }
                )
            del predict
            print(f"Finished {side}, train {fold}.", flush=True)
    table(log.folder / "latency.csv", timings)
    dump(log.folder / "decisions.json", log.rows)


def _save(
    record: Records, e: Row, stream: Replay, name: str, a: Surface, b: Surface | None = None
) -> None:
    """Threshold the ensemble and each seed separately on identical images.

    Args:
        record: Output log including mask and acquisition charge.
        e: Metadata for the current observation.
        stream: Metered requests so far.
        name: Fixed schedule and readout grid.
        a: Probability maps used for reporting.
        b: Optional second set of maps for equal detector fusion.
    """
    mask = hard(a.probability, None if b is None else b.probability)
    record.store(e, stream, name, mask)
    for i, seed in enumerate(SEEDS):
        individual = hard(a.fitted[i], None if b is None else b.fitted[i])
        record.store(e, stream, name, individual, seed=seed)


def _predictor(
    nets: Sequence[Measurement], device: str, times: list[float]
) -> Callable[[np.ndarray, int, int], Surface]:
    """Warm each readout once and time only prediction with resident weights.

    Args:
        nets: Three fitted segmenters for one pair of training specimens.
        device: PyTorch device for inference.
        times: Append one elapsed time in milliseconds per image and readout grid.

    Returns:
        A function from a revealed crop and readout grid to its probability maps.
    """
    for grid in SIDES:
        predictions(nets, np.zeros((1024, 1024), dtype=np.uint8), grid, 0, device)

    def predict(image: np.ndarray, grid: int, tile: int) -> Surface:
        """Predict the entire field or reconstruct it from nonoverlapping tiles."""
        start = perf_counter()
        values = predictions(nets, image, grid, tile, device)
        times.append(1000 * (perf_counter() - start))
        return Surface.from_outputs(values, grid)

    return predict


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--base", type=Path, default=RUN)
    cli.add_argument("--out", type=Path, default=OUTPUT)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    stage = cli.add_mutually_exclusive_group()
    stage.add_argument("--score-only", action="store_true")
    stage.add_argument(
        "--record-only", type=Path, help="Record predictions in a fresh directory without labels."
    )
    cli.add_argument(
        "--starter-only", action="store_true", help="Use only the 48 challenge crops."
    )
    args = cli.parse_args()
    if not args.score_only:
        record_all(
            args.root,
            args.base,
            args.device,
            starter_only=args.starter_only,
            destination=args.record_only,
        )
    if args.record_only is None:
        score(args.root, args.out, starter_only=args.starter_only)
