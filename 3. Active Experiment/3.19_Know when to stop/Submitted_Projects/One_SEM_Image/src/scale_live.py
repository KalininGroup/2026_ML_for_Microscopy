"""Run one exposure decision directly from compact weights without stored test predictions."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from common import DATA, PAPER, SAMPLES, dump, read_csv, read_json, require, sha
from controller import HIGH, LOW, SE
from field_replay import Dataset, Replay, fold_id
from observe import check_starter
from scale_map import BASE, CELLS, CONFIG, FINE, SEEDS, TOLERANCE, digest_mask, interpolate

if TYPE_CHECKING:
    from collections.abc import Callable

    Predictor = Callable[[np.ndarray, int], np.ndarray]

Row = dict[str, Any]
RUN = PAPER / "runs/scale-v1"
SCENARIOS = (
    "conflict",
    "low_128",
    "low_256",
    "low_512",
    "both_256",
    "both_512",
    "long_256",
    "count_256",
    "locate_256",
    "locate_512",
)


def measure(stream: Replay, predict: Predictor, policy: str) -> tuple[Row, np.ndarray | None]:
    """Meter one independent trajectory, passing only revealed pixels to the network.

    Args:
        stream: Fresh official replay object with a crop loader and dwell charges.
        predict: Three-fit mean foreground probabilities for a paid crop and grid.
        policy: One frozen schedule. The conflict rule is the only conditional one.

    Returns:
        Report, decision history and optional binary mask on the delivered grid.
        A withheld midpoint remains available only as a forced-report diagnostic.
    """
    require(policy in SCENARIOS and not stream.requested, "Use an unused replay and known policy")

    def read_frame(image: np.ndarray, grid: int) -> np.ndarray:
        """Reject a partial or nonfinite model image before making a decision."""
        raw = predict(image, grid)
        require(
            raw.shape == (grid, grid)
            and raw.dtype == np.float32
            and np.all((raw >= 0) & (raw <= 1)),
            "Invalid live probability grid",
        )
        return raw

    first = stream.request(LOW).image
    before = after = None
    mask = None
    accepted = True
    if policy == "conflict":
        a, b = read_frame(first, BASE), read_frame(first, FINE)
        before = _pair(a, b)
        after = before
        if before["radius_pp"] > TOLERANCE:
            supplement = stream.request(SE).image
            after = _pair(
                _blend(a, read_frame(supplement, BASE)), _blend(b, read_frame(supplement, FINE))
            )
        fraction = after["midpoint"]
        accepted = after["radius_pp"] <= TOLERANCE
    else:
        action, side = policy.split("_")
        grid = int(side)
        if action in ("locate", "count"):
            values = read_frame(first, BASE)
            area = float(values.mean(dtype=np.float64))
            if grid != BASE:
                values = read_frame(first, grid)
            scores = interpolate(values) if action == "locate" else values
            # A full stable sort provides an independent check on the production partition.
            k = math.floor(area * scores.size + 0.5)
            selected = np.argsort(-scores.ravel(), kind="stable")[:k]
            gridmask: np.ndarray = np.zeros(scores.size, bool)
            gridmask[selected] = True
            gridmask = gridmask.reshape(scores.shape)
        else:
            image = stream.request(HIGH).image if action == "long" else first
            probability = read_frame(image, grid)
            if action == "both":
                probability = _blend(probability, read_frame(stream.request(SE).image, grid))
            gridmask = probability >= 0.5
        factor = math.isqrt(CELLS) // len(gridmask)
        mask = np.kron(gridmask, np.ones((factor, factor), bool))
        fraction = float(mask.mean())
    value = {
        "policy": policy,
        "requested": list(stream.requested),
        "cost_proxy": float(stream.cost),
        "prediction_fraction": fraction,
        "accepted": accepted,
        "before": before,
        "after": after,
        "mask": digest_mask(mask) if mask is not None else "",
    }
    return value, mask


def _pair(a: np.ndarray, b: np.ndarray) -> Row:
    """Calculate area on the cell grid without upsampling or rounding a percentage."""
    x, y = float(np.mean(a >= 0.5)), float(np.mean(b >= 0.5))
    return {"a": x, "b": y, "midpoint": (x + y) * 0.5, "radius_pp": 50 * abs(x - y)}


def _blend(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Combine the two paid observations before classification."""
    require(a.shape == b.shape, "Mismatched sensor grids")
    return 0.5 * (a.astype(np.float64) + b.astype(np.float64))


def ensure_fits(
    root: Path,
    fold: str,
    side: int,
    lookup: Callable[[Path, int, str, int], Path],
    expected: set[int],
) -> None:
    """Verify all three frozen checkpoints for this outer fold before opening them."""
    seal = read_json(root / "complete.json")
    require(seal["fits"] == 36, "Unverified training summary")

    records = [
        r for r in read_csv(root / "fits.csv") if r["train"] == fold and int(r["side"]) == side
    ]
    require(
        len(records) == len(SEEDS) and sorted(int(r["seed"]) for r in records) == SEEDS,
        "Incomplete seed set",
    )
    for item in records:
        target = lookup(root, side, fold, int(item["seed"]))
        require(
            int(item["images"]) == 32
            and sha(target / "weights.safetensors") == item["checkpoint_sha256"],
            "Wrong compact checkpoint",
        )

        trial = read_json(target / "complete.json")["trial"]
        require(
            trial["arm"] == "aloe_pair"
            and trial["pool"] == "compact"
            and trial["fold"] == fold
            and trial["seed"] == int(item["seed"])
            and trial["pins"]["training_side"] == str(side)
            and len(trial["train_ids"]) == len(expected) == 32
            and set(trial["train_ids"]) == expected,
            "The 32 training observations must all belong to the other two specimens",
        )


def run(out: Path, root: Path, device: str, *, all_schedules: bool) -> None:
    """Make paid decisions with raw inputs, sealing the outputs before any score check."""
    import fit  # noqa: PLC0415 - permit CPU verification without torch installed
    import scale_predict  # noqa: PLC0415
    import torch  # noqa: PLC0415

    names = SCENARIOS if all_schedules else ("conflict",)
    require(not out.exists(), "Choose a fresh decision directory")
    fit.configure(1701)
    check_starter()
    dataset = Dataset(DATA / "starter")
    require(
        not dataset.synthetic and len(dataset.regions) == 12, "Expect registered starter fields"
    )
    out.mkdir(parents=True)
    (out / "issued").mkdir()
    records = []
    for held, train, test in dataset.folds():
        code = fold_id({r["specimen"] for r in train})
        require(
            code == fold_id(set(SAMPLES) - {held}) and len(test) == 4 and len(train) == 8,
            "Training/test overlap",
        )
        sides = CONFIG["train_sides"] if all_schedules else (BASE, FINE)
        expected = {v["file_id"] for r in train for v in r["views"].values()}
        for side in sides:
            ensure_fits(root, code, side, scale_predict.trial_path, expected)
        bundles = {side: scale_predict.models(root, code, side, device) for side in sides}

        def prediction(
            frame: np.ndarray, side: int, *, models: dict[int, Any] = bundles
        ) -> np.ndarray:
            """Evaluate every call directly from the three trained weights."""
            raw = scale_predict.predictions(models[side], frame, side, 0, device)
            return raw.mean(0, dtype=np.float64).astype(np.float32)

        for name in names:
            for region in test:
                stream = Replay(region, dataset.image)
                row, mask = measure(stream, prediction, name)
                ids = [region["views"][v]["file_id"] for v in row["requested"]]
                if mask is not None:
                    (out / "issued" / (row["mask"] + ".bin")).write_bytes(
                        np.packbits(mask).tobytes()
                    )
                records.append({"roi": region["roi"], "fold": code, "image_ids": ids, **row})
        del prediction, bundles
        print(held, len(records), "direct decisions completed", flush=True)
    require(len(records) == len(names) * 12, "Missing direct decisions")
    dump(out / "direct.json", records)
    dump(
        out / "proof.json",
        {
            "fits": sha(root / "fits.csv"),
            "index": sha(DATA / "starter/index.json"),
            "direct": sha(out / "direct.json"),
            "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            "torch": str(torch.__version__),
            "policies": names,
        },
    )


def compare(out: Path, root: Path) -> Row:
    """Only after sealing the uncached run, compare the policy paths and every issued bit."""
    record = read_json(out / "proof.json")
    require(
        record["direct"] == sha(out / "direct.json") and record["fits"] == sha(root / "fits.csv"),
        "Changed live observations",
    )
    records = read_json(out / "direct.json")
    expected = {}
    for section in ("actions-starter", "ledger-starter"):
        folder = root / section
        entries = folder / "reports.json"
        seal = read_json(folder / "sealed.json")
        require(sha(entries) == seal["outputs"]["reports.json"], "Unsealed reports")
        for r in read_json(entries):
            if r.get("seed", 0) == 0 and r["policy"] in record["policies"]:
                expected[r["roi"], r["policy"]] = r
    keys = [(r["roi"], r["policy"]) for r in records]
    require(
        len(expected) == len(records) == 12 * len(record["policies"])
        and set(keys) == set(expected),
        "Missing or repeated readings",
    )
    masks = 0
    for key, r in zip(keys, records, strict=True):
        target = expected[key]
        for field in ("requested", "image_ids", "prediction_fraction", "accepted", "cost_proxy"):
            require(target[field] == r[field], f"Uncached and stored {field} differ on {key}")
        if r["policy"] == "conflict":
            require(
                all(r[k] == target[k] for k in ("before", "after", "fold")), "Different purchase"
            )
        else:
            path = out / "issued" / (r["mask"] + ".bin")
            require(r["mask"] == target["mask"] == sha(path), "Mask changed")
            masks += 1
    return {"exact_reports": len(records), "exact_masks": masks, "source": sha(out / "proof.json")}


def main() -> None:
    """Run uncached first or verify existing decisions from a separate process."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--fits", type=Path, default=RUN)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    cli.add_argument("--all", action="store_true")
    cli.add_argument("--compare", action="store_true")
    args = cli.parse_args()
    if args.compare:
        dest = args.out / "comparison.json"
        require(not dest.exists(), "Already compared")
        check = compare(args.out, args.fits)
        dump(dest, check)
        print(check)
    else:
        run(args.out, args.fits, args.device, all_schedules=args.all)


if __name__ == "__main__":
    main()
