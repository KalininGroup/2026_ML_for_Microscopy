"""Apply the chosen acquisition rule directly to a stream of paid microscope images."""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import stop
from common import PAPER, dump, read_json, require, sha
from field_replay import Replay
from scale_live import ensure_fits
from scale_sentinel import measure
from scale_workflow import BSE, PIXELS, SE

if TYPE_CHECKING:
    from scale_workflow import Predictor

Row = dict[str, Any]
FOLDS = ("01", "02", "12")


def mask_id(mask: np.ndarray) -> str:
    """Hash the delivered mask in the operator's packed, row-major format."""
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()


def fingerprint(probability: np.ndarray, side: int) -> Row:
    """Keep enough evidence to compare the controller's inputs after inference."""
    require(
        probability.shape == (side, side)
        and probability.dtype == np.float32
        and np.all((probability >= 0) & (probability <= 1)),
        "Expected a float32 foreground probability for every cell",
    )
    hard = probability >= 0.5
    scale = 1024 // side
    return {
        "side": side,
        "pixels": int(hard.sum()) * scale**2,
        "probability": hashlib.sha256(probability.tobytes()).hexdigest(),
        "mask": mask_id(hard.repeat(scale, 0).repeat(scale, 1)),
    }


def acquire(
    entry: Row,
    frames: Path,
    predict: Predictor,
    *,
    budget: float = float("inf"),
    calibration: Row | None = None,
    selective: bool = False,
    check_before_purchase: bool = False,
) -> tuple[Row, np.ndarray | None]:
    """Meter one field and audit each network call without a score database.

    Args:
        entry: Pseudonymous ROI, fold, two view IDs and dwell records.
        frames: Only the numbered greyscale crops available to this replay.
        predict: Evaluate the current ensemble on one paid image and grid.
        budget: Maximum charge in microseconds on the registered crop.
        calibration: Training-only rule for this fold. Omit for the exploratory grid alert.
        selective: Withhold when the chosen reader's largest donor error exceeds 5 pp.
        check_before_purchase: Avoid paying for a reading that must be withheld.

    Returns:
        A private transcript and, only for an issued report, its delivered mask.
    """
    visits: list[Row] = []
    opened: list[str] = []
    expected = [BSE, SE]
    latest = ""

    def image(roi: str, view: str) -> np.ndarray:
        """Read only a request accepted by the official Replay budget check."""
        nonlocal latest
        require(
            roi == entry["roi"] and len(opened) < 2 and view == expected[len(opened)],
            "Unexpected field or frame order",
        )
        v = entry["views"][view]
        raw = (frames / f"{int(v['file_id'])}.npy").read_bytes()
        require(hashlib.sha256(raw).hexdigest() == v["sha256"], "Altered exposure")
        frame = np.load(io.BytesIO(raw), allow_pickle=False)
        require(frame.dtype == np.uint8 and frame.shape == (1024, 1024), "Wrong registered crop")
        opened.append(view)
        latest = hashlib.sha256(frame.tobytes()).hexdigest()
        return frame

    replay = Replay(entry, image, budget=budget)

    def charged(frame: np.ndarray, side: int) -> np.ndarray:
        """Verify payment, identity and the order of the two sampling grids."""
        require(opened and replay.requested == opened, "Inference before acquisition")
        view = opened[-1]
        charge = sum(float(entry["views"][v]["dwell_s"]) * 1e6 * PIXELS for v in opened)
        require(
            float(replay.cost) == charge and hashlib.sha256(frame.tobytes()).hexdigest() == latest,
            "The current image must be paid for",
        )
        prior = [row["side"] for row in visits if row["view"] == view]
        require([*prior, side] in ([512], [512, 256]), "Duplicate or out-of-order read")
        prob = predict(frame, side)
        visits.append({"view": view, "frame": latest, **fingerprint(prob, side)})
        return prob

    available = {k: set(v) for k, v in entry["views"].items()}
    require(
        available == {view: {"file_id", "dwell_s", "sha256"} for view in expected},
        "Only short exposure menus are allowed",
    )
    if calibration is None:
        require(
            not (selective or check_before_purchase),
            "The training error cutoff requires calibration",
        )
        answer = measure(replay, charged, "sentinel")
    else:
        answer = stop.measure(
            replay,
            charged,
            calibration,
            limit_pp=5.0 if selective else None,
            check_before_purchase=check_before_purchase,
        )
    audit = answer.audit
    require(audit["passes"] == 3 * len(visits), "Incorrect pass count")
    result = {
        "roi": entry["roi"],
        "fold": entry["fold"],
        "ids": [entry["views"][v]["file_id"] for v in opened],
        "visits": visits,
        "fraction": answer.fraction,
        **audit,
    }
    if audit["issued"]:
        if answer.mask is None:
            raise ValueError("Missing issued mask")
        result["mask_sha256"] = mask_id(answer.mask)
    else:
        require(answer.mask is None and answer.fraction is None, "Withheld a visible report")
    return result, answer.mask


def verify_stage(root: Path) -> None:
    """Check all names, but defer the frame digests to the metered loader."""
    manifest = read_json(root / "inputs.json")
    files = {
        f.relative_to(root).as_posix(): f
        for f in root.rglob("*")
        if f.is_file() and f != root / "inputs.json" and "__pycache__" not in f.parts
    }
    require(files.keys() == manifest.keys(), "Missing or extra input in staged tree")
    for key, path in files.items():
        if not key.startswith("frames/"):
            require(sha(path) == manifest[key], "Changed reader input " + key)


def run(out: Path, device: str, *, rule: str = "sentinel") -> None:
    """Run a complete isolated experiment before consulting any outcomes.

    Args:
        out: A fresh folder for the decisions, issued masks and record of file access.
        device: PyTorch device for model inference.
        rule: Original grid alert or a training-only rule with or without refusal.
    """
    opens: list[int] = []

    def record(event: str, args: tuple[Any, ...]) -> None:
        """Track Python file opens for numbered frames throughout the staged execution."""
        if event == "open" and isinstance(args[0], str) and args[0].endswith(".npy"):
            path = Path(args[0])
            if path.parent == PAPER / "frames":
                opens.append(int(path.stem))

    sys.addaudithook(record)
    import fit  # noqa: PLC0415 - permit archived verification without a training environment
    import scale_predict  # noqa: PLC0415
    import torch  # noqa: PLC0415

    clock = time.monotonic()
    verify_stage(PAPER)
    require(rule in {"sentinel", "trained", "trained-selective", "trained-early"}, "Unknown rule")
    fitted = rule != "sentinel"
    donors = read_json(PAPER / "configs/calibration.json") if fitted else {}
    index = read_json(PAPER / "menu.json")
    entries = index["trials"]
    require(len(entries) == len({r["roi"] for r in entries}) == 133, "Incomplete replay")
    require(set(index["training"]) == {e["fold"] for e in entries} == set(FOLDS), "Wrong folds")
    fit.configure(1701)
    root = PAPER / "runs/scale-v1"
    out.mkdir(parents=True, exist_ok=False)
    issued = out / "issued"
    issued.mkdir()
    records: list[Row] = []
    for code in FOLDS:
        for side in (256, 512):
            ensure_fits(root, code, side, scale_predict.trial_path, set(index["training"][code]))
        nets = {s: scale_predict.models(root, code, s, device) for s in (256, 512)}

        def ensemble(frame: np.ndarray, side: int, *, active: dict[int, Any] = nets) -> np.ndarray:
            """Evaluate on the original intensity scale and average three fitted probabilities."""
            prob = scale_predict.predictions(active[side], frame, side, 0, device)
            return prob.mean(0, dtype=np.float64).astype(np.float32)

        for sample in entries:
            if sample["fold"] != code:
                continue
            require(len(opens) == sum(len(r["ids"]) for r in records), "Unexpected early read")
            cursor = len(opens)
            row, mask = acquire(
                sample,
                PAPER / "frames",
                ensemble,
                calibration=donors[code] if fitted else None,
                selective=rule in ("trained-selective", "trained-early"),
                check_before_purchase=rule == "trained-early",
            )
            require(opens[cursor:] == row["ids"], "File opens differ from paid observations")
            if mask is not None:
                (issued / (row["roi"] + ".bin")).write_bytes(np.packbits(mask).tobytes())
            records.append(row)
        del ensemble, nets
        print(code, len(records), "direct decisions", flush=True)
    require(opens == [i for r in records for i in r["ids"]], "Unpaid frame access")
    dump(out / "decisions.json", records)
    dump(
        out / "receipt.json",
        {
            "decisions": sha(out / "decisions.json"),
            "menu": sha(PAPER / "menu.json"),
            "inputs": sha(PAPER / "inputs.json"),
            "opened": opens,
            "source": sha(Path(__file__)),
            "policy": sha(PAPER / "src" / ("stop.py" if fitted else "scale_sentinel.py")),
            "rule": rule,
            "fits": sha(root / "fits.csv"),
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            "seconds": time.monotonic() - clock,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    cli.add_argument(
        "--rule",
        choices=("sentinel", "trained", "trained-selective", "trained-early"),
        default="sentinel",
    )
    args = cli.parse_args()
    run(args.out, args.device, rule=args.rule)
