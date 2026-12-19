"""Assemble a clean, label-free microscope replay, optionally omitting every declined image."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from common import DATA, PAPER, dump, read_csv, read_json, require, samples, sha, training_rows

INPUTS = PAPER / "study/scale-direct/inputs"


PUBLIC = (
    "area_objective common compact_data controller decision field_replay fit "
    "integrity measure network numerics observe placement random_control "
    "scale_fit scale_instrument scale_live scale_map scale_predict "
    "scale_sentinel scale_workflow score stop strict_quadrants trials"
)
STUB = Path("runs/scale-v1")
Row = dict[str, Any]


def menu(info: Row) -> Row:
    """Replace field names and operating conditions with anonymous replay tokens."""
    inventory = read_csv(DATA / "inventory.csv")
    ids = {int(i["image_id"]): i for i in inventory}
    training = {
        f: sorted(int(r["image_id"]) for r in training_rows(inventory, f, "compact"))
        for f in ("01", "02", "12")
    }
    trials = []
    for i, entry in enumerate(info["trials"]):
        fold = entry["fold"]
        views = {}
        for view in ("bse_low", "se_low"):
            v = entry["views"][view]
            key = int(v["file_id"])
            row = ids[key]
            require(
                key not in training[fold]
                and row["sample"] == entry["specimen"]
                and row["sample"] not in samples(fold)
                and row["roi"] == entry["roi"]
                and f"{row['detector'].lower()}_{row['dwell']}" == view
                and float(row["dwell_s"]) == float(v["dwell_s"]),
                "A held-out view is misassigned",
            )
            views[view] = {
                "file_id": key,
                "dwell_s": v["dwell_s"],
                "sha256": info["files"][f"frames/{key}.npy"],
            }
        trials.append(
            {"roi": f"R{i:03d}", "fold": fold, "views": views, "crop_yxhw": [0, 0, 1024, 1024]}
        )
    require(
        len(trials) == 133
        and len({v["file_id"] for t in trials for v in t["views"].values()}) == 266,
        "Incomplete acquisition library",
    )
    return {"training": training, "trials": trials}


def paid_only(config: Row, first: Path) -> set[int]:
    """Get requested IDs from a sealed run. Never copy a decision into the new workspace."""
    log = first / "decisions.json"
    proof = read_json(first / "receipt.json")
    require(sha(log) == proof["decisions"], "Decision file differs from the first pass")
    rows = read_json(log)
    paid = {r["roi"]: r["ids"] for r in rows}
    require(len(paid) == len(rows) == len(config["trials"]), "Missing or duplicate reports")
    for e in config["trials"]:
        requested = paid[e["roi"]]
        both = [e["views"][v]["file_id"] for v in ("bse_low", "se_low")]
        require(requested in (both[:1], both), "Cross-case request or reversed detector order")
    return {i for ids in paid.values() for i in ids}


def prepare(
    dest: Path,
    fits: Path,
    first: Path | None,
    *,
    images: Path = DATA / "images.npy",
    trained: bool = False,
) -> None:
    """Prepare a separate input tree for a direct, label-free replay.

    Args:
        dest: New folder for the instrument inputs.
        fits: Directory with the original 256 and 512 fits.
        first: Optional completed replay identifying the purchased frames.
        images: Full array of registered crops in inventory order.
        trained: Supply the compact fitted thresholds and empirical errors.
    """
    require(not dest.exists(), "Use a new workspace for the paid observations")
    inventory = read_json(INPUTS / "inventory.json")
    config = menu(inventory)
    keep = paid_only(config, first) if first is not None else None
    if not images.is_file():
        raise FileNotFoundError("Pass the complete registered array via --images.")
    source_images = np.load(images, mmap_mode="r", allow_pickle=False)
    (dest / "frames").mkdir(parents=True)
    for trial in inventory["trials"]:
        for view in trial["views"].values():
            key = int(view["file_id"])
            if keep is not None and key not in keep:
                continue
            frame = f"frames/{key}.npy"
            np.save(dest / frame, source_images[view["row"]], allow_pickle=False)
            require(sha(dest / frame) == inventory["files"][frame], "Unexpected crop")
    dump(dest / "menu.json", config)
    if first is not None:
        require(
            sha(dest / "menu.json") == read_json(first / "receipt.json")["menu"], "Menus changed"
        )
    files = [PAPER / "src" / (name + ".py") for name in PUBLIC.split()]
    files.extend([PAPER / "configs/train.json", PAPER / "configs/scale-v1.json"])
    for source in ("vendor/models", "vendor/starter/src/reliable_sem"):
        files.extend((PAPER / source).glob("*.py"))
    for source_file in files:
        target = dest / source_file.relative_to(PAPER)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_file, target)
    if trained:
        rules = read_json(PAPER / "study/follow-up/calibration/rules.json")
        for fold, record in rules.items():
            require(set(record["starter"]["specimens"]) == samples(fold), "Wrong donor fold")
        dump(dest / "configs/calibration.json", {f: r["starter"] for f, r in rules.items()})
    fitted = dest / STUB
    fitted.mkdir(parents=True)
    for name in ("fits.csv", "complete.json"):
        shutil.copyfile(fits / name, fitted / name)
    for f in config["training"]:
        for side in (256, 512):
            for seed in (1701, 1702, 1703):
                path = Path(f"side{side}") / f"aloe_pair-compact-train{f}-s{seed}"
                (fitted / path).mkdir(parents=True)
                for name in ("weights.safetensors", "complete.json"):
                    shutil.copyfile(fits / path / name, fitted / path / name)
    ledger = {
        f.relative_to(dest).as_posix(): sha(f) for f in sorted(dest.rglob("*")) if f.is_file()
    }
    dump(dest / "inputs.json", ledger)
    print(
        "prepared",
        sum(k.startswith("frames/") for k in ledger),
        "short frames",
        sum(k.endswith(".safetensors") for k in ledger),
        "models",
        sha(dest / "inputs.json"),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--images", type=Path, default=DATA / "images.npy")
    cli.add_argument("--fits", type=Path, default=PAPER / STUB)
    cli.add_argument("--paid-only", type=Path)
    cli.add_argument("--trained", action="store_true", help="Include the training-only rule")
    args = cli.parse_args()
    prepare(args.out, args.fits, args.paid_only, images=args.images, trained=args.trained)
