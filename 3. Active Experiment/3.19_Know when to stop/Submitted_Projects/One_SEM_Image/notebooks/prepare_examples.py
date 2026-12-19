"""Export named NumPy arrays and a JSON index for the introductory notebook."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prediction_data import mask_bytes

ROOT = Path(__file__).resolve().parents[1]

EXAMPLES = {
    "starter": "Q980_9h_AC_Overview_Vilella__Helios_NanoLab__10000",
    "request": "AsCast_Detail_Nital__Helios_NanoLab__10000",
    "fusion": "Q980_9h_AC_Overview_Nital__Helios_NanoLab__10000",
    "uncertain": "Q980_0h_WC_Detail_Nital__Helios_NanoLab__10000",
    "cutoff": "Q980_0h_WC_Overview_Nital__Zeiss_Gemini__5000",
    "silent": "AsCast_Detail_Nital__Zeiss_Gemini__20000",
    "switch": "AsCast_Detail_Nital__Zeiss_Gemini__5000",
    "harm": "AsCast_Detail_Vilella__Helios_NanoLab__5000",
    "withhold": "Q980_9h_AC_Detail_Vilella__VEGA3_XMH__20000",
    "rescue": "Q980_9h_AC_Overview_Vilella__Zeiss_Gemini__5000",
    "conflict": "AsCast_Detail_Nital__VEGA3_XMH__5000",
}
Row = dict[str, Any]


def validate(flag: object, why: str) -> None:
    """Identify an inconsistent fold, exposure or mask while collecting examples."""
    if not flag:
        raise ValueError(why)


def folds(run: Path, episodes: list[Row], sides: tuple[int, ...]) -> list[Row]:
    """Gather the training membership for each grid, fold and seed.

    Args:
        run: Root of the matched resolution experiment.
        episodes: Acquisition records, including the 12 starter fields.
        sides: Training grids in this execution of the experiment.

    Returns:
        One row per fitted network with the held-out specimen and training IDs.

    Raises:
        ValueError: A schedule, fit or training set differs from the matched design.
    """
    ids = {
        e["specimen"]: {
            v["file_id"]
            for other in episodes
            if other["standard"] and other["specimen"] != e["specimen"]
            for v in other["views"].values()
        }
        for e in episodes
    }
    fits = []
    schedules: dict[tuple[str, int], np.ndarray] = {}
    for side, fold, seed in itertools.product(sides, ("01", "02", "12"), (1701, 1702, 1703)):
        root = run / f"side{side}" / f"aloe_pair-compact-train{fold}-s{seed}"
        receipt = json.loads((root / "complete.json").read_bytes())
        spec = receipt["trial"]
        schedule = np.load(root / "schedule.npy", allow_pickle=False)
        validate(schedule.shape == (384, 2, 6), "Expected two fields and four views per update")
        validate(
            np.array_equal(schedules.setdefault((fold, seed), schedule), schedule),
            "Schedule mismatch",
        )
        validate(
            spec["fold"] == fold
            and spec["seed"] == seed
            and spec["arm"] == "aloe_pair"
            and spec["pool"] == "compact"
            and int(spec["smoke_steps"]) == 0
            and receipt["initial_lr"]["updates"] == 384,
            "Unexpected fit",
        )
        train = spec["train_ids"]
        (held,) = [name for name, eligible in ids.items() if eligible == set(train)]
        validate(len(train) == 32, "Repeated training image")
        fits.append(
            {"grid": side, "held": held, "seed": seed, "train": train, "updates": len(schedule)}
        )
    return fits


def plans(*, starter: bool, native: bool = False) -> dict[str, tuple[int, list[str]]]:
    """Map each output mask to its grid and required paid images."""
    low = ["bse_low"]
    schedules = {"low": low, "both": [*low, "se_low"], "long": [*low, "bse_high"]}
    grid = (128, 256, 512) if starter else (256, 512)
    if native:
        grid = (512, 1024)
        schedules["se_only"] = [*low, "se_low"]
    paths = {f"{k}_{n}": (n, v) for n in grid for k, v in schedules.items()}
    if starter:
        for n in grid:
            for test, tile in ((128, 0), (256, 0), (512, 0), (1024, 0), (1024, 256), (1024, 512)):
                if test != n or tile:
                    paths[f"train_{n}_grid_{test}_tile_{tile}"] = (test, low)
    return paths


def masks(
    run: Path, cases: dict[str, Row], arrays: dict[str, np.ndarray], *, native: bool
) -> None:
    """Keep the repeat at 512 distinct from the original 512 readings.

    The native comparison has a single ledger containing both cohorts. For the
    small notebook, export only the twelve challenge fields from that run.
    """
    field = "matched" if native else "maps"
    prefix = "matched_" if native else ""
    for cohort in ("starter",) if native else ("starter", "stress"):
        ledger = run / ("predictions" if native else f"ledger-{cohort}")
        source = ledger / ("decisions.json" if native else "reports.json")
        outputs = json.loads(source.read_bytes())
        menu = plans(starter=cohort == "starter", native=native)
        for r in outputs:
            name = r["policy"]
            if r["seed"] or name not in menu:
                continue
            e = cases[r["case"]]
            if native and not e["standard"]:
                continue
            n, views = menu[name]
            paid = [e["views"][v] for v in views]
            validate(
                (cohort == "starter") == e["standard"]
                and r["accepted"]
                and r["roi"] == e["roi"]
                and r["specimen"] == e["specimen"]
                and r["requested"] == views
                and r["image_ids"] == [a["file_id"] for a in paid]
                and math.isclose(sum(a["dwell_s"] for a in paid) * 1e6 * 1024**2, r["cost_proxy"]),
                "Episode or invoice mismatch",
            )
            data = mask_bytes(ledger, r["mask"])
            stride = 1024 // n
            y = np.unpackbits(np.frombuffer(data, np.uint8)).reshape(1024, 1024)
            grid = y[::stride, ::stride]
            validate(
                name not in e[field]
                and np.array_equal(grid.repeat(stride, 0).repeat(stride, 1), y)
                and float(grid.mean()) == r["prediction_fraction"],
                "Unexpected mask or duplicate",
            )
            arrays[f"{e['identifier']}__{prefix}{name}"] = grid.astype(bool)
            e[field].append(name)
    for case in cases.values():
        if native and not case["standard"]:
            continue
        validate(
            set(case[field]) == plans(starter=case["standard"], native=native).keys(),
            "Incomplete mask set",
        )


def se_masks(cases: dict[str, Row], arrays: dict[str, np.ndarray]) -> None:
    """Verify both paid views, then append each SE-only readout under the same payment."""
    path = ROOT / "runs/scale-detectors"
    rows = csv.DictReader((path / "index.csv").read_text(encoding="utf-8").splitlines())
    with np.load(path / "decisions.npz", allow_pickle=False) as pack:
        masks_by_side = {side: pack[f"grid{side}"] for side in (256, 512)}
    for row in rows:
        case = cases[row["case"]]
        side = int(row["side"])
        key = f"se_{side}"
        payments = [case["views"][v] for v in ("bse_low", "se_low")]
        validate(
            key not in case["maps"]
            and [int(row[name]) for name in ("bse_id", "se_id")]
            == [v["file_id"] for v in payments]
            and math.isclose(
                sum(v["dwell_s"] for v in payments) * 1e6 * 1024**2, float(row["cost_proxy"])
            ),
            "Unmatched SE-only exposure",
        )
        # The three low bits store the BSE, SE and fused classifications.
        flags = masks_by_side[side][int(row["position"])]
        identifier = case["identifier"]
        validate(
            np.array_equal((flags & 1) != 0, arrays[f"{identifier}__low_{side}"])
            and np.array_equal((flags & 4) != 0, arrays[f"{identifier}__both_{side}"]),
            "The detector pair differs from the original measurements",
        )
        grid = (flags & 2) != 0
        arrays[f"{identifier}__{key}"] = grid
        case["maps"].append(key)
    validate(
        all({"se_256", "se_512"} <= set(e["maps"]) for e in cases.values()), "Missing SE view"
    )


def locations(cases: dict[str, Row], arrays: dict[str, np.ndarray]) -> None:
    """Verify both alternative placements at the midpoint and save their native masks."""
    root = ROOT / "runs/scale-centre"
    rows = csv.DictReader((root / "index.csv").read_text(encoding="utf-8").splitlines())
    seen: set[tuple[str, str]] = set()
    size = 1024**2 // 8
    for row in rows:
        path = row["path"]
        episode = cases[row["case"]]
        group = "both" if path == "both" else "low"
        validate(
            path in ("first", "both") and (row["case"], group) not in seen, "Unexpected midpoint"
        )
        data = zlib.decompress((root / "masks" / row["file"]).read_bytes())
        validate(len(data) == 9 * size, "Unexpected masks")
        blocks = np.frombuffer(data, dtype=np.uint8).reshape(9, size)
        a, b, centre, pooled = np.unpackbits(blocks[:4], axis=1).astype(bool)
        for actual, side in ((a, 256), (b, 512)):
            original = arrays[f"{episode['identifier']}__{group}_{side}"]
            stride = 1024 // side
            expanded = original.repeat(stride, 0).repeat(stride, 1)
            validate(np.array_equal(expanded, actual.reshape(1024, 1024)), "Mismatched inputs")
        dispute = a ^ b
        for key, mask in (("centre", centre), ("pooled", pooled)):
            validate(
                np.array_equal(mask[~dispute], a[~dispute])
                and mask.sum() * 2 == a.sum() + b.sum(),
                "Changed midpoint",
            )
            arrays[f"{episode['identifier']}__{group}_{key}"] = mask.reshape(1024, 1024)
        seen.add((row["case"], group))
    validate(seen == set(itertools.product(cases, ("low", "both"))), "Missing endpoints")


def export(dest: Path) -> None:
    """Build the examples from saved mask data and display thumbnails."""
    if dest.exists():
        raise FileExistsError(dest)
    data, run = ROOT / "study/data", ROOT / "runs/scale-v1"
    src = json.loads((data / "episodes.json").read_bytes())
    validate(len(src) == 133 and sum(x["standard"] for x in src) == 12, "Invalid sample")
    native = ROOT / "runs/native-v1"
    cases: dict[str, Row] = {e["identifier"]: {**e, "maps": [], "matched": []} for e in src}
    meta: Row = {
        "cases": cases,
        "fits": folds(run, src, (128, 256, 512)),
        "matched_fits": folds(native, src, (512, 1024)),
        "labels": sorted({e["roi"] for e in src}),
        "examples": EXAMPLES,
    }
    arrays: dict[str, np.ndarray] = {}
    for roi in meta["labels"]:
        f = f"starter/labels/{roi}.npy"
        mask = np.load(data / f, allow_pickle=False)
        validate(mask.dtype == np.bool_ and mask.shape == (1024, 1024), "Invalid reference mask")
        arrays[f"tracing__{roi}"] = mask
    validate(len(meta["labels"]) == 12, "Missing reference mask")
    # Thumbnails are for display. We always score the masks on the registered field.
    images = np.load(ROOT / "study/tutorial/thumbnails.npz", allow_pickle=False)
    for name in EXAMPLES.values():
        for view in ("bse_low", "se_low"):
            key = f"{name}__{view}"
            image = images[key]
            validate(image.shape == (256, 256) and image.dtype == np.uint8, "Unexpected frame")
            arrays[key] = image
    images.close()
    masks(run, cases, arrays, native=False)
    masks(native, cases, arrays, native=True)
    se_masks(cases, arrays)
    locations(cases, arrays)
    for case in cases.values():
        case["maps"].sort()
        case["matched"].sort()

    dest.mkdir(parents=True)
    np.savez_compressed(dest / "fields.npz", allow_pickle=False, **arrays)
    (dest / "observations.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"{len(cases)} observations, {len(arrays)} arrays")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "study/tutorial")
    export(parser.parse_args().out)
