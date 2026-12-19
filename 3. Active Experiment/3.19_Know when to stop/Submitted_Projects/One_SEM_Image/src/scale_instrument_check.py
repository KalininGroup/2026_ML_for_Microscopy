"""Verify the sealed weight-only runs against every visited operator map, then score."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from common import PAPER, dump, read_csv, read_json, require, sha, table
from scale_instrument_stage import STUB, menu

ACTIONS = PAPER / "study/scale-v1/sentinel/actions.csv"

ROOT = PAPER / "study/scale-direct"

N = 1024**2
Row = dict[str, Any]
Read = Callable[[str], bytes]


@contextmanager
def open_observations(folder: Path, export: Path | None) -> Iterator[tuple[Row, Read]]:
    """Read the archived inputs of the two direct inference runs.

    Args:
        folder: Directory of the arrays visited in the two direct runs.
        export: Optional new directory for the requested inputs.

    Yields:
        The original inventory and a reader that verifies each array before use.
    """
    if not folder.exists():
        folder = ROOT / "inputs"
    raw = (folder / "inventory.json").read_bytes()
    info = json.loads(raw)
    require(bool(info.get("files")), "Missing image inventory")
    if export is not None:
        export.mkdir(parents=True)
        (export / "inventory.json").write_bytes(raw)

    def read(name: str) -> bytes:
        """Check each observation when the replay requests it."""
        expected = info["files"][name]
        data = (folder / name).read_bytes()
        require(hashlib.sha256(data).hexdigest() == expected, "Changed observation " + name)
        if export is not None:
            target = export / name
            if not target.exists():
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(data)
        return data

    yield info, read


def validate_receipt(root: Path, run: str) -> dict[str, str]:
    """Recover the input list and check the provenance of the two training grids."""
    path = root / run
    seal = read_json(path / "receipt.json")
    require(
        seal["inputs"] == sha(path / "inputs.json")
        and seal["menu"] == sha(root / "menu.json")
        and seal["decisions"] == sha(path / "decisions.json")
        and seal["fits"] == sha(PAPER / STUB / "fits.csv"),
        "Inconsistent direct receipt",
    )
    inputs: dict[str, str] = read_json(path / "inputs.json")
    expected = set()
    for r in read_csv(PAPER / STUB / "fits.csv"):
        if r["side"] in ("256", "512") and len(r["train"]) == 2:
            name = f"aloe_pair-compact-train{r['train']}-s{r['seed']}"
            folder = f"{STUB.as_posix()}/side{r['side']}/{name}"
            w = folder + "/weights.safetensors"
            record = folder + "/complete.json"
            expected.add(w)
            require(
                inputs[w] == r["checkpoint_sha256"] and inputs[record] == r["receipt_sha256"],
                "Changed checkpoint",
            )
    require(
        len(expected) == 18 and {f for f in inputs if f.endswith(".safetensors")} == expected,
        "Incomplete weights",
    )
    for f in inputs:
        if f not in expected and not f.startswith("frames/"):
            source = root / f if f == "menu.json" else PAPER / f
            require(
                source.resolve().is_relative_to(PAPER) or source == root / "menu.json",
                "Unexpected input path",
            )
    return inputs


def collect(trials: list[Row], root: Path) -> list[Row]:
    """Match both runs to the earlier score-free decision ledger before opening any labels."""
    first = validate_receipt(root, "full")
    second = validate_receipt(root, "paid")
    require(
        sha(root / "full/decisions.json") == sha(root / "paid/decisions.json"),
        "A declined image or prediction changed a decision",
    )
    rows: list[Row] = read_json(root / "full/decisions.json")
    for folder in ("full", "paid"):
        receipt = read_json(root / folder / "receipt.json")
        require(
            receipt["opened"] == [i for row in rows for i in row["ids"]],
            "Opened files differ from requests",
        )

    old = {
        x["case"]: x
        for x in read_csv(ACTIONS)
        if x["library"] == "compact" and x["rule"] == "sentinel"
    }
    require(
        len(rows) == len(old) == len({r["roi"] for r in rows}) == len(trials) == 133,
        "Missing field decision",
    )
    paid: set[str] = set()
    for r in rows:
        number = int(r["roi"][1:])
        t = trials[number]
        anchor = old[t["identifier"]]
        require(
            r["roi"] == f"R{number:03d}"
            and r["fold"] == t["fold"]
            and all(
                str(r[k]) == anchor[k]
                for k in (
                    "fold",
                    "initial512",
                    "final512",
                    "reason",
                    "final_reason",
                    "purchased",
                    "issued",
                    "blocked",
                    "passes",
                    "reads",
                    "rule",
                )
            )
            and ";".join(r["requests"]) == anchor["views"]
            and ";".join(map(str, r["ids"])) == anchor["ids"]
            and r["ids"] == [t["views"][v]["file_id"] for v in r["requests"]]
            and sum(Decimal(str(t["views"][v]["dwell_s"])) * 1_000_000 for v in r["requests"])
            == Decimal(anchor["paid_us"])
            and r["dwell_us_per_pixel"] == r["cost_proxy"] / N
            and r["cost_proxy"] == sum(t["views"][v]["dwell_s"] * 1e6 * N for v in r["requests"])
            and r["reads"] == ";".join(f"{z['view']}/{z['side']}" for z in r["visits"]),
            "Action mismatch for " + r["roi"],
        )
        paid.update(f"frames/{i}.npy" for i in r["ids"])
    frames = {f for f in first if f.startswith("frames/")}
    all_frames = {
        f"frames/{v['file_id']}.npy": v["sha256"]
        for t in read_json(root / "menu.json")["trials"]
        for v in t["views"].values()
    }
    require(all_frames == {f: first[f] for f in frames}, "Different input crops")
    require(
        len(frames) == 266
        and len(paid) == 155
        and paid.issubset(frames)
        and second == {k: v for k, v in first.items() if k not in frames - paid},
        "Unexpected files in the paid-only run",
    )
    return rows


def replay_map(read: Read, t: Row, r: Row, root: Path) -> int:
    """Check pixels and hashes against the cached outputs, including suppressed decisions."""
    delivered = None
    differences = 0
    for v in r["visits"]:
        ident = t["views"][v["view"]]["file_id"]
        frame = np.load(io.BytesIO(read(f"frames/{ident}.npy")), allow_pickle=False)
        image = hashlib.sha256(frame.tobytes()).hexdigest()
        k = v["side"]
        require(image == v["frame"] and k in (256, 512), "Frame mismatch")
        prob = np.load(io.BytesIO(read(f"scores/{t['fold']}/{image}-{k}.npy")), allow_pickle=False)
        differences += int(hashlib.sha256(prob.tobytes()).hexdigest() != v["probability"])
        hard = (prob >= 0.5).repeat(1024 // k, 0).repeat(1024 // k, 1)
        packed = np.packbits(hard).tobytes()
        require(
            int(hard.sum()) == v["pixels"] and hashlib.sha256(packed).hexdigest() == v["mask"],
            "Observed mask differs from cache",
        )
        if k == 512:
            delivered = packed
    target = root / "issued" / (r["roi"] + ".bin")
    if r["issued"]:
        require(
            target.read_bytes() == delivered
            and sha(target) == r["mask_sha256"]
            and r["fraction"] == r["final512"] / N,
            "Incorrect reported mask",
        )
    else:
        require(
            not target.exists() and r["fraction"] is None and "mask_sha256" not in r,
            "Exposed a withheld report",
        )
    return differences


def benchmark(read: Read, trials: list[Row], rows: list[Row], root: Path) -> list[Row]:
    """Reveal each reference only after all masks and logged charges agree."""
    results = []
    for r in rows:
        t = trials[int(r["roi"][1:])]
        ref = np.load(io.BytesIO(read(f"reference/{t['roi']}.npy")), allow_pickle=False)
        truth = int(ref.sum())
        before = 100 * abs(r["initial512"] - truth) / N
        after = 100 * abs(r["final512"] - truth) / N
        iou = None
        if r["issued"]:
            packed = (root / "issued" / (r["roi"] + ".bin")).read_bytes()
            mask = np.unpackbits(np.frombuffer(packed, dtype=np.uint8)).reshape(ref.shape) != 0
            iou = int((mask & ref).sum()) / int((mask | ref).sum())
        results.append(
            {
                "case": t["identifier"],
                "sample": t["specimen"],
                "field": t["roi"],
                "starter": t["standard"],
                "id": r["roi"],
                "bought": r["purchased"],
                "dwell": r["dwell_us_per_pixel"],
                "issued": r["issued"],
                "passes": r["passes"],
                "first_error": before,
                "forced_error": after,
                "error": after if r["issued"] else None,
                "wrong": int(r["issued"] and after > 5),
                "iou": iou,
            }
        )
    return results


def statistics(rows: list[Row]) -> Row:
    """Summarise matched observations without giving well-sampled fields extra weight."""
    issued = [r for r in rows if r["issued"]]
    require(bool(issued), "No reports")

    def mean(col: str, subset: list[Row]) -> float:
        """Give each distinct tracing equal weight in the reported mean."""
        return fmean(
            fmean(r[col] for r in subset if r["field"] == field)
            for field in sorted({r["field"] for r in subset})
        )

    wrong = sum(r["wrong"] for r in rows)
    return {
        "attempts": len(rows),
        "issued": len(issued),
        "purchases": sum(r["bought"] for r in rows),
        "initial_miss": sum(r["first_error"] > 5 for r in rows),
        "repaired": sum(r["first_error"] > 5 >= r["forced_error"] for r in rows),
        "introduced": sum(r["forced_error"] > 5 >= r["first_error"] for r in rows),
        "forced_miss": sum(r["forced_error"] > 5 for r in rows),
        "wrong": wrong,
        "coverage": len(issued) / len(rows),
        "per_attempt": wrong / len(rows),
        "per_report": wrong / len(issued),
        "mae": mean("error", issued),
        "forced_mae": mean("forced_error", rows),
        "iou": mean("iou", issued),
        "dwell": mean("dwell", rows),
    }


def verify(root: Path, dest: Path, *, export: Path | None = None) -> None:
    """Recompute the decisions and both wrong-stop rates from verified arrays.

    Args:
        root: Evidence from the two direct runs.
        dest: New directory for the recomputed field scores and summary.
        export: Optionally copy the original arrays used in the audit to a new directory.
    """
    require(not dest.exists(), "Need a new folder for the scores")
    with open_observations(root / "inputs", export) as (info, read):
        trials = info["trials"]
        require(menu(info) == read_json(root / "menu.json"), "Menu mismatch")
        rows = collect(trials, root)
        require(
            {f.name for f in (root / "issued").iterdir()}
            == {r["roi"] + ".bin" for r in rows if r["issued"]},
            "Incorrect mask inventory",
        )
        changed = sum(replay_map(read, trials[int(r["roi"][1:])], r, root) for r in rows)
        visits = Counter(f"{v['view']}/{v['side']}" for r in rows for v in r["visits"])
        require(
            visits == {"bse_low/512": 133, "bse_low/256": 123, "se_low/512": 22, "se_low/256": 21},
            "Changed pass count",
        )
        outcomes = benchmark(read, trials, rows, root)
    summary = {
        "full": sha(root / "full/receipt.json"),
        "paid": sha(root / "paid/receipt.json"),
        "decisions": sha(root / "full/decisions.json"),
        "visits": dict(visits),
        "network_passes": sum(r["passes"] for r in rows),
        "unchanged_masks": visits.total(),
        "map_float_differences": changed,
        "issued": sum(r["issued"] for r in rows),
        "exposures": sum(len(r["ids"]) for r in rows),
    }
    for starter, label in ((True, "starter"), (False, "additional")):
        subset = [r for r in outcomes if r["starter"] == starter]
        summary[label] = statistics(subset)
        for specimen in sorted({r["sample"] for r in subset}):
            summary[label + "_" + specimen] = statistics(
                [r for r in subset if r["sample"] == specimen]
            )
    dest.mkdir(parents=True)
    table(dest / "fields.csv", outcomes)
    summary["scores"] = sha(dest / "fields.csv")
    dump(dest / "result.json", summary)
    print("Network maps with any float difference", changed, dict(visits))
    print("Starter", summary["starter"])
    print("Additional", summary["additional"])


def deposit(first: Path, second: Path, full: Path, paid: Path, dest: Path) -> None:
    """Collect the two sealed runs and a single set of their identical issued masks."""
    require(not dest.exists(), "Use a fresh destination")
    require(
        sha(first / "decisions.json") == sha(second / "decisions.json")
        and sha(full / "menu.json") == sha(paid / "menu.json"),
        "Inconsistent replays",
    )
    hashes = {p.name: sha(p) for p in (first / "issued").iterdir()}
    require(
        hashes == {p.name: sha(p) for p in (second / "issued").iterdir()} and len(hashes) == 132,
        "Unequal issued results",
    )
    dest.mkdir(parents=True)
    shutil.copyfile(full / "menu.json", dest / "menu.json")
    shutil.copytree(first / "issued", dest / "issued")
    for run, tree, folder in ((first, full, "full"), (second, paid, "paid")):
        d = dest / folder
        d.mkdir()
        shutil.copyfile(tree / "inputs.json", d / "inputs.json")
        for file in ("decisions.json", "receipt.json"):
            shutil.copyfile(run / file, d / file)
    verify(dest, dest / "score")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--evidence", type=Path, default=ROOT)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--deposit", nargs=4, type=Path, metavar=("FIRST", "SECOND", "FULL", "PAID"))
    mode.add_argument("--export-inputs", type=Path, help="Copy only the arrays used in this audit")
    args = cli.parse_args()
    if args.deposit is None:
        verify(args.evidence, args.out, export=args.export_inputs)
    else:
        a, b, left, right = args.deposit
        deposit(a, b, left, right, args.out)
