"""Crop the starter fields and tabulate training membership and dwell."""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl  # type: ignore[import-untyped]  # The project pins openpyxl without stubs.
from common import (
    DATA,
    FOLDS,
    PAPER,
    STARTER,
    VIEWS,
    dump,
    read_csv,
    read_json,
    require,
    sha,
    table,
    training_rows,
)
from PIL import Image

sys.path.insert(0, str(STARTER / "src"))
from reliable_sem.download import prepare, verify_metadata


def build(root: Path, dest: Path, *, compact: bool) -> None:
    """Rebuild the central crop and inventories directly from the released PNGs.

    Args:
        root: Directory with Images, Masks, and the original metadata.
        dest: New directory for the cropped images, masks and specimen splits.
        compact: Read just the 48 challenge images and their masks.

    Raises:
        ValueError: A file, label, crop, grouping or input checksum differs.
    """
    base = PAPER / "configs/frames.csv"
    sel = STARTER / "data/selection.csv"

    selection = read_csv(sel)
    source = {r["file_id"]: r for r in selection}
    require(len(source) == len(selection) == 48, "Starter selection")
    wbpath = next(
        (
            p
            for p in (
                root / "Metadata/Metadata_All_Samples_Dwell_cat.xlsx",
                root / "Metadata_All_Samples.xlsx",
                root / "Metadata/Metadata_All_Samples.xlsx",
            )
            if p.is_file()
        ),
        None,
    )
    if wbpath is None:
        raise FileNotFoundError("Cannot locate HCCI workbook")
    wb = openpyxl.load_workbook(wbpath, read_only=True, data_only=True)
    records = iter(wb.active.values)
    headers = next(records)
    meta = {str(r[0]): dict(zip(headers, r, strict=True)) for r in records if r[0] is not None}
    wb.close()
    if "Dwell Time cat" in headers:
        verify_metadata(wbpath.read_bytes(), selection)
    frames = [r for r in read_csv(base) if not compact or r["image_id"] in source]
    require(len(frames) == (48 if compact else 774), "Unexpected images")
    dest.mkdir(parents=True, exist_ok=False)
    prepare(root, dest / "starter", selection, crop=1024)
    images = np.lib.format.open_memmap(
        dest / "images.npy", mode="w+", dtype="uint8", shape=(len(frames), 1024, 1024)
    )
    labels = np.zeros((12, 1024, 1024), np.uint8)
    mask_ids: dict[int, str] = {}
    out = []
    for row, frame in enumerate(frames):
        fid = frame["image_id"]
        rec = meta[fid]
        sid = int(frame["stack"])
        roi = "_".join(frame[k] for k in ("sample", "kind", "etch"))
        require(
            roi == "_".join(rec[k] for k in ("Sample", "Kind", "Etching"))
            and frame["sem"] == rec["SEM"]
            and frame["detector"] == rec["Detector"]
            and int(frame["voltage"]) == int(rec["Voltage"])
            and rec.get("Dwell Time cat", frame["dwell"]) == frame["dwell"],
            f"Metadata: {fid}",
        )
        image = root / frame["image_path"]
        mask = root / frame["mask_path"]

        x, y = int(frame["crop_x"]), int(frame["crop_y"])
        box = (x, y, x + 1024, y + 1024)
        with Image.open(image) as im:
            require(((im.width - 1024) // 2, (im.height - 1024) // 2) == (x, y), f"Crop: {fid}")
            pixels = np.asarray(im.crop(box).convert("RGBA"))
            require(
                bool(
                    (pixels[..., 3] == 255).all()
                    and (pixels[..., 1] == pixels[..., 0]).all()
                    and (pixels[..., 2] == pixels[..., 0]).all()
                ),
                f"Opacity or grey: {fid}",
            )
            images[row] = pixels[..., 0]
        if mask_ids.get(sid) != frame["mask_sha256"]:
            with Image.open(mask) as im:
                ref = np.all(
                    np.array(im.crop(box).convert("RGB")) == np.array([255, 0, 255], np.uint8),
                    axis=-1,
                )
            if sid in mask_ids:
                require(np.array_equal(ref, labels[sid]), "Conflicting reference")
            labels[sid] = ref
            mask_ids[sid] = frame["mask_sha256"]
        dwell = float(rec["Dwell Time"])
        if fid in source:
            entry = source[fid]
            require(
                entry["roi"] == roi
                and entry["view"] == frame["detector"].lower() + "_" + frame["dwell"]
                and abs(dwell - float(entry["dwell_s"])) < 1e-12
                and frame["sem"] == "Helios NanoLab"
                and int(frame["voltage"]) == 10000,
                f"Official views: {fid}",
            )
            official = dest / "starter"
            require(
                np.array_equal(
                    np.load(official / f"images/{roi}__{entry['view']}.npy"), images[row]
                )
                and np.array_equal(np.load(official / f"labels/{roi}.npy"), labels[sid]),
                "Starter mismatch",
            )
        out.append(
            {**frame, "row": row, "dwell_s": dwell, "roi": roi, "compact": int(fid in source)}
        )
        if row % 150 == 0:
            print(f"Verified {row + 1}/{len(frames)} images", flush=True)
    images.flush()
    del images
    require(len(mask_ids) == 12, "Invalid tracing count")
    np.save(dest / "masks.npy", labels)
    table(dest / "inventory.csv", out)
    inv = read_csv(dest / "inventory.csv")
    groups = episodes(inv)
    require(sum(e["standard"] for e in groups) == 12, "Invalid official episodes")
    dump(dest / "episodes.json", groups)
    splitrows: list[dict[str, Any]] = []
    for pool in ["compact"] if compact else ["compact", "expanded"]:
        for fold in FOLDS:
            splitrows.extend(
                {
                    "pool": pool,
                    "training_specimens": fold,
                    "sample": r["sample"],
                    "field": r["roi"],
                    "image_id": r["image_id"],
                    "is_extra": 1 - int(r["compact"]),
                }
                for r in training_rows(inv, fold, pool)
            )
    table(dest / "train.csv", splitrows)
    if not compact:
        table(
            dest / "extra_images.csv",
            [r for r in splitrows if r["is_extra"] and len(r["training_specimens"]) == 2],
        )
    pin = {p.relative_to(dest).as_posix(): sha(p) for p in dest.rglob("*") if p.is_file()}
    dump(
        dest / "manifest.json",
        {
            "outputs": pin,
            "inputs": {
                "catalogue": sha(base),
                "workbook": sha(wbpath),
                "selection": sha(sel),
                "source": sha(Path(__file__)),
            },
            "training_images": len(out),
            "episodes": len(groups),
            "reference": "central 1024x1024 magenta pixels",
            "class": "EutecticCarbides_all",
            "source": read_json(STARTER / "data/source.json"),
        },
    )
    print(f"Verified {len(out)} images, {len(groups)} four-view settings incl 12 official.")


def episodes(inv: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Retain complete and unambiguous detector by dwell sets on the same field."""
    cases: dict[tuple[str, ...], list[dict[str, str]]] = collections.defaultdict(list)
    for r in inv:
        if r["detector"] in ("SE", "BSE"):
            cases[(r["roi"], r["sem"], r["voltage"])].append(r)
    result = []
    for (roi, sem, voltage), rs in sorted(cases.items()):
        obs = {r["detector"].lower() + "_" + r["dwell"]: r for r in rs}
        if len(rs) != 4 or set(obs) != set(VIEWS):
            continue
        require(
            len({(r["stack"], r["sample"], r["width"], r["height"]) for r in rs}) == 1,
            "Field mismatch",
        )
        r = rs[0]
        standard = all(int(m["compact"]) for m in rs)
        require(standard or not any(int(m["compact"]) for m in rs), "Mixed official inputs")
        result.append(
            {
                "roi": roi,
                "specimen": r["sample"],
                "stack": int(r["stack"]),
                "identifier": roi + "__" + sem.replace(" ", "_") + "__" + voltage,
                "standard": standard,
                "sem": sem,
                "voltage": int(voltage),
                "crop_yxhw": [int(r["crop_y"]), int(r["crop_x"]), 1024, 1024],
                "views": {
                    k: {
                        "file_id": int(v["image_id"]),
                        "row": int(v["row"]),
                        "dwell_s": float(v["dwell_s"]),
                    }
                    for k, v in obs.items()
                },
            }
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/HCCI_Dataset_FIN"))
    parser.add_argument("--dest", type=Path, default=DATA)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    build(args.root, args.dest, compact=args.compact)
