"""v3 data: every labelled SE/BSE image of the full HCCI dataset, as extra training regions.

The starter uses 48 of the dataset's 774 labelled images (Helios NanoLab, 10 kV, central
1024 px crop). The full archive also holds the same three specimens imaged with four
microscopes (Helios NanoLab, Helios G4 PFIB, Zeiss Gemini, VEGA3) at 5, 10 and 20 kV.
This script turns each acquisition group (microscope x voltage x specimen x region type x
etching) into one training region with the same 4 view channels as v2:

  BSE (or ABS, angular backscatter) -> bse_low / bse_high
  SE (Everhart-Thornley)            -> se_low / se_high
  InLens                            -> not used (no matching view at test time)

No resampling. The dataset registers every acquisition of a physical region onto one
common frame (the Helios NanoLab frame) with one shared mask: for all 137 groups the
frame shape equals that region's Helios NanoLab frame shape, and the carbide fractions
agree. The metadata pixel size is the acquisition's, not the registered frame's, so
rescaling by it would shrink the other microscopes' images. The script checks the shape.

Images are prepared exactly like v2 (per-image 1st/99th percentile normalization, 2x2
mean pooling; label = pooled >= 0.5). Full frames are kept (no crop), so the extra images
add acquisition conditions and the area outside the starter's central crop, not new
regions. Only views whose mask equals the BSE-low mask are kept, and groups without a
low-dwell BSE image are skipped (v2 always starts from BSE low).

Which regions a fold may train on is decided in evaluate_v3.py: every region of the
held-out specimen is excluded, from every microscope and voltage.

Usage: python prepare_full.py HCCI.zip OUTDIR [--workers 8] [--max-groups N]
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import openpyxl
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "starter" / "src"))
from reliable_sem.core import normalize  # noqa: E402

CHANNEL = {"BSE": "bse", "ABS": "bse", "SE": "se"}
PREFER = {"BSE": 0, "ABS": 1, "SE": 0}  # BSE before ABS if a group has both
FRAME = {}  # (specimen, kind, etching) -> Helios NanoLab 10 kV frame shape
PALETTE = {(0, 0, 255), (0, 255, 255), (255, 0, 255), (135, 100, 65), (0, 255, 0),
           (255, 255, 0), (247, 148, 29)}


def half(a):
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    return a[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def read_metadata(z):
    wb = openpyxl.load_workbook(io.BytesIO(z.read("Metadata_All_Samples.xlsx")),
                                read_only=True, data_only=True)
    rows = iter(wb.active.values)
    head = list(next(rows))
    out = [dict(zip(head, r)) for r in rows if r[head.index("File Name")] is not None]
    wb.close()
    return out


def groups_from(meta):
    g = defaultdict(list)
    for r in meta:
        if r["Detector"] not in CHANNEL:
            continue
        key = (r["SEM"], int(r["Voltage"]), r["Sample"], r["Kind"], r["Etching"])
        g[key].append(r)
    return g


def load_pair(z, fid):
    with Image.open(io.BytesIO(z.read(f"Images/{fid}.png"))) as im:
        img = np.asarray(im.convert("L"))
    with Image.open(io.BytesIO(z.read(f"Masks/{fid}_Mask.png"))) as im:
        rgb = np.asarray(im.convert("RGB"))
    if img.shape != rgb.shape[:2]:
        raise ValueError(f"{fid}: image/mask frame mismatch")
    packed = (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) | rgb[..., 2]
    allowed = {(r << 16) | (g << 8) | b for r, g, b in PALETTE}
    if not set(np.unique(packed)) <= allowed:
        raise ValueError(f"{fid}: unknown annotation colors")
    return img, packed


def process_group(args):
    zpath, key, rows, frame = args
    sem, volt, sample, kind, etch = key
    names = {r["File Name"] for r in rows}
    with zipfile.ZipFile(zpath) as z:
        present = set(z.namelist())
        rows = [r for r in rows if f"Images/{r['File Name']}.png" in present
                and f"Masks/{r['File Name']}_Mask.png" in present]
        chosen = {}
        for r in sorted(rows, key=lambda r: PREFER[r["Detector"]]):
            view = f"{CHANNEL[r['Detector']]}_{r['Dwell Time cat']}"
            chosen.setdefault(view, r)
        if "bse_low" not in chosen:
            return dict(key=list(key), skipped="no BSE-low image", files=sorted(names))
        pairs = {v: load_pair(z, r["File Name"]) for v, r in chosen.items()}
    ref = pairs["bse_low"][1]
    dropped = [v for v, (_, m) in pairs.items() if not np.array_equal(m, ref)]
    pairs = {v: p for v, p in pairs.items() if v not in dropped}
    px_nm = float(chosen["bse_low"]["Pixel Size"]) * 1e9  # acquisition, kept as info
    if frame is not None and tuple(ref.shape) != frame:
        raise ValueError(f"{key}: frame {ref.shape} != registered frame {frame}")
    label = half((ref == ((255 << 16) | 255)).astype(np.float32)) >= 0.5
    views = {v: half(normalize(img)).astype(np.float16) for v, (img, _) in pairs.items()}
    rid = "__".join([sem.replace(" ", ""), f"{volt // 1000}kV", sample, kind, etch])
    return dict(key=list(key), region=rid, specimen=sample, kind=kind, sem=sem,
                voltage=volt, views=sorted(views), dropped_views=dropped,
                file_ids={v: int(chosen[v]["File Name"]) for v in views},
                acquisition_pixel_nm=px_nm, shape_half=list(label.shape),
                fraction=float(label.mean()), arrays=(views, label))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-groups", type=int, default=0, help="smoke test only")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.archive) as z:
        meta = read_metadata(z)
        names = set(z.namelist())
        for r in meta:  # registered frame per region: the starter's own source images
            if r["SEM"] == "Helios NanoLab" and int(r["Voltage"]) == 10000 and r["Detector"] == "BSE" \
                    and r["Dwell Time cat"] == "low" and f"Images/{r['File Name']}.png" in names:
                with Image.open(io.BytesIO(z.read(f"Images/{r['File Name']}.png"))) as im:
                    FRAME[(r["Sample"], r["Kind"], r["Etching"])] = (im.height, im.width)
    print(f"registered frames for {len(FRAME)} regions", flush=True)
    groups = sorted(groups_from(meta).items())
    if a.max_groups:
        groups = groups[: a.max_groups]
    print(f"{len(meta)} metadata rows, {len(groups)} SE/BSE acquisition groups", flush=True)
    index, skipped = [], []
    with ProcessPoolExecutor(a.workers) as pool:
        for i, res in enumerate(pool.map(process_group,
                                         [(a.archive, k, v, FRAME.get((k[2], k[3], k[4]))) for k, v in groups]), 1):
            if "skipped" in res:
                skipped.append(res)
                print(f"[{i}/{len(groups)}] skip {res['key']}: {res['skipped']}", flush=True)
                continue
            views, label = res.pop("arrays")
            np.savez_compressed(a.out / f"{res['region']}.npz", label=label,
                                **{v: x for v, x in views.items()})
            index.append(res)
            print(f"[{i}/{len(groups)}] {res['region']} views={res['views']} "
                  f"half={res['shape_half']} carbide={res['fraction']:.3f}", flush=True)
    (a.out / "index.json").write_text(json.dumps(
        dict(source="HCCI SEM dataset v1, Zenodo 21931379 (CC BY 4.0)",
             registered_frames={"__".join(k): list(v) for k, v in FRAME.items()},
             regions=index, skipped=skipped), indent=1) + "\n")
    print(f"wrote {len(index)} regions, skipped {len(skipped)} -> {a.out}")


if __name__ == "__main__":
    main()
