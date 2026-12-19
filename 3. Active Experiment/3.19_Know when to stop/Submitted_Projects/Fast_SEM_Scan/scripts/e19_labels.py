"""Read E19 label exports from tools/label_new_metal/index.html, save the masks, compare people.

Usage:
    python scripts/e19_labels.py write EXPORT.json [--include-undone] [--force]
                                 [--labels-dir data/e19/labels] [--sha-log logs/e19_labels_sha256.txt]
    python scripts/e19_labels.py compare A.json B.json [--include-undone] [--out CSV]
    python scripts/e19_labels.py check EXPORT.json          (read and verify only, writes nothing)

Export format "michack3-e19-labels/v1" (the same text is in the CODEC block of
tools/label_new_metal/template.html):
    one record per image with id (img1..img8), name (Image 1..8), image_sha256 (SHA-256 of the
    prepared PNG the labels belong to), done, active_seconds, counts, mask_crc32, mask_sha256 and
    "rle": the height x width uint8 mask (0 none, 1 carbide, 2 shell, 3 unsure) flattened row by
    row (row 0 first, left to right) as a flat list [value, length, value, length, ...] with
    lengths > 0 summing to height * width ("mask_encoding": "rle-value-length-rowmajor").

Every mask is rebuilt exactly and checked against its pixel counts, CRC-32 and (if present)
SHA-256; an export whose image hash does not match results/e19_new_metal/prepared.csv (or the
PNG on disk) is refused. Only images marked done count unless --include-undone is given.

write: masks go to data/e19/labels/<labeller>/<prepared stem>__labels.png (grey PNG, pixel
values 0..3), with a copy of the export and labels_meta.json; SHA-256 sums are appended to
logs/e19_labels_sha256.txt. An existing folder for the same labeller is never overwritten
without --force (the reference is the first complete set by the named labeller).

compare: per image that both people finished, the reference fraction (carbide + shell) and the
carbide-only fraction for each person, their difference in percentage points and the IoU. Pixels
either person marked unsure are left out of both fractions and the IoU.
"""
import argparse
import csv
import hashlib
import json
import re
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PREPARED_CSV = ROOT / "results" / "e19_new_metal" / "prepared.csv"
LABELS_DIR = ROOT / "data" / "e19" / "labels"
SHA_LOG = ROOT / "logs" / "e19_labels_sha256.txt"
FORMAT = "michack3-e19-labels/v1"
ENCODING = "rle-value-length-rowmajor"
CLASSES = {"0": "none", "1": "carbide", "2": "shell", "3": "unsure"}
COUNT_KEYS = ["none", "carbide", "shell", "unsure"]
SIDE = 2048


# ---------- codec ----------
def encode_rle(mask):
    """Flat [value, length, ...] run list of a uint8 mask, row-major (inverse of decode_rle)."""
    flat = np.ascontiguousarray(mask, dtype=np.uint8).ravel()
    if flat.size == 0:
        return []
    starts = np.concatenate([[0], np.flatnonzero(flat[1:] != flat[:-1]) + 1])
    lengths = np.diff(np.concatenate([starts, [flat.size]]))
    out = np.empty(2 * len(starts), dtype=np.int64)
    out[0::2] = flat[starts]
    out[1::2] = lengths
    return out.tolist()


def decode_rle(rle, size):
    """Rebuild the flat uint8 mask; refuses anything that is not a valid run list for `size` pixels."""
    if not isinstance(rle, list) or len(rle) % 2:
        raise ValueError("rle must be a list of even length")
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in rle):
        raise ValueError("rle must hold integers only")
    a = np.asarray(rle, dtype=np.int64)
    values, lengths = a[0::2], a[1::2]
    if values.size and (values.min() < 0 or values.max() > 3):
        raise ValueError("rle value outside 0..3")
    if lengths.size and lengths.min() <= 0:
        raise ValueError("rle length must be > 0")
    if int(lengths.sum()) != size:
        raise ValueError(f"rle covers {int(lengths.sum())} pixels, expected {size}")
    return np.repeat(values.astype(np.uint8), lengths)


def crc32_hex(flat):
    return f"{zlib.crc32(np.ascontiguousarray(flat, dtype=np.uint8).tobytes()) & 0xFFFFFFFF:08x}"


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def class_counts(flat):
    c = np.bincount(np.asarray(flat, dtype=np.uint8).ravel(), minlength=4)
    return {k: int(c[i]) for i, k in enumerate(COUNT_KEYS)}


def build_export_obj(annotator, masks, images, done=None, active=None):
    """Build an export the way the page does (for tests and tools). masks: {id: 2-D uint8}."""
    first = next(iter(masks.values()))
    h, w = first.shape
    out = {"format": FORMAT, "annotator": annotator, "exported_at": datetime.now(timezone.utc).isoformat(),
           "page_set_id": "test", "height": h, "width": w, "classes": CLASSES,
           "mask_encoding": ENCODING, "mask_layout": "see scripts/e19_labels.py", "images": []}
    for k, (iid, m) in enumerate(masks.items()):
        flat = np.ascontiguousarray(m, dtype=np.uint8).ravel()
        out["images"].append({
            "id": iid, "name": images[iid]["name"], "order": k + 1, "image_sha256": images[iid]["sha256"],
            "display_sha256": None, "done": True if done is None else bool(done[iid]),
            "active_seconds": 0 if active is None else active[iid], "first_edit_at": None, "done_at": None,
            "counts": class_counts(flat), "mask_crc32": crc32_hex(flat), "mask_sha256": sha256_hex(flat.tobytes()),
            "rle": encode_rle(m),
        })
    return out


# ---------- reading ----------
def expected_images(prepared_csv=PREPARED_CSV):
    rows = list(csv.DictReader(open(prepared_csv, encoding="utf-8")))
    return {r["page_id"]: {"name": r["page_name"], "sha256": r["prepared_sha256"], "row": int(r["row"]),
                           "prepared_file": r["prepared_file"]} for r in rows}


def read_export(src, expected=None, check_files=True, size=(SIDE, SIDE), include_undone=False):
    """Parse and verify one export. src: path, bytes or dict. Returns a dict with the masks.

    Raises ValueError on any mismatch (format, size, image hash, pixel counts, CRC-32, SHA-256).
    """
    raw = None
    if isinstance(src, (str, Path)):
        raw = Path(src).read_bytes()
        obj = json.loads(raw)
    elif isinstance(src, bytes):
        raw, obj = src, json.loads(src)
    else:
        obj = src
    if expected is None:
        expected = expected_images()
    if obj.get("format") != FORMAT or obj.get("mask_encoding") != ENCODING:
        raise ValueError("not an E19 labels export (format or encoding differ)")
    h, w = obj.get("height"), obj.get("width")
    if (h, w) != tuple(size):
        raise ValueError(f"mask size {h} x {w}, expected {size[0]} x {size[1]}")
    if {str(k): v for k, v in (obj.get("classes") or {}).items()} != CLASSES:
        raise ValueError("class table differs")
    annotator = str(obj.get("annotator") or "").strip()
    if not annotator:
        raise ValueError("export has no labeller name")
    if check_files:
        for iid, e in expected.items():
            p = ROOT / e["prepared_file"]
            if not p.exists() or sha256_hex(p.read_bytes()) != e["sha256"]:
                raise ValueError(f"prepared image for {e['name']} is missing or differs from prepared.csv")
    images, seen = {}, set()
    for rec in obj.get("images") or []:
        iid = rec.get("id")
        if iid in seen:
            raise ValueError(f"image {iid} appears twice")
        seen.add(iid)
        if iid not in expected:
            raise ValueError(f"unknown image id {iid!r}")
        e = expected[iid]
        if rec.get("image_sha256") != e["sha256"]:
            raise ValueError(f"image hash mismatch for {iid} ({rec.get('name')}): the labels belong to another image")
        if rec.get("name") != e["name"]:
            raise ValueError(f"name mismatch for {iid}: {rec.get('name')!r} vs {e['name']!r}")
        flat = decode_rle(rec.get("rle"), h * w)
        if rec.get("counts") is not None and rec["counts"] != class_counts(flat):
            raise ValueError(f"pixel counts of {iid} do not match its mask")
        if rec.get("mask_crc32") != crc32_hex(flat):
            raise ValueError(f"CRC-32 of {iid} does not match its mask")
        if rec.get("mask_sha256") and rec["mask_sha256"] != sha256_hex(flat.tobytes()):
            raise ValueError(f"SHA-256 of {iid} does not match its mask")
        if not (rec.get("done") or include_undone):
            continue
        images[iid] = {**e, "id": iid, "mask": flat.reshape(h, w), "done": bool(rec.get("done")),
                       "active_seconds": rec.get("active_seconds"), "counts": class_counts(flat),
                       "mask_sha256": sha256_hex(flat.tobytes())}
    return {"annotator": annotator, "exported_at": obj.get("exported_at"), "page_set_id": obj.get("page_set_id"),
            "export_sha256": sha256_hex(raw) if raw is not None else None, "raw": raw,
            "n_records": len(seen), "images": images}


# ---------- writing ----------
def safe_name(name):
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
    if not s:
        raise ValueError("labeller name has no usable characters")
    return s


def write_labels(export, labels_dir=LABELS_DIR, sha_log=SHA_LOG, force=False, root=ROOT):
    if not export["images"]:
        raise ValueError("no finished images in this export (use --include-undone to save unfinished ones)")
    d = Path(labels_dir) / safe_name(export["annotator"])
    if d.exists() and any(d.iterdir()) and not force:
        raise FileExistsError(f"{d} already holds labels; the first set is the reference (use --force to replace)")
    d.mkdir(parents=True, exist_ok=True)
    written, meta = [], {"annotator": export["annotator"], "exported_at": export["exported_at"],
                         "page_set_id": export["page_set_id"], "export_sha256": export["export_sha256"],
                         "classes": CLASSES, "images": []}
    if export["raw"] is not None:
        p = d / "export.json"
        p.write_bytes(export["raw"])
        written.append(p)
    for iid, im in sorted(export["images"].items(), key=lambda kv: int(re.sub(r"\D", "", kv[0]) or 0)):
        stem = Path(im["prepared_file"]).stem
        p = d / f"{stem}__labels.png"
        Image.fromarray(im["mask"], mode="L").save(p, format="PNG", optimize=True)
        back = np.asarray(Image.open(p))
        if back.shape != im["mask"].shape or not np.array_equal(back, im["mask"]):
            raise RuntimeError(f"{p.name} did not read back identical")
        written.append(p)
        meta["images"].append({"id": iid, "name": im["name"], "row": im["row"], "prepared_file": im["prepared_file"],
                               "prepared_sha256": im["sha256"], "label_file": p.name, "done": im["done"],
                               "active_seconds": im["active_seconds"], "counts": im["counts"],
                               "mask_sha256": im["mask_sha256"], "png_sha256": sha256_hex(p.read_bytes())})
    p = d / "labels_meta.json"
    p.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    written.append(p)
    sha_log = Path(sha_log)
    sha_log.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with open(sha_log, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# {stamp}  labeller {export['annotator']}  ({len(export['images'])} images)\n")
        for p in written:
            try:
                rel = p.resolve().relative_to(Path(root).resolve()).as_posix()
            except ValueError:
                rel = p.as_posix()
            fh.write(f"{sha256_hex(p.read_bytes())}  {rel}\n")
    return d, written


# ---------- comparing ----------
def _pair_stats(a, b, positive):
    valid = (a != 3) & (b != 3)
    pa, pb = np.isin(a, positive) & valid, np.isin(b, positive) & valid
    nv = int(valid.sum())
    fa = pa.sum() / nv if nv else float("nan")
    fb = pb.sum() / nv if nv else float("nan")
    union = int((pa | pb).sum())
    iou = (pa & pb).sum() / union if union else 1.0
    return 100 * fa, 100 * fb, float(iou)


def compare(ea, eb):
    rows = []
    for iid in sorted(set(ea["images"]) & set(eb["images"]), key=lambda s: int(re.sub(r"\D", "", s) or 0)):
        a, b = ea["images"][iid]["mask"], eb["images"][iid]["mask"]
        fa, fb, iou = _pair_stats(a, b, [1, 2])
        ca, cb, ciou = _pair_stats(a, b, [1])
        rows.append({
            "image": ea["images"][iid]["name"], "row": ea["images"][iid]["row"],
            "frac_a_pct": round(fa, 3), "frac_b_pct": round(fb, 3), "diff_pp": round(fa - fb, 3), "iou": round(iou, 4),
            "carbide_only_a_pct": round(ca, 3), "carbide_only_b_pct": round(cb, 3),
            "carbide_only_diff_pp": round(ca - cb, 3), "carbide_only_iou": round(ciou, 4),
            "unsure_a_pct": round(100 * float((a == 3).mean()), 3), "unsure_b_pct": round(100 * float((b == 3).mean()), 3),
            "valid_pct": round(100 * float(((a != 3) & (b != 3)).mean()), 3),
        })
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("export", type=Path)
    w.add_argument("--include-undone", action="store_true")
    w.add_argument("--force", action="store_true")
    w.add_argument("--labels-dir", type=Path, default=LABELS_DIR)
    w.add_argument("--sha-log", type=Path, default=SHA_LOG)
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    c.add_argument("--include-undone", action="store_true")
    c.add_argument("--out", type=Path)
    k = sub.add_parser("check")
    k.add_argument("export", type=Path)
    k.add_argument("--include-undone", action="store_true")
    args = ap.parse_args(argv)

    if args.cmd in ("write", "check"):
        ex = read_export(args.export, include_undone=args.include_undone)
        print(f"{args.export.name}: labeller {ex['annotator']!r}, {ex['n_records']} image records, "
              f"{len(ex['images'])} counted, all checks passed")
        for iid, im in ex["images"].items():
            print(f"  {im['name']}: done={im['done']} active={im['active_seconds']} s")
        if args.cmd == "write":
            d, written = write_labels(ex, args.labels_dir, args.sha_log, force=args.force)
            print(f"wrote {len(written)} files to {d}; SHA-256 sums appended to {args.sha_log}")
    else:
        ea = read_export(args.a, include_undone=args.include_undone)
        eb = read_export(args.b, include_undone=args.include_undone)
        rows = compare(ea, eb)
        if not rows:
            print("no image finished by both people")
            return 1
        print(f"{ea['annotator']} (a) vs {eb['annotator']} (b); unsure pixels of either left out")
        print(f"{'image':9s} {'a %':>7s} {'b %':>7s} {'a-b pp':>7s} {'IoU':>6s}   carbide only: {'a-b pp':>7s} {'IoU':>6s}")
        for r in rows:
            print(f"{r['image']:9s} {r['frac_a_pct']:7.2f} {r['frac_b_pct']:7.2f} {r['diff_pp']:7.2f} {r['iou']:6.3f}"
                  f"   {'':13s} {r['carbide_only_diff_pp']:7.2f} {r['carbide_only_iou']:6.3f}")
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with open(args.out, "w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
            print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
