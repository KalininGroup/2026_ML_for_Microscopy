#!/usr/bin/env python3
"""Account for every entry of the organizer SICM archive.

Usage: python -I src/inventory.py <Images.zip> <extracted Images dir> <out dir>

Writes <out>/inventory.csv with one row per archive entry (image or not): byte hash,
decoded shape/dtype, pixel hash, name-derived timestamp and frame counter, TIFF tags.
No grouping decisions are taken here; see fillgaps/data.py.
"""
import csv
import hashlib
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

TS = re.compile(r"^(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})__(\d{4})(.*)$")
GW = re.compile(r"^(\d{3})\.gwy(?: \((\d)\))?\.tiff$")


def decode(p):
    ext = p.suffix.lower()
    if ext in (".tif", ".tiff"):
        with tifffile.TiffFile(p) as t:
            a = t.asarray()
            page = t.pages[0]
            tags = {k: str(v.value)[:120] for k, v in page.tags.items()
                    if k in ("XResolution", "YResolution", "ResolutionUnit", "ImageDescription",
                             "Software", "DateTime", "PhotometricInterpretation")}
            return a, tags, len(t.pages)
    if ext == ".png":
        im = Image.open(p)
        info = {k: str(v)[:120] for k, v in im.info.items()}
        return np.asarray(im), info, 1
    return None, {}, 0


def main(zip_path, img_dir, out_dir):
    img_dir, out_dir = Path(img_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(zip_path) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
    for zi in sorted(infos, key=lambda i: i.filename):
        name = Path(zi.filename).name
        p = img_dir / name
        raw = p.read_bytes()
        assert len(raw) == zi.file_size, name
        row = dict(name=name, zip_entry=zi.filename, bytes=zi.file_size, crc32=f"{zi.CRC:08x}",
                   zip_mtime="%04d-%02d-%02dT%02d:%02d:%02d" % zi.date_time,
                   sha256=hashlib.sha256(raw).hexdigest())
        a, tags, pages = decode(p)
        if a is None:
            row.update(kind="non-image")
        else:
            row.update(kind="image", shape="x".join(map(str, a.shape)), dtype=str(a.dtype), pages=pages,
                       vmin=float(a.min()), vmax=float(a.max()), mean=float(a.mean()), std=float(a.std()),
                       pixel_sha256=hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(),
                       channels_equal=(bool((a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all())
                                       if a.ndim == 3 else ""),
                       tags=";".join(f"{k}={v}" for k, v in sorted(tags.items())))
        stem = name
        m = TS.match(Path(name).name)
        if m:
            row.update(family="timestamped", name_time="%s-%s-%sT%s:%s:%s" % m.groups()[:6],
                       name_counter=int(m.group(7)), name_suffix=m.group(8))
        else:
            g = GW.match(name)
            if g:
                row.update(family="numbered", name_counter=int(g.group(1)),
                           name_suffix=f"({g.group(2)})" if g.group(2) else "")
            else:
                row.update(family="other")
        rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_dir / "inventory.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    imgs = [r for r in rows if r["kind"] == "image"]
    print(f"entries {len(rows)}  images {len(imgs)}  non-image {len(rows) - len(imgs)}")
    from collections import Counter
    print(Counter((r["family"], r["shape"], r["dtype"], Path(r["name"]).suffix) for r in imgs))
    print("distinct pixel hashes", len({r["pixel_sha256"] for r in imgs}),
          "distinct byte hashes", len({r["sha256"] for r in imgs}))


if __name__ == "__main__":
    main(*sys.argv[1:4])
