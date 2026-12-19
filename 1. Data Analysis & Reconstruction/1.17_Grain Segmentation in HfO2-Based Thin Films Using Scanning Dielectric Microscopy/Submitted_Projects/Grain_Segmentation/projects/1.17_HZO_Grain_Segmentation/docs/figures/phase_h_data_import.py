"""Import the organizers' reorganized snapshot (HZO/HfO2/ZrO2 top-level folders, Forward and Backward) from the local git object store and inventory it.

Reads a commit of the organizers' repository (already fetched as the `upstream`
remote), extracts it with `git archive` into a NEW folder (never overwrites),
verifies every file against git's blob ids, and writes:
  - SHA256SUMS.txt inside the destination folder,
  - docs/data_inventory_organizer_<sha7>.csv (names, hashes, header fields; no pixel data),
  - docs/data_import_manifest_<sha7>.json (source, branch, commit, dates, counts).
Nothing in the organizers' repository or in the existing local dataset is modified.
"""

import argparse
import datetime
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import pandas as pd
import tifffile as tf

REPO_URL = "https://github.com/yunseokAFM/Machine-Learning-for-Microscopy-Hackathon-3"


def git(repo, *args, text=True):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=text, check=True).stdout


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def header_fields(path):
    with tf.TiffFile(path) as t:
        pg = t.pages[0]
        h = pg.tags[50435].value
        text = lambda a, b: h[a:b].decode("utf-16le").split("\0")[0]
        w, hgt = struct.unpack_from("<ii", h, 100)
        sx, sy, ox, oy = struct.unpack_from("<dddd", h, 140)
        return dict(
            channel=text(4, 68),
            mode=text(68, 100),
            width=w,
            height=hgt,
            x_size=sx,
            y_size=sy,
            origin_x=ox,
            origin_y=oy,
            setpoint_unit=text(188, 220),
            gain=struct.unpack_from("<d", h, 220)[0],
            value_unit=text(244, 260),
            tiff_shape="x".join(map(str, pg.shape)),
            tiff_dtype=str(pg.dtype),
            pages=len(t.pages),
            software=pg.tags[305].value if 305 in pg.tags else "",
            acquired=pg.tags[306].value if 306 in pg.tags else "",
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("repo", type=Path)
    ap.add_argument("commit")
    ap.add_argument("destination", type=Path, help="must not exist")
    ap.add_argument("earlier_roots", type=Path, nargs="+", help="earlier local copies to compare against (read only)")
    ap.add_argument("docs", type=Path)
    a = ap.parse_args()

    full = git(a.repo, "rev-parse", a.commit).strip()
    short = full[:7]
    if a.destination.exists():
        sys.exit(f"Refusing to overwrite existing {a.destination}")
    a.destination.mkdir(parents=True)
    archive = subprocess.run(["git", "-C", str(a.repo), "archive", full], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(a.destination)], input=archive, check=True)

    # blob-id verification against git itself
    blobs = {}
    for rec in git(a.repo, "ls-tree", "-r", "-z", full, text=False).split(b"\0"):
        if rec:
            meta, p = rec.split(b"\t", 1)
            blobs[p.decode()] = meta.split()[2].decode()
    earlier = {}
    for root in a.earlier_roots:
        for q in root.rglob("*.tiff"):
            earlier.setdefault(sha256(q), str(q.name))
    rows, bad = [], 0
    for rel, blob in sorted(blobs.items()):
        p = a.destination / rel
        ok = git(a.repo, "hash-object", str(p)).strip() == blob
        bad += not ok
        row = dict(path=rel, size_bytes=p.stat().st_size, sha256=sha256(p), git_blob_ok=ok)
        parts = rel.split("/")
        row.update(material="", position="", kind="other")
        if len(parts) == 4 and parts[0] in ("HZO", "HfO2", "ZrO2") and rel.endswith(".tiff"):
            row.update(material=parts[0], position=parts[1], kind=parts[2])
            row.update(header_fields(p))
            row["direction"] = "Forward" if "_Forward_" in parts[3] else ("Backward" if "_Backward_" in parts[3] else "")
            row["same_bytes_as_earlier_file"] = earlier.get(row["sha256"], "")
        rows.append(row)
    df = pd.DataFrame(rows)
    (a.destination / "SHA256SUMS.txt").write_text(
        "".join(f"{r.sha256}  {r.path}\n" for r in df.itertuples()), encoding="utf-8"
    )
    inv = a.docs / f"data_inventory_organizer_{short}.csv"
    df.to_csv(inv, index=False, mode="x")
    tiffs = df[df.path.str.endswith(".tiff")]
    manifest = dict(
        source_repository=REPO_URL,
        branch="main",
        commit=full,
        commit_date=git(a.repo, "log", "-1", "--format=%ad", "--date=iso", full).strip(),
        retrieved_on=datetime.date.today().isoformat(),
        retrieved_by="git archive from the locally fetched `upstream` remote (no clone, no write to the remote)",
        upstream_main_tip_at_retrieval=git(a.repo, "rev-parse", "upstream/main").strip(),
        destination=str(a.destination.relative_to(a.repo)) if a.destination.is_relative_to(a.repo) else str(a.destination),
        files_total=len(df),
        tiff_total=len(tiffs),
        sdm_tiffs=int((tiffs.kind == "SDM").sum()),
        pfm_tiffs=int((tiffs.kind == "PFM").sum()),
        git_blob_mismatches=int(bad),
        identical_to_earlier_files=int((df.get("same_bytes_as_earlier_file", "") != "").sum()),
        forward_tiffs=int((tiffs.direction == "Forward").sum()),
        backward_tiffs=int((tiffs.direction == "Backward").sum()),
        non_tiff_files=sorted(df[~df.path.str.endswith(".tiff")].path.tolist()),
        inventory_csv=str(inv.relative_to(a.docs.parent)),
    )
    out = a.docs / f"data_import_manifest_{short}.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
