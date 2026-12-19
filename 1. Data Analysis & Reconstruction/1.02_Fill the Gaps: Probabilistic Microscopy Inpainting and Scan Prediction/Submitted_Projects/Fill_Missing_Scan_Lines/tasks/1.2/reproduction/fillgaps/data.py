"""Archive accounting, acquisition grouping and splits for the organizer SICM release.

Grouping uses only what the archive provides: file-name family, name counter and name timestamp.

  group     = one counter run inside one file-name family (a counter reset starts a new group).
              Groups never straddle a split.
  sequence  = a stretch of a group without a pause longer than SEQ_GAP_S (timestamped families),
              used for next-frame replay.  Numbered families have no timestamps; their counter
              order is the only ordering information (cadence unknown, missing counters recorded).

Duplicates (bit-identical pixels, or correlation >= DUP_CORR with a frame of the same group) are
kept in the inventory, flagged, and excluded from evaluation and replay so they are counted once.
"""
from __future__ import annotations

import csv
import functools
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "data" / "archive" / "Images"
INVENTORY = ROOT / "results" / "inventory" / "inventory.csv"
FRAMES = ROOT / "results" / "inventory" / "frames.csv"

SEQ_GAP_S = 6 * 3600          # a pause longer than this starts a new replay sequence
DUP_CORR = 0.99999            # near-duplicate threshold on zero-mean pixel correlation

# Split by whole group, fixed before any reconstruction result of this restart was computed.
SPLIT = {
    "ts2020-06-09": "train",      # 2020-06-09..11, the long series
    "ts2022-01-25": "train",
    "num2": "calib",              # NN.gwy.tiff, 256x256
    "ts2022-02-18": "calib",
    "ts2022-03-11": "calib",
    "ts2022-04-12": "calib",      # 2022-04-12..14
    "num3": "dev",                # NNN.gwy.tiff
    "ts2020-06-04": "dev",        # 2020-06-04..05
    "num3b": "heldout",           # NNN.gwy (2).tiff
    "ts2020-06-16": "heldout",    # 2020-06-16..17
    "ts2022-04-19": "heldout",
    "ts2022-04-20": "heldout",
    "ts2022-04-22": "heldout",
    "ts2022-04-25": "heldout",    # 2022-04-25..26
}
# Families whose consecutive frames show the same field of view (see DATA.md); the 2022 files are
# snapshots of changing fields with irregular pauses and are used for reconstruction only.
REPLAY_FAMILIES = ("num3", "num3b", "num2", "ts2020")


def read_raw_path(p):
    """Any image file, read the way the organizer kit reads it."""
    p = Path(p)
    if p.suffix.lower() in (".tif", ".tiff"):
        import tifffile
        return tifffile.imread(p)
    from PIL import Image
    return np.asarray(Image.open(p))


def read_raw(name):
    """Image exactly as the organizer kit reads it (original dtype and channels)."""
    p = IMG_DIR / name
    if p.suffix.lower() in (".tif", ".tiff"):
        import tifffile
        return tifffile.imread(p)
    from PIL import Image
    return np.asarray(Image.open(p))


def gray(a):
    """2-D float64 view.  The 46 RGB files have three identical channels (checked in inventory)."""
    a = np.asarray(a)
    return (a[..., 0] if a.ndim == 3 else a).astype(np.float64)


@functools.lru_cache(maxsize=None)
def load(name):
    a = gray(read_raw(name))
    a.setflags(write=False)
    return a


def _parse_time(s):
    import datetime as dt
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%S")


def build_frames(inventory=INVENTORY, out=FRAMES):
    """Derive family / group / sequence / order / duplicate flags / split for every image entry."""
    rows = [r for r in csv.DictReader(open(inventory)) if r["kind"] == "image"]
    for r in rows:
        if r["family"] == "numbered":
            r["fam"] = "num3b" if r["name_suffix"] else "num3"
        elif r["family"] == "other":
            r["fam"] = "num2"
            r["name_counter"] = int(r["name"][:2])
        else:
            r["fam"] = "ts" + r["name_time"][:4]
        r["name_counter"] = int(float(r["name_counter"]))
    out_rows = []
    for fam in sorted({r["fam"] for r in rows}):
        fr = [r for r in rows if r["fam"] == fam]
        timed = fam.startswith("ts")
        fr.sort(key=(lambda r: (r["name_time"], r["name"])) if timed else (lambda r: r["name_counter"]))
        group, seq, prev = None, 0, None
        for r in fr:
            new_group = prev is None or (timed and r["name_counter"] < prev["name_counter"])
            if new_group:
                group = (fam + "-" + r["name_time"][5:10]) if timed else fam
                seq, order = 0, 0
            dt_s = ""
            if timed and prev is not None and not new_group:
                dt_s = (_parse_time(r["name_time"]) - _parse_time(prev["name_time"])).total_seconds()
                if dt_s > SEQ_GAP_S:
                    seq, order = seq + 1, 0
            r.update(group=group, sequence=f"{group}/s{seq}", order=order, dt_s=dt_s,
                     dcounter="" if (prev is None or new_group) else r["name_counter"] - prev["name_counter"])
            order += 1
            prev = r
            out_rows.append(r)
    # duplicates: same shape, same group, pixel-identical or near-identical to an earlier frame
    by_group = {}
    for r in out_rows:
        by_group.setdefault(r["group"], []).append(r)
    for g, fr in by_group.items():
        vecs = []
        for r in fr:
            v = load(r["name"]).ravel()
            v = v - v.mean()
            v = v / (np.linalg.norm(v) or 1.0)
            r["duplicate_of"] = ""
            for q, u in vecs:
                if u.shape == v.shape and float(u @ v) >= DUP_CORR:
                    r["duplicate_of"] = q["name"]
                    break
            if not r["duplicate_of"]:
                vecs.append((r, v))
        for r in fr:
            r["split"] = SPLIT[g]
    # re-number order inside each sequence over unique frames only (duplicates get order -1)
    for s in sorted({r["sequence"] for r in out_rows}):
        k = 0
        for r in [r for r in out_rows if r["sequence"] == s]:
            if r["duplicate_of"]:
                r["order"] = -1
            else:
                r["order"] = k
                k += 1
    keys = ["name", "fam", "group", "sequence", "order", "split", "duplicate_of", "shape", "dtype",
            "name_time", "name_counter", "name_suffix", "dt_s", "dcounter", "sha256", "pixel_sha256"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    return out_rows


@functools.lru_cache(maxsize=None)
def frames():
    rows = list(csv.DictReader(open(FRAMES)))
    for r in rows:
        r["order"] = int(r["order"])
    return rows


def images(split=None, unique=True):
    """Frame records of a split (or all), duplicates dropped unless unique=False."""
    splits = (split,) if isinstance(split, str) else split
    return [r for r in frames() if (splits is None or r["split"] in splits)
            and (not unique or not r["duplicate_of"])]


def sequences(split=None, min_len=4):
    """Replay sequences: {sequence id: [frame records in chronological order]} of unique frames."""
    out = {}
    for r in images(split):
        if r["fam"] in REPLAY_FAMILIES:
            out.setdefault(r["sequence"], []).append(r)
    return {k: sorted(v, key=lambda r: r["order"]) for k, v in sorted(out.items()) if len(v) >= min_len}
