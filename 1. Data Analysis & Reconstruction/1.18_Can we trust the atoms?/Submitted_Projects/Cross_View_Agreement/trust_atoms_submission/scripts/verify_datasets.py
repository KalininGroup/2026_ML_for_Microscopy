"""Integrity checks for prepared NPZ datasets (no pickle; allow_pickle=False).

Writes logs/dataset_integrity.json and data/dataset_hashes.csv.
Noise-level characterization uses VALIDATION images only (pre-freeze).
"""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "starter" / "src"))
from atoms_challenge.data import read_manifest, read_sample  # noqa: E402

from scipy.ndimage import gaussian_filter  # noqa: E402


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def official_split(group):  # independent re-derivation of data.split_for_group
    return "validation" if int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 5 == 0 else "test"


def mad_noise(image):  # the starter's robust noise estimate (baseline.py:36-37)
    lo, hi = np.percentile(image, [1, 99])
    s = (image - lo) / max(hi - lo, 1e-12)
    r = s - gaussian_filter(s, 1)
    return float(np.median(np.abs(r - np.median(r))) / 0.6745)


report, hashes, problems = {}, [], []
for name in ["experimental", "ladder-30"]:
    d = ROOT / "data" / "prepared" / name
    rows = read_manifest(d)  # raises on group leakage / path escape
    info = {"n_images": len(rows), "manifest_sha256": sha256(d / "manifest.csv"),
            "metadata_sha256": sha256(d / "metadata.json")}
    groups = defaultdict(list)
    shapes, npts = set(), []
    for r in rows:
        img, xy = read_sample(d, r)
        if not np.isfinite(img).all() or img.ndim != 2:
            problems.append(f"{r['image_id']}: bad image")
        if len(xy) and (xy.min() < 0 or (xy[:, 0] >= img.shape[1]).any() or (xy[:, 1] >= img.shape[0]).any()):
            problems.append(f"{r['image_id']}: xy out of bounds")
        shapes.add(img.shape)
        npts.append(len(xy))
        groups[r["group_id"]].append((r, xy))
        hashes.append({"dataset": name, "image_id": r["image_id"], "file": r["file"],
                       "split": r["split"], "group_id": r["group_id"],
                       "noise_level": r["noise_level"], "shape": "x".join(map(str, img.shape)),
                       "n_reference": len(xy), "sha256": sha256(d / r["file"])})
    info["image_shapes"] = sorted("x".join(map(str, s)) for s in shapes)
    info["n_reference_columns"] = {"total": int(sum(npts)), "min": int(min(npts)), "max": int(max(npts))}
    info["n_groups"] = len(groups)
    split_counts = defaultdict(lambda: [0, 0])
    for g, items in groups.items():
        splits = {r["split"] for r, _ in items}
        if len(splits) != 1:
            problems.append(f"{g}: split leakage {splits}")
        s = splits.pop()
        split_counts[s][0] += 1
        split_counts[s][1] += len(items)
        if name == "ladder-30":
            if s != official_split(g):
                problems.append(f"{g}: split {s} != official rule")
            levels = sorted(r["noise_level"] for r, _ in items)
            if levels != [f"noise-{j:02d}" for j in range(12)]:
                problems.append(f"{g}: noise levels {levels}")
            ref = items[0][1]
            if any(not np.array_equal(ref, xy) for _, xy in items):
                problems.append(f"{g}: reference coordinates differ across variants")
    info["splits"] = {k: {"groups": v[0], "images": v[1]} for k, v in split_counts.items()}
    if name == "ladder-30":
        info["validation_groups"] = sorted(g for g, it in groups.items() if it[0][0]["split"] == "validation")
        info["test_groups"] = sorted(g for g, it in groups.items() if it[0][0]["split"] == "test")
        # Noise-level characterization on validation images only.
        lv = defaultdict(list)
        for r in read_manifest(d, "validation"):
            lv[r["noise_level"]].append(mad_noise(read_sample(d, r)[0]))
        info["validation_mad_noise_by_level"] = {k: round(float(np.median(v)), 5) for k, v in sorted(lv.items())}
    report[name] = info

expected = {"experimental": (10, {"test": (10, 10)}),
            "ladder-30": (360, {"validation": (9, 108), "test": (21, 252)})}
for name, (n, sp) in expected.items():
    if report[name]["n_images"] != n:
        problems.append(f"{name}: {report[name]['n_images']} images != {n}")
    for s, (g, i) in sp.items():
        got = report[name]["splits"].get(s, {})
        if (got.get("groups"), got.get("images")) != (g, i):
            problems.append(f"{name}/{s}: {got} != groups {g}, images {i}")
report["problems"] = problems
report["status"] = "PASS" if not problems else "FAIL"
(ROOT / "logs" / "dataset_integrity.json").write_text(json.dumps(report, indent=2) + "\n")
with (ROOT / "data" / "dataset_hashes.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(hashes[0]))
    w.writeheader()
    w.writerows(hashes)
print(json.dumps(report, indent=2))
sys.exit(0 if not problems else 1)
