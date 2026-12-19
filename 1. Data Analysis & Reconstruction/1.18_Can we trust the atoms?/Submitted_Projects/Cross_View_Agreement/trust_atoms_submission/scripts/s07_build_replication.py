"""Build the held-out replication dataset (scenes 30..499) with the data-only parser.

Gate: scenes 0..29 must reproduce the official-converter NPZ (images and xy) bit-exactly;
otherwise abort before writing anything. Coordinates use the official to_xy
('fraction-xy'), output uses the official save_dataset (NPZ, allow_pickle=False reads).
"""
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "starter" / "src"))
import safe_pickle_parse as sp  # noqa: E402
from atoms_challenge.data import read_manifest, read_sample, save_dataset, split_for_group, to_xy  # noqa: E402

SRC = ROOT.parent / "simulated_SSIM_test_set.pkl"
OUT = ROOT / "data/prepared/ladder-replication"
T0 = time.time()
md5 = hashlib.md5(SRC.read_bytes()).hexdigest()
assert md5 == "5ead6d36c9a12de27d9cc72bd96057a6", md5
top = sp.parse(SRC)
assert len(top["images"]) == len(top["dataframes"]) == len(top["benchmark_sets"]) == 500


def frame_xy(df):
    blocks, axes = df.state["_mgr"].args
    cols = list(sp.to_value(axes[0]))
    colvals = {}
    for b in blocks:
        vals, locs, ndim = b.args
        vals, locs = sp.to_value(vals), sp.to_value(locs)
        idx = list(range(len(cols)))[locs] if isinstance(locs, slice) else list(np.asarray(locs).ravel())
        for row, ci in enumerate(idx):
            colvals[cols[ci]] = vals[row]
    return np.column_stack([np.asarray(colvals["x"], float), np.asarray(colvals["y"], float)])


def scene(i):
    base = sp.to_value(top["images"][i])
    xy = to_xy(frame_xy(top["dataframes"][i]), np.asarray(base).shape, "fraction-xy")
    imgs = [np.asarray(sp.to_value(a)) for a in top["benchmark_sets"][i]]
    return xy, imgs


# ---- gate: bit-exact reproduction of the 30 officially converted scenes
ref_dir = ROOT / "data/prepared/ladder-30"
ref = {r["image_id"]: r for r in read_manifest(ref_dir)}
mismatch = 0
for i in range(30):
    xy, imgs = scene(i)
    for j, img in enumerate(imgs):
        r = ref[f"particlelocseg-ladder-{i:05d}-noise-{j:02d}"]
        rimg, rxy = read_sample(ref_dir, r)
        if not (np.array_equal(np.asarray(img, np.float32).astype(float), rimg) and np.array_equal(xy, rxy)):
            mismatch += 1
gate = {"compared_images": 360, "mismatches": mismatch}
print(json.dumps(gate))
if mismatch:
    sys.exit("ABORT: parser does not reproduce the official conversion; nothing written")

# ---- duplicates check on raw bytes of every variant (all 500 scenes)
h = {}
for i in range(500):
    for j, a in enumerate(top["benchmark_sets"][i]):
        h[(i, j)] = hashlib.sha256(np.asarray(sp.to_value(a)).tobytes()).hexdigest()
orig = {v for (i, _), v in h.items() if i < 30}
dup_with_original = sorted({i for (i, _), v in h.items() if i >= 30 and v in orig})
dup_counts = Counter(h.values())
within_dups = sum(1 for c in dup_counts.values() if c > 1)

# ---- write replication scenes 30..499
official_split = Counter()


def samples():
    for i in range(30, 500):
        g = f"particlelocseg-ladder-{i:05d}"
        official_split[split_for_group(g)] += 1
        xy, imgs = scene(i)
        if len(imgs) != 12:
            raise ValueError(f"{g}: {len(imgs)} variants")
        for j, img in enumerate(imgs):
            yield dict(image_id=f"{g}-noise-{j:02d}", image=img, xy=xy, group_id=g, split="replication",
                       domain="procedural-synthetic", noise_level=f"noise-{j:02d}", pixel_size_nm="",
                       source="doi:10.5281/zenodo.10887716")


save_dataset(samples(), OUT, {"dataset": "ParticleLocSeg", "kind": "ladder-replication",
                              "scenes": "30..499", "source_md5": md5,
                              "extraction": "data-only pickle parser (scripts/safe_pickle_parse.py); bit-exact vs official converter on scenes 0..29",
                              "coordinate_order": "xy = column,row", "coordinate_unit": "pixel",
                              "split_note": "held-out replication of the frozen method; not used for any selection"})
# ---- integrity
rows = read_manifest(OUT)
groups = Counter(r["group_id"] for r in rows)
problems = []
if len(rows) != 5640 or len(groups) != 470 or set(groups.values()) != {12}:
    problems.append(f"counts: {len(rows)} rows, {len(groups)} groups")
if set(groups) & {f"particlelocseg-ladder-{i:05d}" for i in range(30)}:
    problems.append("group overlap with original 30")
for g in groups:
    items = [r for r in rows if r["group_id"] == g]
    if sorted(r["noise_level"] for r in items) != [f"noise-{j:02d}" for j in range(12)]:
        problems.append(f"{g}: levels")
first = {}
for r in rows:
    img, xy = read_sample(OUT, r)
    if img.shape != (128, 128) or not np.isfinite(img).all():
        problems.append(f"{r['image_id']}: image")
    if r["group_id"] in first and not np.array_equal(first[r["group_id"]], xy):
        problems.append(f"{r['image_id']}: xy differs within group")
    first.setdefault(r["group_id"], xy)
npts = [len(v) for v in first.values()]
report = {"gate_vs_official_30": gate, "n_images": len(rows), "n_groups": len(groups),
          "group_range": [min(groups), max(groups)],
          "official_hash_split_labels_if_applied(not used)": dict(official_split),
          "variants_byte_identical_to_original30": dup_with_original,
          "duplicate_variant_hash_values_across_all_500": within_dups,
          "n_reference_columns": {"total": int(sum(npts)), "min": int(min(npts)), "max": int(max(npts))},
          "manifest_sha256": hashlib.sha256((OUT / "manifest.csv").read_bytes()).hexdigest(),
          "problems": problems, "status": "PASS" if not problems and not dup_with_original else "FAIL",
          "runtime_s": round(time.time() - T0, 1)}
(ROOT / "logs/replication_integrity.json").write_text(json.dumps(report, indent=2) + "\n")
(ROOT / "data/replication_scene_ids.txt").write_text("\n".join(sorted(groups)) + "\n")
print(json.dumps(report, indent=2))
sys.exit(0 if report["status"] == "PASS" else 1)
