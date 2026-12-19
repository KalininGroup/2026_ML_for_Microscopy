"""Stratify Wei transfer results by material / metadata (label-free metadata from the HDF5 table)."""

import collections
import csv
import json

import h5py
from atoms_challenge.restricted_pickle import load_names

from trustatoms.data import ROOT

f = h5py.File(ROOT / "data/raw/wei/wei_atom.h5", "r")
t = f["metadata/table"]
nums = load_names(t.attrs["values_block_0_kind"])
strs = load_names(t.attrs["values_block_1_kind"])
meta = {}
for row in t:
    m = dict(zip(strs, [x.decode().rstrip("\x00") for x in row["values_block_1"]]))
    m.update(zip(nums, map(float, row["values_block_0"])))
    meta["wei-" + m["key"]] = m
print("metadata fields:", nums, strs)
methods = ["starter-raw", "starter-gaussian", "fstar", "heatmap", "fused", "fstar-nn", "fused-nn"]
per = {m: {r["image_id"]: r for r in csv.DictReader(open(ROOT / f"outputs/scores/wei-experimental-test/{m}/per_image.csv"))} for m in methods}
key = next(k for k in strs if k.lower().startswith("material")) if any(k.lower().startswith("material") for k in strs) else "Type"
by = collections.defaultdict(list)
for k in per["fused"]:
    by[meta[k].get(key, "?")].append(k)
out = {}
for mat, ks in sorted(by.items()):
    row = {"n_images": len(ks), "n_groups": len({per["fused"][k]["group_id"] for k in ks})}
    for m in methods:
        tp, fp, fn = (sum(int(per[m][k][c]) for k in ks) for c in ("tp", "fp", "fn"))
        row[m] = {"f1": 2 * tp / max(2 * tp + fp + fn, 1), "fp": fp, "fn": fn,
                  "mean_error_px": sum(float(per[m][k]["matched_distance_sum_px"]) for k in ks) / max(tp, 1),
                  "mean_error_nm": None}
        errs = [(float(per[m][k]["mean_error_nm"]), int(per[m][k]["tp"])) for k in ks if per[m][k]["mean_error_nm"] not in ("", "None")]
        if errs and sum(w for _, w in errs):
            row[m]["mean_error_nm"] = sum(e * w for e, w in errs) / sum(w for _, w in errs)
    out[mat] = row
    print(f"{mat:28s} n={len(ks):3d} groups={row['n_groups']:2d} | " + " | ".join(f"{m} {row[m]['f1']:.3f}" for m in methods))
(ROOT / "outputs/scores/wei-experimental-test/strata.json").write_text(json.dumps({"stratified_by": key, "strata": out}, indent=1), encoding="utf-8")
