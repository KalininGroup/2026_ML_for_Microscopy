# -*- coding: utf-8 -*-
"""Compute synthseq feature matrices for real train (150), val (50) and synth_holdout (80).

Saves (float32):
  cache/train_X.npy (150,1024,NFEAT), cache/val_X.npy (50,1024,NFEAT), cache/hold_X.npy (80,1024,NFEAT)
  cache/real_meta.json  (per split, manifest order)
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# Extracted Challenge 3.10 participant package and the training workspace (raw-row caches).
EX = Path(os.environ.get("CHALLENGE_PKG", str(HERE.parents[1] / "participant_package"))).resolve()
WS = Path(os.environ.get("CHALLENGE_WS", str(HERE.parents[1] / "work_cache"))).resolve()
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402

CACHE = Path(os.environ.get("CHALLENGE_CACHE", str(HERE / "cache")))
HOLDOUT = WS / "synth_holdout"


def load_manifest(split):
    if split == "holdout":
        return json.load(open(HOLDOUT / "manifest.json", encoding="utf-8"))
    return json.load(open(EX / f"data/release/{split}/manifest_{split}.json", encoding="utf-8"))


def one(job):
    split, e, floors = job
    sid = e["scan_id"]
    if split == "holdout":
        z = np.load(HOLDOUT / "scans" / e["file"])
        tr = z["height_trace"].astype(np.float64)
        rt = z["height_retrace"].astype(np.float64)
    else:
        z = np.load(WS / "cache" / "raw" / f"{split}_{sid}.npz")
        tr = z["trace"].astype(np.float64)
        rt = z["retrace"].astype(np.float64)
    X = F.scan_features(tr, rt, float(e["pixel_size_nm"]), floors)
    return X.astype(np.float32)


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    floors = np.load(CACHE / "floors.npz")["floors"]
    meta = {}
    t0 = time.time()
    for split in ("train", "val", "holdout"):
        man = load_manifest(split)
        jobs = [(split, e, floors) for e in man]
        Xs = []
        with ProcessPoolExecutor(max_workers=2) as ex:
            for X in ex.map(one, jobs, chunksize=4):
                Xs.append(X)
        X = np.stack(Xs).astype(np.float32)
        np.save(CACHE / f"{split}_X.npy", X)
        recs = []
        for e in man:
            cls = int(e["degradation_class"]) if split != "holdout" else int(e["degradation_class"])
            onset = int(e["onset_line"])
            fol = int(e.get("first_observable_line", -1)) if split != "holdout" else -1
            if split == "holdout" and cls > 0:
                fol = onset  # official synth_holdout score uses onset only; no manifest fol
            recs.append(dict(scan_id=e["scan_id"], cls=cls, onset=onset, fol=fol,
                             unobs=bool(cls > 0 and fol < 0),
                             pitch=float(e["pixel_size_nm"]),
                             source=e.get("sample_source", "analytic"),
                             cat=e.get("sample_category", "")))
        meta[split] = recs
        print(f"{split}: X {X.shape} in {time.time()-t0:.0f}s", flush=True)
    json.dump(meta, open(CACHE / "real_meta.json", "w", encoding="utf-8"))
    print("done %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
