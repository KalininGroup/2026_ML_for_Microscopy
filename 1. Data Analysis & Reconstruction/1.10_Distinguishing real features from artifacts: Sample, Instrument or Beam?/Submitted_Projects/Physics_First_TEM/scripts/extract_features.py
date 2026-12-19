"""Compute features for the challenge series (dev+test) or a synthetic set.

    python scripts/extract_features.py --set challenge --out results/raw/feat_challenge.csv
    python scripts/extract_features.py --set sim_data/v1 --out results/raw/feat_v1.csv --workers 12
    python scripts/extract_features.py ... --n-frames 3     # frames-needed curve
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _job(item):
    from sib.features import extract
    path, meta, extra, n_frames = item[:4]
    relog = item[4] if len(item) > 4 else None
    try:
        d = np.load(path)
        stage = d["stage_nm"].astype(float)
        if relog is not None:
            # stage readout error on every absolute reading, log relative to the first (README: ~0.02 nm):
            # generator v1/v2 drew e_k for k>=1 only; subtracting a common e_0 gives e_k - e_0 (declared fix).
            e0 = np.random.default_rng(relog).normal(0, 0.02, 2)
            stage[1:] -= e0
        feats, aux = extract(d["frames"], stage, meta, n_frames=n_frames, return_aux=True)
        row = {**extra, **feats, "aux": json.dumps(aux)}
    except Exception as e:  # report, do not crash the pool
        row = {**extra, "error": repr(e)}
    return row


def challenge_items(n_frames):
    from sib.io import DATA, load_cases
    out = []
    for c in load_cases():
        extra = dict(case=c.case, split=c.split, specimen=c.specimen, label=c.label or "")
        out.append((str(DATA / c.file), c.meta, extra, n_frames))
    return out


def sim_items(folder: Path, n_frames, limit=None):
    rows = []
    for m in sorted(folder.glob("manifest_w*.jsonl")):
        for line in open(m):
            d = json.loads(line)
            if "error" in d:
                continue
            rows.append(d)
    rows.sort(key=lambda d: d["name"])
    if limit:
        rows = rows[:limit]
    out = []
    for d in rows:
        meta = {k: d[k] for k in ("specimen", "kV", "pixel_A", "frame_interval_s", "dose_rate", "counts_per_px")}
        meta["case"] = d["name"]
        extra = dict(case=d["name"], split="sim", specimen=d["specimen"], label=d["label"],
                     subtype=d.get("subtype") or "", onset=d.get("onset", -1) if d.get("onset") is not None else -1,
                     visibility=d.get("visibility"), contrast=d.get("contrast"))
        out.append((str(folder / "series" / f"{d['name']}.npz"), meta, extra, n_frames, None if d.get("relog_done") else int(d["seed"]) + 7_000_000))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="challenge")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n-frames", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    items = challenge_items(a.n_frames) if a.set == "challenge" else sim_items(ROOT / a.set, a.n_frames, a.limit)
    t = time.time()
    if a.workers <= 1:
        rows = [_job(it) for it in items]
    else:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            rows = list(pool.imap(_job, items, chunksize=4))
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    n_err = int(df["error"].notna().sum()) if "error" in df else 0
    Path(a.out).with_suffix(".config.json").write_text(json.dumps(vars(a) | {"n": len(df), "errors": n_err,
                                                                            "seconds": round(time.time() - t, 1)}, indent=1))
    print(f"{len(df)} series, {n_err} errors, {time.time() - t:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
