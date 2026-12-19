"""Missed-column audit: places where the RAW data support a column but the
method's detections do not have one.

Candidates come from a deliberately permissive read-out of the raw image
(smaller exclusion radius, lower threshold). Each candidate that is not within
2 px of a method detection is a potential missed column. Labels (used only for
fitting on synthetic validation and for scoring) say whether the candidate lies
within 2 px of a reference column the method actually missed.
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from atoms_challenge.data import read_manifest, read_sample

from . import core

CAND_MIN_DIST = 2
CAND_THRESHOLD = 0.08


def candidates(scaled):
    sm = core.gaussian_filter(scaled, 0.5)
    xy, prom = core.detect(sm, CAND_MIN_DIST, CAND_THRESHOLD)
    return xy, prom


def _one(args):
    dataset, row, cols, miss = args
    image, _ = read_sample(dataset, row)
    s = core.scale(image)
    noise = core.noise_sigma(s)
    cxy, cprom = candidates(s)
    cz = core.raw_evidence(s, cxy, noise)
    out = []
    for m, cm in cols.groupby("method"):
        pxy = cm[["x", "y"]].to_numpy()
        mxy = miss[miss.method == m][["x", "y"]].to_numpy() if len(miss) else np.empty((0, 2))
        d_pred = core.match_to(cxy, pxy)
        keep = d_pred > 2.0
        if not keep.any():
            continue
        med_nn = (
            np.median(cKDTree(pxy).query(pxy, 2)[0][:, 1]) if len(pxy) > 2 else 10.0
        )
        d_miss = core.match_to(cxy[keep], mxy)
        _, border = core.geometry(np.vstack([cxy[keep], [[0, 0], [1, 1]]]), s.shape)
        for i, idx in enumerate(np.where(keep)[0]):
            out.append(
                dict(
                    image_id=row["image_id"],
                    group_id=row["group_id"],
                    split=row["split"],
                    domain=row["domain"],
                    noise_level=row["noise_level"],
                    method=m,
                    x=cxy[idx, 0],
                    y=cxy[idx, 1],
                    cand_raw_z=cz[idx],
                    cand_prom_snr=cprom[idx] / max(noise, 1e-12),
                    cand_gap_rel=min(d_pred[idx], 3 * med_nn) / med_nn,
                    cand_border=min(
                        cxy[idx, 0], cxy[idx, 1], s.shape[1] - 1 - cxy[idx, 0], s.shape[0] - 1 - cxy[idx, 1], 10.0
                    ),
                    is_missed=bool(d_miss[i] <= 2.0),
                )
            )
    return out


def run(dataset, sweep_dir, out, workers=4):
    sweep_dir = Path(sweep_dir)
    cols = pd.read_parquet(sweep_dir / "columns.parquet")
    miss = pd.read_parquet(sweep_dir / "missed.parquet")
    ids = set(cols.image_id) | set(miss.image_id)
    rows = [r for r in read_manifest(dataset) if r["image_id"] in ids]
    cg, mg = dict(list(cols.groupby("image_id"))), dict(list(miss.groupby("image_id")))
    jobs = [
        (dataset, r, cg.get(r["image_id"], cols.iloc[:0]), mg.get(r["image_id"], miss.iloc[:0]))
        for r in rows
    ]
    with Pool(workers) as pool:
        res = pool.map(_one, jobs, chunksize=8)
    df = pd.DataFrame([x for r in res for x in r])
    df.to_parquet(Path(out))
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--sweep", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run(a.data, a.sweep, a.out)
