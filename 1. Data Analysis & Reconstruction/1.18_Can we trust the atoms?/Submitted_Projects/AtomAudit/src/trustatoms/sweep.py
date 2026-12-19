"""Run every enhancer through the fixed detector on a prepared dataset.

Writes three tables (per image, per detected column, per missed reference column)
so that every failure can be traced back to an image, a column and a method.
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import localization_metrics, match_coordinates

from . import core

TOL = 2.0


def _one(args):
    dataset, row, methods, boot_methods, k = args
    image, ref = read_sample(dataset, row)
    s = core.scale(image)
    noise = core.noise_sigma(s)
    sig_w = core.white_noise_sigma(s)
    raw_xy, _ = core.detect(s)
    ref_nn = core.geometry(ref, s.shape)[0] if len(ref) > 1 else np.ones(len(ref))
    ref_nn_abs = (
        cKDTree(ref).query(ref, 2)[0][:, 1] if len(ref) > 1 else np.full(len(ref), np.inf)
    )
    ref_z = core.raw_evidence(s, ref, noise)
    base = dict(
        image_id=row["image_id"],
        group_id=row["group_id"],
        split=row["split"],
        domain=row["domain"],
        noise_level=row["noise_level"],
    )
    imgs, cols, miss = [], [], []
    for m in methods:
        enh = core.enhance(m, s, sig_w)
        xy, prom = core.detect(enh)
        conf, img_conf = core.starter_confidence(prom, noise)
        met = localization_metrics(xy, ref, TOL)
        pairs, dist = match_coordinates(xy, ref, TOL)
        feats, counts = core.column_features(
            s, m, xy, prom, noise, sig_w, raw_xy, boot=m in boot_methods, k=k
        )
        imgs.append(
            dict(
                **base,
                method=m,
                n_ref=len(ref),
                n_pred=len(xy),
                starter_conf=img_conf,
                noise_sigma=noise,
                white_sigma=sig_w,
                boot_count_cv=(float(np.std(counts) / max(np.mean(counts), 1)) if counts is not None else np.nan),
                boot_count_bias=(float((np.mean(counts) - len(xy)) / max(len(xy), 1)) if counts is not None else np.nan),
                **{k_: v for k_, v in met.items()},
            )
        )
        tp = np.zeros(len(xy), bool)
        err = np.full(len(xy), np.nan)
        ref_of = np.full(len(xy), -1)
        tp[pairs[:, 0]] = True
        err[pairs[:, 0]] = dist
        ref_of[pairs[:, 0]] = pairs[:, 1]
        # signed spacing change for the measurement view: nn distance among
        # predictions vs. nn distance of the matched reference column
        pred_nn_abs = (
            cKDTree(xy).query(xy, 2)[0][:, 1] if len(xy) > 1 else np.full(len(xy), np.nan)
        )
        for i in range(len(xy)):
            cols.append(
                dict(
                    **base,
                    method=m,
                    x=xy[i, 0],
                    y=xy[i, 1],
                    tp=bool(tp[i]),
                    err=err[i],
                    conf_starter=conf[i],
                    ref_nn_abs=ref_nn_abs[ref_of[i]] if ref_of[i] >= 0 else np.nan,
                    pred_nn_abs=pred_nn_abs[i],
                    **{f: float(v[i]) for f, v in feats.items()},
                )
            )
        matched = np.zeros(len(ref), bool)
        matched[pairs[:, 1]] = True
        for j in np.where(~matched)[0]:
            miss.append(
                dict(
                    **base,
                    method=m,
                    x=ref[j, 0],
                    y=ref[j, 1],
                    ref_nn_rel=ref_nn[j],
                    ref_nn_abs=ref_nn_abs[j],
                    ref_raw_z=ref_z[j],
                )
            )
    return imgs, cols, miss


def run(dataset, out, methods, split=None, groups=None, boot_methods=(), k=12, workers=4):
    rows = read_manifest(dataset, split)
    if groups is not None:
        rows = [r for r in rows if r["group_id"] in groups]
    jobs = [(dataset, r, methods, set(boot_methods), k) for r in rows]
    with Pool(workers) as pool:
        res = pool.map(_one, jobs, chunksize=4)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(["images", "columns", "missed"]):
        pd.DataFrame([r for x in res for r in x[i]]).to_parquet(out / f"{name}.parquet")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--methods", default=",".join(core.ENHANCERS))
    p.add_argument("--boot", default="")
    p.add_argument("--k", type=int, default=12)
    p.add_argument("--split", default=None)
    p.add_argument("--max-scenes", type=int, default=None)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    groups = None
    if a.max_scenes:
        allg = sorted({r["group_id"] for r in read_manifest(a.data, a.split)})
        groups = set(allg[: a.max_scenes])
    run(
        a.data,
        a.out,
        a.methods.split(","),
        a.split,
        groups,
        [m for m in a.boot.split(",") if m],
        a.k,
        a.workers,
    )
