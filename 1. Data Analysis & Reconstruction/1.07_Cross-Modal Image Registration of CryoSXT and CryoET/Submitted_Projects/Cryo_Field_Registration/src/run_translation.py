"""P0: localisation with the pose known, which is the realistic correlative case.

In a real correlative session the stage coordinates and the two pixel sizes are
known to within a few per cent, so rotation, mirror and scale are approximately
given and the open question is *where in the large low-resolution field does this
small high-resolution field sit*. This experiment asks exactly that: the engine
is handed the true mirror, rotation and scale (and, in the TOL rows, a
deliberately wrong one) and must find the translation.

It is the same production code path as the full search -- the same descriptor,
the same masked correlation, the same reliability score -- with the rotation and
scale grid collapsed to one point.

Writes results/translation.csv and results/translation_summary.json.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import micro_reg as mr  # noqa: E402
import plant as pl  # noqa: E402
from run_plants import load_fixed, MOSAIC, MOSAIC_ALT, MOVING_SHAPE  # noqa: E402

RES = os.path.join(ROOT, "results")
CACHE = {}
MIN_OVERLAP = 0.6


def init_worker():
    CACHE["fixed"] = load_fixed(MOSAIC)
    CACHE["alt"] = load_fixed(MOSAIC_ALT)


def one(args):
    kind, seed, cfg = args
    rng = np.random.default_rng(seed)
    fixed, fmask = CACHE["fixed"]
    src = CACHE["alt"][0] if cfg.get("wrong_pair") else fixed
    kw = {k: v for k, v in cfg.items()
          if k in ("snr", "partial", "remap", "scramble", "pure_noise", "n_blobs",
                   "select_structure")}
    moving, mmask, A_true, params = pl.make_plant(src, rng,
                                                  moving_shape=MOVING_SHAPE, **kw)
    mt, tt, st = pl.decompose(A_true)
    # the pose handed to the engine, optionally perturbed
    th = tt + cfg.get("dtheta", 0.0)
    sc = st * cfg.get("dscale", 1.0)
    fb = mr.bandpass(fixed, fmask, 1.5, 25.0)
    mb = mr.bandpass(moving, mmask, 1.5, 25.0)
    dfun = mr.DESCRIPTORS[cfg.get("descriptor", "mind")]
    F = dfun(fb, fmask)
    t0 = time.time()
    r = mr._eval_point(F, dfun, fmask, mb, mmask, mt, th, sc, MIN_OVERLAP)
    if r is None:
        return None
    A_hat = mr.similarity_affine(mt, th, sc, r["shift"], moving.shape)
    err = pl.corner_rmse(A_true, A_hat, moving.shape)
    # the reliability score, computed the same way as everywhere else
    best = dict(mirror=mt, theta_deg=th, scale=sc, shift=r["shift"],
                affine=A_hat)
    q, nq = mr.quadrant_consistency(fb, mb, fmask, mmask, best,
                                    descriptor=cfg.get("descriptor", "mind"))
    # margin here is the peak against the best competitor more than 10 px away,
    # since the rotation/scale grid has collapsed to a single point
    return dict(kind=kind, seed=seed, descriptor=cfg.get("descriptor", "mind"),
                remap=params["remap"], snr=round(params["snr"], 3),
                partial=params["partial"] if params["partial"] else 1.0,
                dtheta=cfg.get("dtheta", 0.0), dscale=cfg.get("dscale", 1.0),
                corner_rmse_px=round(err, 3), score=round(r["score"], 4),
                psr=round(r["psr"], 2), quad_rms_px=round(q, 2), n_quad=nq,
                reliable=mr.verdict(r["psr"], 1e9, q),
                seconds=round(time.time() - t0, 2))


def main():
    jobs = []
    n = 15
    for i in range(n):
        for rm in ("none", "gamma", "invert", "nonmonotonic"):
            jobs.append((f"P0_{rm}", 6000 + i, dict(remap=rm, snr=4.0)))
    for i in range(n):
        jobs.append(("P0_partial_fov", 6100 + i,
                     dict(remap="nonmonotonic", snr=4.0, partial=0.45)))
    snrs = np.exp(np.linspace(np.log(8.0), np.log(0.4), n))
    for i in range(n):
        jobs.append(("P0_snr", 6200 + i,
                     dict(remap="nonmonotonic", snr=float(snrs[i]))))
    # descriptor ablation on the hardest contrast change
    for i in range(n):
        for d in ("gradmag", "intensity"):
            jobs.append((f"P0_ablation_{d}", 6000 + i,
                         dict(remap="nonmonotonic", snr=4.0, descriptor=d)))
    # pose-error tolerance: how wrong may the handed-in pose be?
    for i in range(n):
        for dth in (2.0, 5.0, 10.0):
            jobs.append((f"P0_pose_err_{dth:g}deg", 6300 + i,
                         dict(remap="nonmonotonic", snr=4.0, dtheta=dth)))
    # corruptions: these must be marked unreliable
    for i in range(n):
        jobs.append(("C1_scrambled", 6400 + i,
                     dict(remap="nonmonotonic", snr=4.0, scramble=True)))
        jobs.append(("C2_pure_noise", 6400 + i,
                     dict(remap="nonmonotonic", snr=4.0, pure_noise=True)))
        jobs.append(("C3_wrong_pair", 6400 + i,
                     dict(remap="nonmonotonic", snr=4.0, wrong_pair=True)))
        jobs.append(("C4_clean_twin", 6400 + i,
                     dict(remap="nonmonotonic", snr=4.0)))
        jobs.append(("P4_featureless", 6500 + i,
                     dict(remap="nonmonotonic", snr=4.0, select_structure=False)))

    t0 = time.time()
    with Pool(3, initializer=init_worker) as p:
        rows = [r for r in p.map(one, jobs, chunksize=4) if r]
    wall = time.time() - t0

    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "translation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    groups = {}
    for r in rows:
        groups.setdefault(r["kind"], []).append(r)
    summary = {"wall_seconds": round(wall, 1), "n_jobs": len(jobs),
               "n_returned": len(rows), "min_overlap_frac": MIN_OVERLAP,
               "groups": {}}
    for k, g in sorted(groups.items()):
        e = [r["corner_rmse_px"] for r in g]
        summary["groups"][k] = dict(
            n=len(g),
            median_corner_rmse_px=round(float(np.median(e)), 3),
            p90_corner_rmse_px=round(float(np.percentile(e, 90)), 3),
            n_within_2px=int(sum(1 for v in e if v <= 2.0)),
            n_within_5px=int(sum(1 for v in e if v <= 5.0)),
            median_psr=round(float(np.median([r["psr"] for r in g])), 2),
            median_quad_rms_px=round(float(np.median([r["quad_rms_px"] for r in g])), 2),
            n_reliable=int(sum(1 for r in g if r["reliable"] == "PASS")),
            median_seconds=round(float(np.median([r["seconds"] for r in g])), 3),
        )
    with open(os.path.join(RES, "translation_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    for k, v in summary["groups"].items():
        print(f"{k:24s} n={v['n']:3d} median={v['median_corner_rmse_px']:8.2f} px "
              f"<=2px {v['n_within_2px']}/{v['n']}  psr={v['median_psr']:5.2f} "
              f"reliable {v['n_reliable']}/{v['n']}")
    print(f"wall {wall:.0f} s, {len(rows)}/{len(jobs)} trials returned")


if __name__ == "__main__":
    main()
