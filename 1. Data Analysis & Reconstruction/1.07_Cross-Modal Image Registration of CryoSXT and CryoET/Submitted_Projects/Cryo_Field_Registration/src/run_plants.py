"""Run the frozen plant/corruption battery (results/CONTROL_BATTERY.md).

Usage: python -I src/run_plants.py [--n1 40] [--n2 20] [--n3 20] [--workers 3]
Writes results/plants.csv and results/plants_summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import micro_reg as mr  # noqa: E402
import plant as pl  # noqa: E402

RES = os.path.join(ROOT, "results")
MOSAIC = os.path.join(ROOT, "data", "2D-cryoSXT-Data", "2D-cryoSXT-Data",
                      "g1-work-slab10-X-ray-mosaic_Export.tif")
MOSAIC_ALT = os.path.join(ROOT, "data", "2D-cryoSXT-Data", "2D-cryoSXT-Data",
                          "g1-work-slab15-X-ray-mosaic_Export.tif")

FIXED_SIZE = 300
MOVING_SHAPE = (110, 110)
# Two search settings. NARROW is the realistic one: on a real instrument the
# stage rotation and the two pixel sizes are known to within a few per cent from
# metadata, so the search only has to cover a small residual. GLOBAL assumes
# nothing and scans the whole rotation circle and a 0.6-1.6x scale range.
PYR_NARROW = dict(coarse_size=200, coarse_dtheta=4.0, theta_lo=-20.0, theta_hi=20.0,
                  scale_lo=0.8, scale_hi=1.25, n_scales=7, top_k=10,
                  fine_size=FIXED_SIZE)
PYR_GLOBAL = dict(coarse_size=200, coarse_dtheta=8.0, theta_lo=-180.0,
                  theta_hi=180.0, scale_lo=0.6, scale_hi=1.6, n_scales=7,
                  top_k=10, fine_size=FIXED_SIZE)
PYR = PYR_GLOBAL


def load_fixed(path, size=FIXED_SIZE):
    """Largest square of real content from a mosaic, downsampled to `size`.

    The mosaic is decimated BEFORE the content mask is computed: the morphology
    in content_mask costs ~1 min on the native 6622^2 array and nothing is gained
    by running it there.
    """
    img = mr.read_tiff_gray(path)
    k = max(1, int(max(img.shape) // (3 * size)))
    img = img[::k, ::k]
    m = mr.content_mask(img)
    ys, xs = np.where(m)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    img = img[y0:y1 + 1, x0:x1 + 1]
    f = max(img.shape) / float(size)
    img = ndi.zoom(img, 1.0 / f, order=1, prefilter=False).astype(np.float32)
    return img, np.ones(img.shape, bool)


def one_trial(args):
    kind, seed, cfg = args
    rng = np.random.default_rng(seed)
    fixed, fmask = CACHE["fixed"]
    src = CACHE["fixed_alt"][0] if cfg.get("wrong_pair") else fixed
    pyr = PYR_NARROW if cfg.get("narrow", True) else PYR_GLOBAL
    kw = {k: v for k, v in cfg.items()
          if k in ("snr", "partial", "remap", "scramble", "pure_noise", "n_blobs",
                   "select_structure")}
    if cfg.get("narrow", True):
        # the plant must respect the prior the narrow search assumes
        kw["theta"] = float(rng.uniform(-18.0, 18.0))
        kw["scale"] = float(np.exp(rng.uniform(np.log(0.82), np.log(1.22))))
    moving, mmask, A_true, params = pl.make_plant(
        src, rng, moving_shape=MOVING_SHAPE, **kw)
    t0 = time.time()
    try:
        best = mr.register_pyramid(
            mr.bandpass(fixed, fmask, 1.5, 25.0),
            mr.bandpass(moving, mmask, 1.5, 25.0), fmask, mmask, **pyr)
    except Exception as e:  # noqa: BLE001
        return dict(kind=kind, seed=seed, error=str(e))
    dt = time.time() - t0
    ff, ffm, mf, mfm = best.pop("_fine_images")
    qrms, nq = mr.quadrant_consistency(ff, mf, ffm, mfm, best)
    A_hat = best["affine"]
    rms = pl.corner_rmse(A_true, A_hat, moving.shape)
    mh, th, sh = pl.decompose(A_hat)
    # decompose BOTH matrices with the same function, so the comparison cannot be
    # a convention mismatch
    mt, tt, st = pl.decompose(A_true)
    out = dict(
        kind=kind, seed=seed, search="narrow" if cfg.get("narrow", True) else "global",
        seconds=round(dt, 2),
        true_mirror=mt, true_theta=round(tt, 3),
        true_scale=round(st, 5), snr=params["snr"],
        crop_bp_std=params["crop_bp_std"],
        partial=params["partial"] if params["partial"] is not None else 1.0,
        est_mirror=mh, est_theta=round(th, 3), est_scale=round(sh, 5),
        corner_rmse_px=round(rms, 3),
        mirror_ok=bool(mh == mt),
        theta_err_deg=round(mr._angdiff(th, tt), 3) if mh == mt else float("nan"),
        scale_rel_err=round(abs(sh / st - 1.0), 5),
        score=round(best["score"], 4), psr=round(best["psr"], 2),
        margin=round(best["margin"], 4), quad_rms_px=round(qrms, 2), n_quad=nq,
        verdict=mr.verdict(best["psr"], best["margin"], qrms),
        n_coarse=best["n_coarse"],
    )
    return out


CACHE = {}


def init_worker():
    CACHE["fixed"] = load_fixed(MOSAIC)
    CACHE["fixed_alt"] = load_fixed(MOSAIC_ALT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n1", type=int, default=40)
    ap.add_argument("--n1w", type=int, default=12)
    ap.add_argument("--n4", type=int, default=12)
    ap.add_argument("--nc", type=int, default=8)
    ap.add_argument("--n2", type=int, default=20)
    ap.add_argument("--n3", type=int, default=20)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()

    jobs = []
    for i in range(a.n1):
        jobs.append(("P1_narrow", 1000 + i, dict(snr=4.0, narrow=True)))
    for i in range(a.n1w):
        jobs.append(("P1W_global", 1500 + i, dict(snr=4.0, narrow=False)))
    for i in range(a.n2):
        jobs.append(("P2_partial_fov", 2000 + i,
                     dict(snr=4.0, partial=0.45, narrow=True)))
    snrs = np.exp(np.linspace(np.log(8.0), np.log(0.5), max(a.n3, 1)))
    for i in range(a.n3):
        jobs.append(("P3_snr", 3000 + i, dict(snr=float(snrs[i]), narrow=True)))
    for i in range(a.n4):
        jobs.append(("P4_featureless", 3500 + i,
                     dict(snr=4.0, narrow=True, select_structure=False)))
    # corruptions, with the clean twin on the same seed
    for i in range(a.nc):
        jobs.append(("C1_scrambled", 4000 + i,
                     dict(snr=4.0, scramble=True, narrow=True)))
        jobs.append(("C2_pure_noise", 4000 + i,
                     dict(snr=4.0, pure_noise=True, narrow=True)))
        jobs.append(("C3_wrong_pair", 4000 + i,
                     dict(snr=4.0, wrong_pair=True, narrow=True)))
        jobs.append(("C4_clean_twin", 4000 + i, dict(snr=4.0, narrow=True)))

    t0 = time.time()
    if a.workers > 1:
        with Pool(a.workers, initializer=init_worker) as p:
            rows = p.map(one_trial, jobs, chunksize=1)
    else:
        init_worker()
        rows = [one_trial(j) for j in jobs]
    wall = time.time() - t0
    rows = [r for r in rows if "error" not in r]

    os.makedirs(RES, exist_ok=True)
    keys = list(rows[0].keys())
    with open(os.path.join(RES, "plants.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    def sel(k):
        return [r for r in rows if r["kind"] == k]

    def med(v):
        return float(np.median(v)) if len(v) else float("nan")

    summary = {"wall_seconds": round(wall, 1), "n_jobs": len(jobs),
               "n_returned": len(rows), "groups": {}}
    for k in ["P1_narrow", "P1W_global", "P2_partial_fov", "P3_snr",
              "P4_featureless", "C1_scrambled", "C2_pure_noise", "C3_wrong_pair",
              "C4_clean_twin"]:
        g = sel(k)
        if not g:
            continue
        ok = [r for r in g if r["mirror_ok"]]
        summary["groups"][k] = dict(
            n=len(g),
            n_mirror_ok=len(ok),
            median_corner_rmse_px=round(med([r["corner_rmse_px"] for r in g]), 3),
            median_theta_err_deg=round(med([r["theta_err_deg"] for r in ok]), 3),
            median_scale_rel_err=round(med([r["scale_rel_err"] for r in ok]), 5),
            n_pass=sum(1 for r in g if r["verdict"] == "PASS"),
            n_fail=sum(1 for r in g if r["verdict"] == "FAIL"),
            median_psr=round(med([r["psr"] for r in g]), 2),
            median_margin=round(med([r["margin"] for r in g]), 3),
            median_quad_rms_px=round(med([r["quad_rms_px"] for r in g]), 2),
            median_seconds=round(med([r["seconds"] for r in g]), 2),
        )
    # frozen pass criteria
    p1 = summary["groups"].get("P1_narrow", {})
    summary["criteria"] = dict(
        P1_translation=dict(
            value=p1.get("median_corner_rmse_px"), limit=2.0,
            passed=bool(p1.get("median_corner_rmse_px", 1e9) <= 2.0)),
        P1_theta=dict(value=p1.get("median_theta_err_deg"), limit=1.5,
                      passed=bool(p1.get("median_theta_err_deg", 1e9) <= 1.5)),
        P1_scale=dict(value=p1.get("median_scale_rel_err"), limit=0.02,
                      passed=bool(p1.get("median_scale_rel_err", 1e9) <= 0.02)),
        C_all_fail=dict(
            value=sum(summary["groups"].get(k, {}).get("n_pass", 0)
                      for k in ("C1_scrambled", "C2_pure_noise", "C3_wrong_pair")),
            limit=0, passed=None),
        C4_twin_pass=dict(
            value=summary["groups"].get("C4_clean_twin", {}).get("n_pass"),
            limit=summary["groups"].get("C4_clean_twin", {}).get("n"), passed=None),
    )
    summary["criteria"]["C_all_fail"]["passed"] = \
        summary["criteria"]["C_all_fail"]["value"] == 0
    summary["criteria"]["C4_twin_pass"]["passed"] = \
        summary["criteria"]["C4_twin_pass"]["value"] == \
        summary["criteria"]["C4_twin_pass"]["limit"]

    with open(os.path.join(RES, "plants_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    npass = sum(1 for c in summary["criteria"].values() if c["passed"])
    print(f"frozen criteria passed: {npass}/{len(summary['criteria'])}"
          f"  (denominator = {len(summary['criteria'])} criteria, "
          f"{len(rows)}/{len(jobs)} trials returned)")


if __name__ == "__main__":
    main()
