"""P7 for 1.18 (trustworthy-atoms): headroom check on the 10 experimental images.

Same finder (atoms_challenge.baseline.predict), same matcher/metrics, 2 px tolerance.
  1. baseline raw / gaussian (reproduction),
  2. honest transfer: (sigma, min_distance, threshold) picked on the synthetic *validation*
     split (ladder-30) and applied unchanged to experimental,
  3. ORACLE upper bound: the same grid picked on the experimental labels themselves
     (test-label tuning; reported only as an upper bound, never as a result),
  4. error anatomy: FN/FP near the border, reference columns closer than min_distance.

Usage (from dl4em/michack3-trustworthy-atoms):
  PYTHONPATH=src .venv/bin/python ../p7/atoms_p7.py
"""

import itertools
import json
import time

import numpy as np
from scipy.spatial.distance import cdist

from atoms_challenge.baseline import predict
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import localization_metrics, match_coordinates, pooled

EXP = "data/prepared/experimental"
SYN = "data/prepared/ladder-30"
GRID = list(itertools.product((0.0, 0.5, 0.75, 1.0, 1.5), (2, 3, 4, 5), (0.1, 0.15, 0.2, 0.25, 0.3, 0.4)))


def load(ds, split):
    return [(r["image_id"], *read_sample(ds, r)) for r in read_manifest(ds, split)]


def score(samples, sigma, md, thr):
    rows = []
    for iid, im, xy in samples:
        p = predict(im, sigma, md, thr)
        rows.append({"image_id": iid, **localization_metrics(p["xy"], xy, 2.0)})
    return pooled(rows)


def best(samples):
    res = [(score(samples, *g)["f1"], g) for g in GRID]
    return max(res, key=lambda x: x[0])


def anatomy(samples, sigma, md, thr):
    out = {"fn_border": 0, "fn_total": 0, "fp_border": 0, "fp_total": 0, "ref_pairs_closer_than_md": 0, "n_ref": 0}
    for _, im, xy in samples:
        p = predict(im, sigma, md, thr)["xy"]
        pairs, _ = match_coordinates(p, xy, 2.0)
        h, w = im.shape
        border = lambda q: (q[:, 0] < 4) | (q[:, 1] < 4) | (q[:, 0] > w - 5) | (q[:, 1] > h - 5)
        fn = np.setdiff1d(np.arange(len(xy)), pairs[:, 1])
        fp = np.setdiff1d(np.arange(len(p)), pairs[:, 0])
        out["fn_total"] += len(fn); out["fn_border"] += int(border(xy[fn]).sum()) if len(fn) else 0
        out["fp_total"] += len(fp); out["fp_border"] += int(border(p[fp]).sum()) if len(fp) else 0
        d = cdist(xy, xy); np.fill_diagonal(d, np.inf)
        out["ref_pairs_closer_than_md"] += int((d < md).sum() // 2)
        out["n_ref"] += len(xy)
    return out


if __name__ == "__main__":
    t0 = time.time()
    exp = load(EXP, "test")
    syn_val = load(SYN, "validation")
    res = {
        "baseline_raw": score(exp, 0.0, 4, 0.25),
        "baseline_gaussian": score(exp, 1.0, 4, 0.25),
    }
    f1v, gv = best(syn_val)
    res["synval_selected_params"] = {"sigma": gv[0], "min_distance": gv[1], "threshold": gv[2], "synval_f1": f1v}
    res["synval_selected_on_experimental"] = score(exp, *gv)
    f1o, go = best(exp)
    res["ORACLE_params_tuned_on_test"] = {"sigma": go[0], "min_distance": go[1], "threshold": go[2]}
    res["ORACLE_on_experimental"] = score(exp, *go)
    res["anatomy_raw"] = anatomy(exp, 0.0, 4, 0.25)
    res["anatomy_oracle"] = anatomy(exp, *go)
    res["runtime_s"] = round(time.time() - t0, 1)
    print(json.dumps(res, indent=1))
