"""Starter vs trust-layer table from official evaluator outputs.

Usage: python compare.py STARTER_OUTPUT_DIR TRUST_OUTPUT_DIR
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def aurc(per_image):
    d = per_image.sort_values(["image_confidence", "image_id"], ascending=[False, True])
    fail = (d.f1 < 0.8).to_numpy()
    return float(np.mean(np.cumsum(fail) / np.arange(1, len(fail) + 1)))


def auroc(y, s):
    y = np.asarray(y, bool)
    rk = rankdata(s)
    n1, n0 = y.sum(), (~y).sum()
    return float((rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def row(tag, summary, per_image):
    sel = {r["requested_coverage"]: r for r in summary["selective"]}
    return {
        "method": tag,
        "F1": summary["all_images"]["f1"],
        "err_px": summary["all_images"]["mean_error_px"],
        "spearman": per_image.image_confidence.corr(per_image.f1, method="spearman"),
        "AURC": aurc(per_image),
        "fail@25": sel[0.25]["accepted_failure_rate"],
        "fail@50": sel[0.5]["accepted_failure_rate"],
        "fail@75": sel[0.75]["accepted_failure_rate"],
        "yield@75": sel[0.75]["reliable_yield"],
        "fail_all": float((per_image.f1 < 0.8).mean()),
    }


def main(starter, trust):
    starter, trust = Path(starter), Path(trust)
    rows = []
    s = json.loads((starter / "summary.json").read_text())["methods"]
    p = pd.read_csv(starter / "per_image.csv")
    for m in ["raw", "gaussian"]:
        rows.append(row("starter " + m, s[m], p[p.method == m]))
    for m in ["raw", "gaussian", "raw_zfilter"]:
        d = trust / f"eval-{m}"
        rows.append(row("trust " + m, json.loads((d / "summary.json").read_text())["methods"][m],
                        pd.read_csv(d / "per_image.csv")))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    det = pd.read_csv(trust / "features_detections.csv")
    for m, g in det.groupby("method"):
        print(f"{m}: detection AUROC starter {auroc(g.is_tp, g.starter_conf):.3f}  z {auroc(g.is_tp, g.z):.3f}")
    img = pd.read_csv(trust / "features_images.csv")
    r = img[(img.method == "raw") & img.a_quant.notna()]
    if len(r):
        ratio = (r.a / r.a_quant).groupby(r.noise_level).median()
        print("noise model a / true 1/dose, median by level:", ratio.round(2).to_dict())
    # per-noise-level failure rate for raw, starter vs trust z filter
    pz = pd.read_csv(trust / "eval-raw_zfilter" / "per_image.csv")
    ps = p[p.method == "raw"]
    lvl = pd.DataFrame({
        "starter_raw_F1": ps.groupby("noise_level").f1.mean(),
        "zfilter_F1": pz.groupby("noise_level").f1.mean(),
        "starter_raw_pass": ps.groupby("noise_level").f1.apply(lambda f: (f >= 0.8).mean()),
        "zfilter_pass": pz.groupby("noise_level").f1.apply(lambda f: (f >= 0.8).mean()),
    })
    print(lvl.round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
