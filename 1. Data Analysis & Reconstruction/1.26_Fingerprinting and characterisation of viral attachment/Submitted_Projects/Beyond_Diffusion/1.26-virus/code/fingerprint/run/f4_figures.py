"""Regenerate the standard progressive figure set from saved labels.

Run after a clustering batch (or after a figure fix) without refitting
anything.  Cluster labels are arbitrary across models and the figures say so.

By default **every** completed configuration gets the full figure set.  Model
selection is never applied here: a low-silhouette k=8 solution gets exactly the
same biological figures as the best-scoring k=2 one, because the choice of k is
a decision for manual review, not for this script.

Usage
    python run/f4_figures.py                 global models, all configurations
    python run/f4_figures.py --multistate    multi-state models as well
    python run/f4_figures.py --only-missing  skip figures already on disk
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from vfpfull import bio, ckpt, figs
from vfpfull.config import COMBINATIONS, OUT, P, ensure_out

ap = argparse.ArgumentParser()
ap.add_argument("--multistate", action="store_true",
                help="also regenerate the multi-state model figures")
ap.add_argument("--only-missing", action="store_true",
                help="skip figures that already exist on disk")
args = ap.parse_args()

ensure_out()
LOG = OUT / "logs" / "stage3_figures.txt"
LOG.write_text("", encoding="utf-8")

F = OUT / "features"
X = pd.concat([pd.read_parquet(F / "F1_primary.parquet"),
               pd.read_parquet(F / "F2_primary.parquet"),
               pd.read_parquet(F / "F3_primary.parquet")], axis=1)
META = pd.read_parquet(F / "trajectory_metadata.parquet")
design = bio.well_design(META)


def model_figures(key, rep, algo, lab, meta_all, ncomp, sil, pr):
    """The full nine-figure set for one partition."""
    mr = meta_all.loc[lab.index]
    nk = int(lab[lab != -1].nunique())
    ttl = (f"{rep} | {algo} | k={nk} | n={len(lab):,} | "
           f"PCA90 ({ncomp} comp) | sil={sil:.3f}"
           if np.isfinite(sil) else
           f"{rep} | {algo} | k={nk} | n={len(lab):,} | PCA90 ({ncomp} comp)")
    W = bio.well_vectors(lab, mr)
    C = pd.crosstab(mr["cell_condition"],
                    lab.astype(object).where(lab != -1, bio.NOISE).astype(str),
                    normalize="index")
    Pw = bio.pairwise_well_distances(W, design.reindex(W.index))
    jobs = [
        (figs.cluster_sizes, (lab, ttl),
         P("figures", "clustering", f"{key}_sizes.png")),
        (figs.prevalence_by_well, (W, design.reindex(W.index), ttl),
         P("figures", "biological", f"{key}_by_well.png")),
        (figs.prevalence_by_condition, (C, ttl),
         P("figures", "biological", f"{key}_by_condition.png")),
        (figs.prevalence_heatmap, (C, ttl),
         P("figures", "biological", f"{key}_heatmap.png")),
        (figs.d1_vs_d2, (W, design.reindex(W.index), ttl),
         P("figures", "repeatability", f"{key}_d1_d2.png")),
        (figs.distance_summary, (Pw, ttl),
         P("figures", "repeatability", f"{key}_distances.png")),
        (figs.state_composition, (lab, mr, X, ttl),
         P("figures", "interpretation", f"{key}_states.png")),
        (figs.single_multi_composition, (lab, mr, ttl),
         P("figures", "interpretation", f"{key}_single_multi.png")),
        (figs.physical_profile, (lab, X, ttl),
         P("figures", "interpretation", f"{key}_physical.png")),
    ]
    n = 0
    for fn, a, path in jobs:
        if args.only_missing and path.exists():
            continue
        try:
            fn(*a, path)
            n += 1
        except Exception as exc:
            pr.note(f"  {path.name}: {type(exc).__name__}: {exc}")
    return n


# =============================================== global models (all 168)
MASTER = pd.read_csv(OUT / "clustering" / "model_comparison_master.csv")
pr = ckpt.Progress("Stage 3/6 - figures (ALL configurations)",
                   len(MASTER) + 21, LOG)
pr.note(f"{len(MASTER)} global configurations; no silhouette-based selection "
        f"is applied - every valid k gets the full figure set")

scores, total = {}, 0
for j in sorted((OUT / "clustering").glob("metrics_*_*.csv")):
    parts = j.stem.split("_")
    if parts[-1] not in ("kmeans", "gmm", "hdbscan"):
        continue
    algo, tag = parts[-1], "_".join(parts[1:-1])
    rep = next((c for c in COMBINATIONS if c.replace("+", "") == tag), tag)
    try:
        figs.metrics_vs_k(pd.read_csv(j), rep, algo,
                          P("figures", "clustering", f"metrics_{tag}_{algo}.png"))
        total += 1
    except Exception as exc:
        pr.note(f"  metrics_{tag}_{algo}: {type(exc).__name__}: {exc}")
    pr.step(f"metrics_{tag}_{algo}")

for r in MASTER.to_dict("records"):
    key, rep, algo = r["model_id"], r["representation"], r["algorithm"]
    tag = rep.replace("+", "")
    lp = OUT / "clustering" / "labels" / f"{key}.parquet"
    if not lp.exists():
        pr.step(key, failed=True, extra="labels missing")
        continue
    if tag not in scores:
        sp = OUT / "pca" / f"scores_{tag}.parquet"
        scores[tag] = pd.read_parquet(sp) if sp.exists() else None
    S = scores[tag]
    lab = pd.read_parquet(lp)["cluster"]
    n = model_figures(key, rep, algo, lab, META,
                      S.shape[1] if S is not None else -1,
                      float(r.get("silhouette", np.nan)), pr)
    total += n
    pr.step(key, extra=f"{n} figures")

# ======================================= multi-state models (all 162)
if args.multistate:
    MS = OUT / "multistate" / "multistate_model_comparison.csv"
    if MS.exists():
        MSM = pd.read_csv(MS)
        pr.note(f"\n{len(MSM)} multi-state configurations")
        pr.total += len(MSM)
        meta_ms = META[META.is_multistate == 1]
        for r in MSM.to_dict("records"):
            key = r["model_id"]
            lp = OUT / "multistate" / "labels" / f"{key}.parquet"
            if not lp.exists():
                pr.step(key, failed=True, extra="labels missing")
                continue
            lab = pd.read_parquet(lp)["cluster"]
            n = model_figures(key, r["representation"], r["algorithm"], lab,
                              meta_ms, int(r.get("n_components", -1)),
                              float(r.get("silhouette", np.nan)), pr)
            total += n
            pr.step(key, extra=f"{n} figures")

pr.note(f"\n{total} figures written")
pr.finish(str(OUT / "figures"))
