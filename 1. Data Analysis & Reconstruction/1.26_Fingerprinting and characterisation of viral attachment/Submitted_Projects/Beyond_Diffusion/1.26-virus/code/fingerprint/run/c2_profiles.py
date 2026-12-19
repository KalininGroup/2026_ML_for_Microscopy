"""Stage 3: motion profiles of every cluster on the primary population.

The profile is what makes a cluster a *phenotype* rather than a label, and it
is what prevents two physically different clusters from being merged later
because their biological prevalence patterns look alike.

Nothing is refitted; descriptors are read from the saved feature tables.

Usage:
    python run/c2_profiles.py [--resume]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from catalog import fingerprints as FP
from catalog import profiles as PRO
from catalog.config import OUT, PRIMARY
from vfpfull.ckpt import Progress

ap = argparse.ArgumentParser()
ap.add_argument("--resume", action="store_true")
args = ap.parse_args()

TAB = OUT / "tables"
CK = OUT / "_checkpoints"
LOG = OUT / "logs" / "c2_profiles.txt"
if not args.resume:
    LOG.write_text("", encoding="utf-8")

INV = FP.model_inventory()
META = {fam: FP.load_meta(fam) for fam in INV.family.unique()}
POP = {fam: m.index[FP.population_mask(m, PRIMARY)] for fam, m in META.items()}

pr = Progress("Catalogue 2/5 - cluster motion profiles", len(INV) + 1, LOG)
pr.note(f"primary population: {PRIMARY}; "
        + ", ".join(f"{k}: {len(v):,} trajectories" for k, v in POP.items()))

FEAT = {}
t0 = time.time()
for fam in INV.family.unique():
    FEAT[fam] = PRO.load_features(fam)
    pr.note(f"features loaded for {fam}: {FEAT[fam].shape}")

for row in INV.itertuples(index=False):
    p = CK / f"{row.family}__{row.model_id}__profile.parquet"
    if args.resume and p.exists():
        pr.step(f"{row.family}/{row.model_id}", extra="cached")
        continue
    try:
        lab = FP.load_labels(row.labels_path)
        d = PRO.cluster_profiles(lab, FEAT[row.family], POP[row.family])
        if d.empty:
            pd.DataFrame({"_empty": [True]}).to_parquet(p)
        else:
            d["family"] = row.family
            d["model_id"] = row.model_id
            d["analysis"] = row.analysis
            d.reset_index(drop=True).to_parquet(p)
        pr.step(f"{row.family}/{row.model_id}", extra=f"{len(d)} clusters")
    except Exception as exc:                                   # noqa: BLE001
        pr.step(f"{row.family}/{row.model_id}", failed=True, extra=str(exc)[:140])

out = []
for row in INV.itertuples(index=False):
    p = CK / f"{row.family}__{row.model_id}__profile.parquet"
    if not p.exists():
        continue
    d = pd.read_parquet(p)
    if "_empty" in d.columns:
        continue
    out.append(d)
PROF = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
PROF["descriptive_motion_label"] = PROF.apply(PRO.descriptive_label, axis=1)
PROF.to_parquet(TAB / "cluster_motion_profiles_primary.parquet")
pr.note(f"\nprofiles: {len(PROF):,} clusters in {(time.time()-t0)/60:.1f} min")
if len(PROF):
    pr.note("\ntechnically flagged clusters: "
            f"{int(PROF.technical_quality_flag.sum()):,} of {len(PROF):,}"
            f"\ntemporal-interaction clusters: "
            f"{int(PROF.temporal_interaction_phenotype.sum()):,}")
    pr.note("\nmost common descriptive motion labels:\n"
            + PROF.descriptive_motion_label.value_counts().head(12).to_string())
pr.step("collect")
pr.finish(str(TAB))
