"""Stage 14 - detailed primary versus extended comparison on matched populations.

Everything here is computed on the 4,389 trajectories for which BOTH manifests
are complete, so that no difference can be attributed to a different sample.

Per extended descriptor:
  why it was added, its availability, its measured reliability, and whether it
  is complementary to the primary descriptor closest to it (measured as the
  partial information it carries once the primary set is regressed out).

Per fingerprint combination:
  dimensionality, clustering quality, stability, agreement with the DC-MSS
  state structure, technical sensitivity, and whether the extended partition
  differs from the primary one at all.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import checkpoint as ck

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr

from vfp import cluster as cl, io, manifests, pca_tools as pt
from vfp.config import OUT, STATES, RunConfig, ensure_out
from vfp.preprocess import Preprocessor, PreprocessOptions

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
fs = io.load_fingerprints(augmented=True, derived=True)
LOG: list[str] = []


def log(m):
    print(m)
    LOG.append(m)


def population(level):
    return pd.Index(pd.read_csv(
        OUT / "preprocessing" / f"population_{level}_full.csv")["track_id"])


MATCHED = population("primary").intersection(population("extended"))
log(f"matched population: {len(MATCHED)} trajectories "
    f"(primary {len(population('primary'))}, extended "
    f"{len(population('extended'))})")

CAT = pd.read_csv(OUT / "review" / "feature_catalogue.csv").set_index("column")
STRUCT = pd.read_parquet(OUT / "comparison" / "state_structure.parquet")

# ------------------------------------------- 1. the extended descriptors
prim = {s.column for b in ["F1", "F2", "F3"] for s in manifests.primary(b)}
ext_specs = [s for b in ["F1", "F2", "F3"] for s in manifests.extended(b)]
extra = [s for s in ext_specs if s.column not in prim]
log(f"\n=== 1. the {len(extra)} descriptors the extended manifest adds ===")

# complementarity: how much of each addition is NOT explained by the primary set
pp_prim = Preprocessor(manifests.combo_specs("F1+F2+F3", "primary"),
                       PreprocessOptions())
Zp = pp_prim.fit_transform(fs, MATCHED)
A = np.column_stack([np.ones(len(Zp)), Zp.to_numpy(dtype=float)])

rows = []
for s in extra:
    v = fs.column(s.column).reindex(Zp.index)
    if not np.issubdtype(v.dtype, np.number):
        rows.append({"column": s.column, "block": s.block, "group": s.group,
                     "reason": s.note, "role": s.role})
        continue
    v = v.replace([np.inf, -np.inf], np.nan)
    ok = v.notna().to_numpy()
    y = v.to_numpy(dtype=float)[ok]
    beta, *_ = np.linalg.lstsq(A[ok], y, rcond=None)
    resid = y - A[ok] @ beta
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float((resid ** 2).sum()) / sst if sst > 0 else np.nan
    # nearest primary partner
    best_c, best_r = None, 0.0
    for c in prim:
        u = fs.column(c).reindex(Zp.index)
        if not np.issubdtype(u.dtype, np.number):
            continue
        u = u.replace([np.inf, -np.inf], np.nan)
        m = ok & u.notna().to_numpy()
        if m.sum() < 100:
            continue
        r = spearmanr(v[m], u[m]).statistic
        if abs(r) > abs(best_r):
            best_c, best_r = c, r
    cat = CAT.loc[s.column] if s.column in CAT.index else None
    rows.append({
        "column": s.column, "block": s.block, "group": s.group, "role": s.role,
        "transform": s.transform, "reason_for_inclusion": s.note,
        "availability_pct": float(100 * v.notna().mean()),
        "r2_explained_by_primary_set": r2,
        "unique_variance_fraction": (1 - r2) if pd.notna(r2) else np.nan,
        "nearest_primary_descriptor": best_c,
        "spearman_with_nearest_primary": best_r,
        "downsampling_rmse_over_iqr":
            (cat.get("downsampling_rmse_over_iqr") if cat is not None else None),
        "catalogue_limitations":
            (cat.get("limitations") if cat is not None else None),
    })
EXT = pd.DataFrame(rows)
EXT.to_csv(P("interpretation", "extended_descriptor_assessment.csv"), index=False)

num = EXT[EXT.unique_variance_fraction.notna()].sort_values(
    "unique_variance_fraction")
log("  complementarity (1 - R^2 against the full primary set; low = redundant):")
for t in num.itertuples():
    log(f"    {t.column:48s} unique {100*t.unique_variance_fraction:5.1f}%  "
        f"nearest primary: {t.nearest_primary_descriptor} "
        f"(rho={t.spearman_with_nearest_primary:+.2f})")
log(f"  {int((num.unique_variance_fraction < 0.10).sum())} of {len(num)} additions "
    f"carry under 10% unique variance; "
    f"{int((num.unique_variance_fraction > 0.50).sum())} carry over 50%")

# --------------------------- 2. per-combination comparison, matched population
log("\n=== 2. fingerprint-by-fingerprint comparison on the matched population ===")


def matched_job(job: dict) -> pd.DataFrame:
    combo, level = job["combination"], job["level"]
    pp = Preprocessor(manifests.combo_specs(combo, level), PreprocessOptions())
    Z = pp.fit_transform(fs, MATCHED)
    p = pt.fit_pca(Z, cfg.seed)
    er = pt.effective_rank(p)
    out = []
    for pin, n in [("all", Z.shape[1]), ("pc3", min(3, Z.shape[1]))]:
        X = (Z.to_numpy(dtype=float) if n >= Z.shape[1]
             else pt.scores(p, Z, n).to_numpy())
        M, labels = cl.sweep(X, cfg.k_range, cfg.seed,
                             [(m_, s_) for m_ in (50, 100, 150) for s_ in (5, 25)])
        M["level"], M["combination"], M["pca_input"] = level, combo, pin
        M["representation"] = f"{level}:{combo}"
        M["n_components"], M["p_total"] = n, Z.shape[1]
        M["participation_ratio"] = er["participation_ratio"]
        M["pc1_pct"] = 100 * p.explained_variance_ratio_[0]
        M["n_for_90pct"] = pt.n_components_for(p, 0.90)
        tag = f"{level}__{combo.replace('+','')}__matchedpop__{pin}"
        M["job"] = tag
        pd.DataFrame(labels, index=Z.index).to_parquet(
            P("clustering", "labels", f"{tag}.parquet"))
        out.append(M)
    return pd.concat(out, ignore_index=True)


jobs = [{"level": l, "combination": c}
        for l in ("primary", "extended") for c in manifests.COMBINATIONS]
MM = ck.run_checkpointed(
    jobs, matched_job, OUT / "interpretation" / "_checkpoints_matched",
    lambda j: f"matched__{j['level']}__{j['combination'].replace('+','')}",
    n_jobs=3, label="matched")
MM.to_csv(P("interpretation", "matched_population_clustering.csv"), index=False)

km = MM[(MM.algorithm == "kmeans") & MM.silhouette.notna()]
best = km.loc[km.groupby(["level", "combination", "pca_input"]).silhouette.idxmax()]

STAB = (pd.read_csv(OUT / "stability" / "stability_summary.csv")
        if (OUT / "stability" / "stability_summary.csv").exists() else None)
CONF = (pd.read_csv(OUT / "interpretation" / "technical_confounding_full.csv")
        if (OUT / "interpretation" / "technical_confounding_full.csv").exists()
        else None)

rows = []
for combo in manifests.COMBINATIONS:
    for pin in ("all", "pc3"):
        p_ = best[(best.level == "primary") & (best.combination == combo)
                  & (best.pca_input == pin)]
        e_ = best[(best.level == "extended") & (best.combination == combo)
                  & (best.pca_input == pin)]
        if not len(p_) or not len(e_):
            continue
        p_, e_ = p_.iloc[0], e_.iloc[0]
        lp = pd.read_parquet(OUT / "clustering" / "labels" /
                             f"{p_.job}.parquet")[p_.key]
        le = pd.read_parquet(OUT / "clustering" / "labels" /
                             f"{e_.job}.parquet")[e_.key]
        common = lp.index.intersection(le.index)
        agree = cl.compare_partitions(lp.loc[common].to_numpy(),
                                      le.loc[common].to_numpy())
        d = {"combination": combo, "pca_input": pin,
             "p_primary": int(p_.p_total), "p_extended": int(e_.p_total),
             "k_primary": int(p_.n_clusters), "k_extended": int(e_.n_clusters),
             "silhouette_primary": float(p_.silhouette),
             "silhouette_extended": float(e_.silhouette),
             "participation_ratio_primary": float(p_.participation_ratio),
             "participation_ratio_extended": float(e_.participation_ratio),
             "n_for_90pct_primary": int(p_.n_for_90pct),
             "n_for_90pct_extended": int(e_.n_for_90pct),
             "ari_primary_vs_extended": agree["ari"],
             "nmi_primary_vs_extended": agree["nmi"]}
        for name in ["dominant_state", "occupied_state_set"]:
            v = pd.Categorical(STRUCT[name].reindex(common)).codes
            d[f"ari_{name}_primary"] = cl.compare_partitions(
                lp.loc[common].to_numpy(), v)["ari"]
            d[f"ari_{name}_extended"] = cl.compare_partitions(
                le.loc[common].to_numpy(), v)["ari"]
        for q in ["duration_s", "n_spots", "gap_fraction", "frame_interval_s"]:
            for lab, tag in [(lp, "primary"), (le, "extended")]:
                v = fs.QC[q].reindex(lab.index).replace([np.inf, -np.inf], np.nan)
                groups = [v[lab == c].dropna().to_numpy()
                          for c in sorted(lab.unique()) if c >= 0]
                groups = [g for g in groups if len(g) > 1]
                if len(groups) >= 2:
                    H, _ = kruskal(*groups)
                    n = sum(len(g) for g in groups)
                    d[f"eps2_{q}_{tag}"] = float(
                        (H - len(groups) + 1) / (n - len(groups)))
        rows.append(d)
CMP = pd.DataFrame(rows)
CMP.to_csv(P("interpretation", "primary_vs_extended_comparison.csv"), index=False)

log("\n  silhouette, dimensionality and agreement (k-means, matched population):")
for t in CMP[CMP.pca_input == "pc3"].itertuples():
    log(f"    {t.combination:9s} p {t.p_primary:2d}->{t.p_extended:2d}  "
        f"sil {t.silhouette_primary:.3f}->{t.silhouette_extended:.3f}  "
        f"eff.rank {t.participation_ratio_primary:.2f}->"
        f"{t.participation_ratio_extended:.2f}  "
        f"ARI(primary,extended)={t.ari_primary_vs_extended:.3f}")

log("\n  does the extended set reproduce MORE of the DC-MSS structure?")
for t in CMP[CMP.pca_input == "pc3"].itertuples():
    log(f"    {t.combination:9s} ARI with occupied_state_set "
        f"{t.ari_occupied_state_set_primary:.3f} -> "
        f"{t.ari_occupied_state_set_extended:.3f}")

log("\n  technical sensitivity (Kruskal epsilon^2 of duration across clusters):")
for t in CMP[CMP.pca_input == "pc3"].itertuples():
    a = getattr(t, "eps2_duration_s_primary", np.nan)
    b = getattr(t, "eps2_duration_s_extended", np.nan)
    log(f"    {t.combination:9s} {a:.3f} -> {b:.3f}")

if STAB is not None and len(STAB):
    log("\n  stability (from stage 6b, full populations):")
    s = STAB.copy()
    s["level"] = s.representation.str.split(":").str[0]
    s["combination"] = s.representation.str.split(":").str[1]
    piv = s[s.algorithm == "kmeans"].pivot_table(
        index="combination", columns="level",
        values=["subsample_ari", "generalisation_ari"])
    log("    " + piv.round(3).to_string().replace("\n", "\n    "))

# ---------------------------------------------------------------- verdicts
log("\n=== 3. is the additional complexity justified? ===")
for t in CMP[CMP.pca_input == "pc3"].itertuples():
    gains, costs = [], []
    if t.silhouette_extended > t.silhouette_primary + 0.02:
        gains.append(f"silhouette +{t.silhouette_extended-t.silhouette_primary:.3f}")
    elif t.silhouette_extended < t.silhouette_primary - 0.02:
        costs.append(f"silhouette {t.silhouette_extended-t.silhouette_primary:+.3f}")
    if t.participation_ratio_extended > t.participation_ratio_primary + 0.5:
        costs.append("higher effective dimensionality")
    if t.ari_occupied_state_set_extended > t.ari_occupied_state_set_primary + 0.03:
        costs.append("reproduces more of the DC-MSS state set")
    costs.append(f"{t.p_extended - t.p_primary} extra columns")
    costs.append("554 trajectories lost to complete-case exclusion")
    log(f"  {t.combination:9s} gains: {', '.join(gains) or 'none measured'}; "
        f"costs: {', '.join(costs)}")

with open(P("interpretation", "stage14_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG) + "\n")
print("\nStage 14 complete")
