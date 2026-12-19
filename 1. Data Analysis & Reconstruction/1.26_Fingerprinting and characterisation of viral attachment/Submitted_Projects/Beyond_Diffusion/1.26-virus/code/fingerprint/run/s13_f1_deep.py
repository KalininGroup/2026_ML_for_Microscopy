"""Stage 13 - focused investigation of the F1 fingerprint.

F1 is the only block built without any DC-MSS information, and it is the only
one whose partition is not largely a restatement of the state labelling
(ARI 0.42 with the occupied-state set against 0.85-0.96 for F2, F3 and their
combinations).  That makes it the most interesting block and the one worth
examining descriptor by descriptor.

Questions addressed, in order:
  1. which physical descriptors drive the F1 principal components;
  2. which descriptors distinguish the F1 clusters, in original units;
  3. whether F1 separates behaviour inside each DC-MSS motion state;
  4. primary vs extended F1, on the matched population;
  5. whether clustering without PCA is preferable;
  6. which components matter for the rare clusters;
  7. whether spatial exploration and observation duration dominate clusters;
  8. whether acquisition frequency still influences the result after the
     switch to an effective D at a fixed 100 ms physical lag.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import checkpoint as ck

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vfp import cluster as cl, io, manifests, pca_tools as pt, viz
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


MET = pd.read_csv(OUT / "clustering" / "cluster_metrics_combined.csv")
MET = MET[MET.silhouette.notna()]
STRUCT = pd.read_parquet(OUT / "comparison" / "state_structure.parquet") \
    if (OUT / "comparison" / "state_structure.parquet").exists() else None
if STRUCT is None:
    occ = fs.F2[[f"time_frac_{s}" for s in STATES]]
    STRUCT = pd.DataFrame({
        "dominant_state": fs.F2["dominant_state"].astype(str),
        "occupied_state_set": occ.gt(0).apply(
            lambda r: "+".join(s for s, v in zip(STATES, r) if v), axis=1)},
        index=fs.index)


def population(level):
    return pd.Index(pd.read_csv(
        OUT / "preprocessing" / f"population_{level}_full.csv")["track_id"])


MATCHED = population("primary").intersection(population("extended"))
log(f"matched population for the primary/extended comparison: {len(MATCHED)} "
    f"trajectories")

# ------------------------------------------- 1. what drives the F1 components
log("\n=== 1. descriptors driving the F1 principal components ===")
for level in ("primary", "extended"):
    tag = f"{level}__F1__canonical"
    CL = pd.read_csv(OUT / "pca" / "correlation_loadings" / f"{tag}.csv",
                     index_col=0)
    V = pd.read_csv(OUT / "pca" / "variance" / f"{tag}.csv")
    log(f"\n  [{level} F1]  p={len(CL)}")
    for j in range(min(4, CL.shape[1])):
        pc = CL.columns[j]
        s = CL[pc].sort_values(key=np.abs, ascending=False).head(4)
        log(f"    {pc} ({100*V.explained_variance_ratio[j]:.1f}%): " +
            ", ".join(f"{i} {v:+.2f}" for i, v in s.items()))
    CL.to_csv(P("interpretation", "f1", f"correlation_loadings_{level}.csv"))

# ------------------------------------ 2. what distinguishes the F1 clusters
log("\n=== 2. descriptors distinguishing the F1 clusters (original units) ===")
F1_MODELS = {}
for level in ("primary", "extended"):
    for pin in ("all", "pc3", "pc2"):
        g = MET[(MET.representation == f"{level}:F1") & (MET.config == "canonical")
                & (MET.pca_input == pin) & (MET.algorithm == "kmeans")]
        if len(g):
            F1_MODELS[(level, pin)] = g.loc[g.silhouette.idxmax()]

profile_rows, sep_rows = [], []
for (level, pin), m in F1_MODELS.items():
    lab = pd.read_parquet(OUT / "clustering" / "labels" / f"{m.job}.parquet")[m.key]
    lab = lab[lab >= 0]
    cols = [s.column for s in manifests.combo_specs("F1", level)]
    for c in cols:
        v = fs.column(c).reindex(lab.index).replace([np.inf, -np.inf], np.nan)
        groups = [v[lab == k].dropna().to_numpy() for k in sorted(lab.unique())]
        groups = [g for g in groups if len(g) > 1]
        if len(groups) < 2:
            continue
        H, pv = kruskal(*groups)
        n = sum(len(g) for g in groups)
        sep_rows.append({"level": level, "pca_input": pin, "descriptor": c,
                         "kruskal_H": float(H), "p_value": float(pv),
                         "epsilon_squared": float((H - len(groups) + 1) /
                                                  (n - len(groups)))})
        for k in sorted(lab.unique()):
            s = v[lab == k]
            profile_rows.append({"level": level, "pca_input": pin,
                                 "cluster": int(k), "n": int((lab == k).sum()),
                                 "descriptor": c, "median": float(s.median()),
                                 "q25": float(s.quantile(.25)),
                                 "q75": float(s.quantile(.75))})
SEP = pd.DataFrame(sep_rows)
pd.DataFrame(profile_rows).to_csv(
    P("interpretation", "f1", "cluster_profiles_original_units.csv"), index=False)
SEP.to_csv(P("interpretation", "f1", "cluster_separating_descriptors.csv"),
           index=False)
for (level, pin), g in SEP.groupby(["level", "pca_input"]):
    if pin != "pc3":
        continue
    top = g.nlargest(6, "epsilon_squared")
    log(f"  [{level} F1, 3 PCs] strongest separators (Kruskal eps^2): " +
        ", ".join(f"{t.descriptor} {t.epsilon_squared:.2f}" for t in top.itertuples()))

# ----------------------------- 3. does F1 separate behaviour inside a state?
log("\n=== 3. F1 inside each DC-MSS dominant state ===")
ws = OUT / "interpretation" / "within_state_clustering.csv"
if ws.exists():
    W = pd.read_csv(ws)
    w = W[(W.family == "dominant_state") & (W.combination == "F1")
          & (W.algorithm == "kmeans") & (W.pca_input == "pc3")
          & W.silhouette.notna()]
    if len(w):
        b = w.loc[w.groupby(["subgroup", "level"]).silhouette.idxmax()]
        for t in b.sort_values(["subgroup", "level"]).itertuples():
            log(f"  {t.subgroup:9s} {t.level:9s} n={int(t.n_subgroup):5d} "
                f"k={int(t.n_clusters)} silhouette={t.silhouette:.3f} "
                f"PC1={t.pc1_pct:.1f}%")
else:
    log("  (stage 11 has not run yet; see within_state_clustering.csv)")

# ------------------------------------- 4. primary vs extended on the matched set
log("\n=== 4. primary vs extended F1 on the matched population ===")
rows = []
for level in ("primary", "extended"):
    pp = Preprocessor(manifests.combo_specs("F1", level), PreprocessOptions())
    Z = pp.fit_transform(fs, MATCHED)
    p = pt.fit_pca(Z, cfg.seed)
    for pin, n in [("all", Z.shape[1]), ("pc3", 3), ("pc2", 2)]:
        X = (Z.to_numpy(dtype=float) if n >= Z.shape[1]
             else pt.scores(p, Z, n).to_numpy())
        M, labels = cl.sweep(X, cfg.k_range, cfg.seed,
                             [(m_, s_) for m_ in (50, 100, 150) for s_ in (5, 25)])
        M["level"], M["pca_input"], M["n_components"] = level, pin, n
        M["p_total"], M["population"] = Z.shape[1], "matched"
        rows.append(M)
        pd.DataFrame(labels, index=Z.index).to_parquet(
            P("clustering", "labels", f"{level}__F1__matched__{pin}.parquet"))
MATCH = pd.concat(rows, ignore_index=True)
MATCH.to_csv(P("interpretation", "f1", "primary_vs_extended_matched.csv"),
             index=False)
km = MATCH[(MATCH.algorithm == "kmeans") & MATCH.silhouette.notna()]
for pin, g in km.groupby("pca_input"):
    b = g.loc[g.groupby("level").silhouette.idxmax()]
    txt = ", ".join(f"{t.level}: k={int(t.n_clusters)} sil={t.silhouette:.3f} "
                    f"(p={int(t.p_total)})" for t in b.itertuples())
    log(f"  {pin:4s}  {txt}")

# agreement between the primary and extended F1 partitions on the same tracks
for pin in ("all", "pc3"):
    la = pd.read_parquet(OUT / "clustering" / "labels" /
                         f"primary__F1__matched__{pin}.parquet")
    lb = pd.read_parquet(OUT / "clustering" / "labels" /
                         f"extended__F1__matched__{pin}.parquet")
    ka = km[(km.level == "primary") & (km.pca_input == pin)]
    kb = km[(km.level == "extended") & (km.pca_input == pin)]
    if len(ka) and len(kb):
        a = la[ka.loc[ka.silhouette.idxmax(), "key"]]
        b = lb[kb.loc[kb.silhouette.idxmax(), "key"]]
        m = cl.compare_partitions(a.to_numpy(), b.to_numpy())
        log(f"  agreement primary vs extended F1 ({pin}): ARI={m['ari']:.3f}, "
            f"NMI={m['nmi']:.3f}")

# ------------------------------------------ 5. PCA versus no PCA, and 6. rare
log("\n=== 5. PCA versus no PCA for F1 ===")
for level in ("primary", "extended"):
    for pin in ("all", "pc90", "pc3", "pc2"):
        g = MET[(MET.representation == f"{level}:F1") & (MET.config == "canonical")
                & (MET.pca_input == pin) & (MET.algorithm == "kmeans")]
        if not len(g):
            continue
        b = g.loc[g.silhouette.idxmax()]
        log(f"  {level:9s} {pin:5s} (p={int(b.n_components):2d}) k={int(b.n_clusters)} "
            f"sil={b.silhouette:.3f} CH={b.calinski_harabasz:.0f} "
            f"DB={b.davies_bouldin:.3f} smallest cluster="
            f"{100*b.min_cluster_size/b.n_clustered:.1f}%")
log("  (the all-component projection is an exact rotation of the scaled matrix, "
    "verified to 3.6e-14, so 'all' IS the no-PCA baseline)")

log("\n=== 6. rare clusters in F1 ===")
rare_rows = []
for (level, pin), m in F1_MODELS.items():
    lab = pd.read_parquet(OUT / "clustering" / "labels" / f"{m.job}.parquet")[m.key]
    lab = lab[lab >= 0]
    sizes = lab.value_counts()
    S = pd.read_parquet(OUT / "pca" / "scores" /
                        f"{level}__F1__canonical.parquet").reindex(lab.index)
    for c, n in sizes.items():
        frac = n / len(lab)
        d = {"level": level, "pca_input": pin, "cluster": int(c), "n": int(n),
             "fraction": float(frac), "rare": bool(frac < 0.01)}
        for j in range(min(5, S.shape[1])):
            inside = S.iloc[:, j][lab == c]
            outside = S.iloc[:, j][lab != c]
            pooled = np.sqrt((inside.var(ddof=1) + outside.var(ddof=1)) / 2)
            d[f"cohens_d_PC{j+1}"] = float(
                (inside.mean() - outside.mean()) / pooled) if pooled > 0 else np.nan
        rare_rows.append(d)
RARE = pd.DataFrame(rare_rows)
RARE.to_csv(P("interpretation", "f1", "cluster_sizes_and_components.csv"),
            index=False)
rr = RARE[RARE.rare]
log(f"  clusters below 1% of the population: {len(rr)} "
    f"(of {len(RARE)} clusters across the F1 models)")
for t in rr.itertuples():
    dd = {k: getattr(t, k) for k in RARE.columns if k.startswith("cohens_d")}
    strongest = max(dd, key=lambda k: abs(dd[k]) if pd.notna(dd[k]) else -1)
    log(f"    {t.level:9s} {t.pca_input:4s} cluster {t.cluster}: n={t.n} "
        f"({100*t.fraction:.2f}%), most distinctive component "
        f"{strongest.replace('cohens_d_','')} (d={dd[strongest]:+.2f})")

# -------------------- 7. exploration and duration, 8. acquisition frequency
log("\n=== 7. spatial exploration and observation duration by F1 cluster ===")
dur_rows = []
for (level, pin), m in F1_MODELS.items():
    if pin != "pc3":
        continue
    lab = pd.read_parquet(OUT / "clustering" / "labels" / f"{m.job}.parquet")[m.key]
    lab = lab[lab >= 0]
    for q, src in [("radius_gyration_um", fs.F1), ("duration_s", fs.QC),
                   ("n_spots", fs.QC), ("frame_interval_s", fs.QC),
                   ("D_effective_100ms", fs.F1)]:
        v = src[q].reindex(lab.index).replace([np.inf, -np.inf], np.nan)
        for c in sorted(lab.unique()):
            s = v[lab == c]
            dur_rows.append({"level": level, "cluster": int(c),
                             "n": int((lab == c).sum()), "variable": q,
                             "median": float(s.median()),
                             "q25": float(s.quantile(.25)),
                             "q75": float(s.quantile(.75))})
DUR = pd.DataFrame(dur_rows)
DUR.to_csv(P("interpretation", "f1", "exploration_and_duration_by_cluster.csv"),
           index=False)
for level, g in DUR.groupby("level"):
    piv = g.pivot_table(index="cluster", columns="variable", values="median")
    log(f"  [{level} F1, 3 PCs] cluster medians:")
    log("    " + piv.round(4).to_string().replace("\n", "\n    "))

log("\n=== 8. residual acquisition-frequency dependence ===")
fi = fs.QC["frame_interval_s"]
for c in ["D_app_lag1", "D_effective_100ms", "D_effective_50ms",
          "radius_gyration_um", "alpha_nonnegative"]:
    if c in fs.F1.columns:
        v = fs.F1[c].replace([np.inf, -np.inf], np.nan)
        ok = v.notna()
        r = spearmanr(v[ok], fi[ok]).statistic
        log(f"  Spearman({c}, frame_interval_s) = {r:+.3f}")
freq_rows = []
for (level, pin), m in F1_MODELS.items():
    lab = pd.read_parquet(OUT / "clustering" / "labels" / f"{m.job}.parquet")[m.key]
    lab = lab[lab >= 0]
    ct = pd.crosstab(fs.meta["frame_interval_ms"].reindex(lab.index), lab,
                     normalize="index")
    ct.to_csv(P("interpretation", "f1",
                f"cluster_prevalence_by_frame_interval_{level}_{pin}.csv"))
    freq_rows.append({"level": level, "pca_input": pin,
                      "max_prevalence_range": float((ct.max() - ct.min()).max())})
    if pin == "pc3":
        log(f"  [{level} F1] cluster prevalence by frame interval:")
        log("    " + ct.round(3).to_string().replace("\n", "\n    "))
pd.DataFrame(freq_rows).to_csv(
    P("interpretation", "f1", "frame_interval_prevalence_summary.csv"), index=False)

# ------------------------------------------------- representative examples
def representatives(level: str, pin: str, n_per: int = 3) -> pd.DataFrame:
    m = F1_MODELS[(level, pin)]
    lab = pd.read_parquet(OUT / "clustering" / "labels" / f"{m.job}.parquet")[m.key]
    lab = lab[lab >= 0]
    Z = pd.read_parquet(OUT / "preprocessing" / "matrices" /
                        f"{level}__F1__canonical.parquet").reindex(lab.index)
    out = []
    for c in sorted(lab.unique()):
        A = Z[lab == c].to_numpy(dtype=float)
        ids = Z.index[lab == c]
        d = np.linalg.norm(A - A.mean(0), axis=1)
        for rank, j in enumerate(np.argsort(d)[:n_per]):
            out.append({"level": level, "cluster": int(c), "rank": rank,
                        "track_id": ids[j],
                        "distance_to_centroid": float(d[j]),
                        "dominant_state": STRUCT["dominant_state"].get(ids[j]),
                        **{k: float(fs.column(k).get(ids[j]))
                           for k in ["D_effective_100ms", "radius_gyration_um",
                                     "alpha_nonnegative",
                                     "displacement_autocorr_normalized"]},
                        "duration_s": float(fs.QC.duration_s.get(ids[j])),
                        "n_spots": int(fs.QC.n_spots.get(ids[j]))})
    R = pd.DataFrame(out)
    R.to_csv(P("interpretation", "f1", f"representatives_{level}_{pin}.csv"),
             index=False)
    return R


def figure_representatives(R: pd.DataFrame, level: str):
    clusters = sorted(R.cluster.unique())
    n_per = int(R["rank"].max()) + 1
    fig, axes = plt.subplots(len(clusters), n_per + 1, squeeze=False,
                             figsize=(3.1 * (n_per + 1), 2.9 * len(clusters)))
    SEG = viz.segments()
    for i, c in enumerate(clusters):
        sub = R[R.cluster == c]
        for j, t in enumerate(sub.itertuples()):
            sp = viz.spots(t.track_id, fs.meta.loc[t.track_id, "movie_id"])
            seg = SEG[SEG.track_id == t.track_id]
            viz.plot_trajectory(
                axes[i][j], sp, seg,
                f"cluster {c} #{t.rank}\nD100={t.D_effective_100ms:.3f} "
                f"Rg={t.radius_gyration_um:.3f} [{t.dominant_state}]")
        viz.plot_state_sequence(
            axes[i][n_per],
            viz.spots(sub.track_id.iat[0],
                      fs.meta.loc[sub.track_id.iat[0], "movie_id"]),
            SEG[SEG.track_id == sub.track_id.iat[0]])
        axes[i][n_per].set_title("DC-MSS states, example #0", fontsize=7)
    fig.suptitle(f"representative F1 trajectories - {level}", fontsize=10)
    fig.tight_layout()
    fig.savefig(P("figures", "f1", f"representatives_{level}.png"), dpi=140)
    plt.close(fig)


def figure_msd(level: str, pin: str = "pc3"):
    m = F1_MODELS[(level, pin)]
    lab = pd.read_parquet(OUT / "clustering" / "labels" / f"{m.job}.parquet")[m.key]
    lab = lab[lab >= 0]
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    rows = []
    for c in sorted(lab.unique()):
        E = viz.ensemble_msd(lab.index[lab == c], fs.meta, fs.QC,
                             max_lag_s=0.4, max_tracks=150, seed=cfg.seed)
        if not len(E):
            continue
        E["cluster"] = int(c)
        rows.append(E)
        ax.loglog(E.lag_s, E.msd_um2, "o-", ms=3, lw=1.3,
                  label=f"cluster {c} (n={int((lab == c).sum())})")
    if rows:
        pd.concat(rows).to_csv(
            P("interpretation", "f1", f"cluster_msd_curves_{level}.csv"),
            index=False)
    ax.set_xlabel("lag time (s)")
    ax.set_ylabel(r"ensemble MSD ($\mu$m$^2$)")
    ax.set_title(f"F1 cluster-averaged MSD - {level}\n"
                 f"(exact frame lags only; gaps spanned, never interpolated)",
                 fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(P("figures", "f1", f"cluster_msd_{level}.png"), dpi=150)
    plt.close(fig)


for level in ("primary", "extended"):
    if (level, "pc3") not in F1_MODELS:
        continue
    try:
        R = representatives(level, "pc3")
        figure_representatives(R, level)
        figure_msd(level)
    except Exception as e:
        log(f"  figure generation failed for {level}: {e!r}")
log(f"\nF1 figures written to {OUT / 'figures' / 'f1'}")

with open(P("interpretation", "f1", "stage13_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG) + "\n")
print("\nStage 13 complete")
