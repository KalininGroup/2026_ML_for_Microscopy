"""Stage 7 - model selection, cluster interpretation and confounding analysis.

Selection rule (fixed before inspecting the results, recorded in
interpretation/selection_rule.json):
  1. canonical preprocessing, PCA input 'all' or 'pc3';
  2. stability gate: subsample ARI >= 0.75 and leave-one-well-out ARI >= 0.70;
  3. no cluster smaller than 1% of the clustered trajectories;
  4. the partition must not be a batch partition: ARI with well_id < 0.05;
  5. among the survivors, the highest silhouette.
Applied separately to the primary and the extended representations.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vfp import io, manifests
from vfp.config import CLEANED, OUT, STATES, RunConfig, ensure_out

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
fs = io.load_fingerprints(augmented=True, derived=True)
LOG: list[str] = []


def log(m):
    print(m)
    LOG.append(m)


RULE = {
    "preprocessing": "canonical",
    "pca_inputs": ["all", "pc3"],
    "min_subsample_ari": 0.75,
    "min_well_holdout_ari": 0.70,
    "min_cluster_fraction": 0.01,
    "max_well_ari": 0.05,
    "rank_by": "silhouette",
}
with open(P("interpretation", "selection_rule.json"), "w") as f:
    json.dump(RULE, f, indent=2)

MET = pd.read_csv(OUT / "clustering" / "cluster_metrics_combined.csv")
STAB = pd.read_csv(OUT / "stability" / "stability_summary.csv")
AG = pd.read_csv(OUT / "comparison" / "agreement_with_reference_partitions.csv")
CAND = pd.read_csv(OUT / "stability" / "stability_candidates.csv")

well_ari = (AG[AG.reference == "well_id"].groupby(["job", "key"])["ari"].max()
            .rename("well_ari").reset_index())
T = CAND.merge(STAB[["job", "subsample_ari", "well_holdout_ari", "seed_ari"]],
               on="job", how="left")
T = T.merge(well_ari, on=["job", "key"], how="left")
sizes = MET.set_index(["job", "key"])[["min_cluster_size", "n_clustered",
                                       "noise_fraction", "n_clusters",
                                       "calinski_harabasz", "davies_bouldin",
                                       "bic"]]
T = T.join(sizes, on=["job", "key"])
T["min_cluster_fraction"] = T.min_cluster_size / T.n_clustered
T["pass_stability"] = ((T.subsample_ari >= RULE["min_subsample_ari"]) &
                       (T.well_holdout_ari >= RULE["min_well_holdout_ari"]))
T["pass_size"] = T.min_cluster_fraction >= RULE["min_cluster_fraction"]
T["pass_not_batch"] = T.well_ari.fillna(0) < RULE["max_well_ari"]
T["eligible"] = T.pass_stability & T.pass_size & T.pass_not_batch
T.to_csv(P("interpretation", "model_selection_table.csv"), index=False)
log(f"model selection: {int(T.eligible.sum())} of {len(T)} candidate partitions "
    f"pass all gates "
    f"(stability {int(T.pass_stability.sum())}, size {int(T.pass_size.sum())}, "
    f"non-batch {int(T.pass_not_batch.sum())})")

FINAL = {}
for level in ("primary", "extended"):
    g = T[(T.level == level) & T.eligible]
    if not len(g):
        g = T[(T.level == level) & T.pass_stability & T.pass_not_batch]
        log(f"  [{level}] no candidate passed every gate; the size gate was "
            f"relaxed ({len(g)} remaining)")
    if not len(g):
        log(f"  [{level}] no candidate selected")
        continue
    r = g.loc[g.silhouette.idxmax()]
    FINAL[level] = r
    log(f"  [{level}] selected {r.job} [{r.key}]: k={int(r.k)}, "
        f"silhouette={r.silhouette:.3f}, subsample ARI={r.subsample_ari:.3f}, "
        f"well-hold-out ARI={r.well_holdout_ari:.3f}, "
        f"smallest cluster {100*r.min_cluster_fraction:.1f}%")

pd.DataFrame(FINAL).T.to_csv(P("interpretation", "final_models.csv"))


# --------------------------------------------------------------- interpretation
QC_COVS = ["n_spots", "duration_s", "frame_interval_s", "gap_fraction",
           "msd_logfit_r2", "n_segments_global"]


def profile(level: str, r) -> None:
    lab = pd.read_parquet(OUT / "clustering" / "labels" / f"{r.job}.parquet")[r.key]
    lab = lab[lab >= 0]
    combo = r.representation.split(":")[1]
    specs = manifests.combo_specs(combo, level)
    cols = [s.column for s in specs]

    # 1. profiles in original units
    rows = []
    for c in cols:
        v = fs.column(c).reindex(lab.index)
        if not np.issubdtype(v.dtype, np.number):
            ct = pd.crosstab(lab, v, normalize="index")
            for cl_, s in ct.stack().items():
                rows.append({"descriptor": c, "cluster": cl_[0], "level_value": cl_[1],
                             "statistic": "fraction", "value": float(s)})
            continue
        v = v.replace([np.inf, -np.inf], np.nan)
        g = v.groupby(lab)
        overall = v.median()
        for cl_ in sorted(lab.unique()):
            s = g.get_group(cl_)
            rows.append({"descriptor": c, "cluster": int(cl_), "level_value": "",
                         "statistic": "median", "value": float(s.median()),
                         "q25": float(s.quantile(.25)), "q75": float(s.quantile(.75)),
                         "n": int(s.notna().sum()),
                         "log2_fold_vs_overall":
                             float(np.log2(s.median() / overall))
                             if overall > 0 and s.median() > 0 else np.nan})
    PR = pd.DataFrame(rows)
    PR.to_csv(P("interpretation", f"cluster_profiles_{level}.csv"), index=False)

    # 2. cluster sizes and composition in terms of non-input references
    ref = pd.read_parquet(OUT / "comparison" / "reference_partitions.parquet")
    ref = ref.reindex(lab.index)
    size = lab.value_counts().sort_index().rename("n").to_frame()
    size["pct"] = 100 * size.n / size.n.sum()
    for c in ["dominant_state", "cell_line", "variant", "condition"]:
        ct = pd.crosstab(lab, ref[c], normalize="index")
        ct.to_csv(P("interpretation", f"cluster_vs_{c}_{level}.csv"))
    size.to_csv(P("interpretation", f"cluster_sizes_{level}.csv"))

    # 3. technical confounding
    conf = []
    for q in QC_COVS:
        v = fs.QC[q].reindex(lab.index).replace([np.inf, -np.inf], np.nan)
        groups = [v[lab == c].dropna().to_numpy() for c in sorted(lab.unique())]
        groups = [g for g in groups if len(g) > 1]
        if len(groups) < 2:
            continue
        H, p = kruskal(*groups)
        n = sum(len(g) for g in groups)
        conf.append({"covariate": q, "kruskal_H": float(H), "p_value": float(p),
                     "epsilon_squared": float((H - len(groups) + 1) / (n - len(groups))),
                     "overall_median": float(v.median()),
                     **{f"median_cluster_{c}": float(v[lab == c].median())
                        for c in sorted(lab.unique())}})
    CF = pd.DataFrame(conf)
    CF.to_csv(P("interpretation", f"technical_confounding_{level}.csv"), index=False)
    strong = CF[CF.epsilon_squared >= 0.10]
    log(f"  [{level}] technical covariates with epsilon^2 >= 0.10 across clusters: "
        + (", ".join(f"{t.covariate} ({t.epsilon_squared:.2f})"
                     for t in strong.itertuples()) if len(strong) else "none"))

    # 4. per-well prevalence: the only grouping level at which the
    #    experimental design provides replication
    wells = fs.meta["well_id"].reindex(lab.index)
    prev = pd.crosstab(wells, lab, normalize="index")
    prev["n_tracks"] = wells.value_counts().reindex(prev.index)
    prev = prev.join(fs.meta.groupby("well_id")[["cell_line", "variant", "condition"]]
                     .first())
    prev.to_csv(P("interpretation", f"cluster_prevalence_by_well_{level}.csv"))

    # between-well spread of each cluster's prevalence, within condition
    sp = []
    for c in sorted(lab.unique()):
        col = prev[c]
        for cond, g in prev.groupby("condition"):
            sp.append({"cluster": int(c), "condition": cond, "n_wells": len(g),
                       "mean_prevalence": float(g[c].mean()),
                       "sd_between_wells": float(g[c].std(ddof=1)) if len(g) > 1
                       else np.nan})
        sp.append({"cluster": int(c), "condition": "ALL", "n_wells": len(prev),
                   "mean_prevalence": float(col.mean()),
                   "sd_between_wells": float(col.std(ddof=1))})
    pd.DataFrame(sp).to_csv(
        P("interpretation", f"cluster_prevalence_spread_{level}.csv"), index=False)

    # condition association, with the well as the unit of analysis
    cond = fs.meta["condition"].reindex(lab.index)
    ct = pd.crosstab(cond, lab)
    chi2, pval, dof, _ = chi2_contingency(ct)
    cram = float(np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1))))
    well_cond = prev.reset_index()
    kw = {}
    for c in sorted(lab.unique()):
        groups = [g[c].to_numpy() for _, g in well_cond.groupby("condition")
                  if len(g) > 1]
        if len(groups) >= 2:
            H, p = kruskal(*groups)
            kw[f"cluster_{c}"] = {"kruskal_H": float(H), "p_value": float(p),
                                  "n_well_groups": len(groups)}
    with open(P("interpretation", f"condition_association_{level}.json"), "w") as f:
        json.dump({"track_level_chi2": float(chi2), "track_level_p": float(pval),
                   "cramers_v": cram,
                   "note": "the track-level test treats trajectories as independent, "
                           "which they are not; the well-level Kruskal-Wallis tests "
                           "below use the well as the unit of analysis",
                   "well_level_kruskal": kw}, f, indent=2)
    log(f"  [{level}] cluster-condition association: Cramer's V = {cram:.3f} "
        f"(track level); well-level tests in condition_association_{level}.json")

    return lab


FINAL_LABELS = {}
for level, r in FINAL.items():
    FINAL_LABELS[level] = profile(level, r)
    FINAL_LABELS[level].rename("cluster").to_frame().to_parquet(
        P("interpretation", f"final_labels_{level}.parquet"))


# --------------------------------------------- representative trajectories
def medoids(level: str, r, lab: pd.Series, n_per: int = 3) -> pd.DataFrame:
    from vfp import pca_tools as pt
    if int(r.n_components) >= int(r.n_components):
        pass
    Z = pd.read_parquet(OUT / "preprocessing" / "matrices" / f"{r.job.rsplit('__',1)[0]}.parquet")
    Z = Z.reindex(lab.index)
    out = []
    for c in sorted(lab.unique()):
        A = Z[lab == c].to_numpy(dtype=float)
        ids = Z.index[lab == c]
        centre = A.mean(0)
        d = np.linalg.norm(A - centre, axis=1)
        for rank, j in enumerate(np.argsort(d)[:n_per]):
            out.append({"cluster": int(c), "rank": rank, "track_id": ids[j],
                        "distance_to_centroid": float(d[j])})
    M = pd.DataFrame(out)
    M.to_csv(P("interpretation", f"representative_trajectories_{level}.csv"),
             index=False)
    return M


SEG = pd.read_parquet(CLEANED / "datasets" / "all" / "segments.parquet")
SEG = SEG[SEG["analysis"] == "All"] if "analysis" in SEG.columns else SEG
STATE_COLORS = {"immobile": "#4C78A8", "confined": "#F58518",
                "free": "#54A24B", "directed": "#E45756"}


def load_spots(track_id: str) -> pd.DataFrame:
    movie = fs.meta.loc[track_id, "movie_id"]
    d = pd.read_parquet(CLEANED / "spots" / f"{movie}.parquet")
    return d[d.track_id == track_id].sort_values("frame")


def trajectory_figure(level: str, M: pd.DataFrame, lab: pd.Series):
    cl_ids = sorted(M.cluster.unique())
    n_per = M["rank"].max() + 1
    fig, axes = plt.subplots(len(cl_ids), n_per * 2, squeeze=False,
                             figsize=(3.0 * n_per * 2, 2.8 * len(cl_ids)))
    for i, c in enumerate(cl_ids):
        for j, t in enumerate(M[M.cluster == c].itertuples()):
            sp = load_spots(t.track_id)
            seg = SEG[SEG.track_id == t.track_id]
            ax = axes[i][2 * j]
            ax.plot(sp.x, sp.y, "-", color="0.75", lw=0.7, zorder=1)
            cols = pd.Series("0.5", index=sp.index)
            for s in seg.itertuples():
                lo, hi = int(s.start_idx) - 1, int(s.end_idx) - 1
                cols.iloc[lo:hi + 1] = STATE_COLORS.get(
                    getattr(s, "class_final", "immobile"), "0.5")
            ax.scatter(sp.x, sp.y, s=5, c=cols.to_numpy(), zorder=2, linewidths=0)
            ax.set_aspect("equal")
            ax.set_title(f"cluster {c} #{t.rank}", fontsize=7)
            ax.tick_params(labelsize=6)
            if j == 0:
                ax.set_ylabel("y (um)", fontsize=7)
            # state sequence over time
            ax2 = axes[i][2 * j + 1]
            order = {s: k for k, s in enumerate(STATES)}
            for s in seg.itertuples():
                lo, hi = int(s.start_idx) - 1, int(s.end_idx) - 1
                st = getattr(s, "class_final", None)
                if st not in order:
                    continue
                ax2.plot([sp.time_s.iloc[lo], sp.time_s.iloc[min(hi, len(sp) - 1)]],
                         [order[st]] * 2, lw=5, color=STATE_COLORS[st],
                         solid_capstyle="butt")
            ax2.set_yticks(range(4), STATES, fontsize=6)
            ax2.set_ylim(-0.5, 3.5)
            ax2.set_xlabel("time (s)", fontsize=7)
            ax2.tick_params(labelsize=6)
            ax2.set_title("DC-MSS state sequence", fontsize=7)
    fig.suptitle(f"representative trajectories - {level} final model", fontsize=10)
    fig.tight_layout()
    fig.savefig(P("figures", "interpretation",
                  f"representative_trajectories_{level}.png"), dpi=140)
    plt.close(fig)


def msd_figure(level: str, lab: pd.Series, max_lag_s: float = 0.4):
    """Ensemble-averaged MSD per cluster, using only genuinely observed lags."""
    rng = np.random.default_rng(cfg.seed)
    fig, ax = plt.subplots(figsize=(6, 4.6))
    rows = []
    for c in sorted(lab.unique()):
        ids = lab.index[lab == c]
        if len(ids) > 200:
            ids = pd.Index(rng.choice(ids, 200, replace=False))
        acc: dict[int, list] = {}
        for tid in ids:
            sp = load_spots(tid)
            dt = float(fs.QC.loc[tid, "frame_interval_s"])
            fr = sp.frame.to_numpy()
            xy = sp[["x", "y"]].to_numpy()
            kmax = int(max_lag_s / dt)
            for k in range(1, max(1, kmax) + 1):
                pos = np.searchsorted(fr, fr + k)
                ok = (pos < len(fr)) & (np.r_[fr[np.minimum(pos, len(fr) - 1)]] == fr + k)
                if ok.sum() < 3:
                    continue
                d = xy[pos[ok]] - xy[ok]
                acc.setdefault(k, []).append((k * dt, float((d ** 2).sum(1).mean())))
        lag = np.array([np.mean([a for a, _ in v]) for k, v in sorted(acc.items())])
        msd = np.array([np.mean([b for _, b in v]) for k, v in sorted(acc.items())])
        keep = lag <= max_lag_s
        ax.loglog(lag[keep], msd[keep], "o-", ms=3, lw=1.2,
                  label=f"cluster {c} (n={len(ids)})")
        rows += [{"cluster": int(c), "lag_s": float(a), "msd_um2": float(b)}
                 for a, b in zip(lag[keep], msd[keep])]
    pd.DataFrame(rows).to_csv(
        P("interpretation", f"cluster_msd_curves_{level}.csv"), index=False)
    ax.set_xlabel("lag time (s)")
    ax.set_ylabel("ensemble MSD (um$^2$)")
    ax.set_title(f"cluster-averaged MSD - {level} final model")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(P("figures", "interpretation", f"cluster_msd_{level}.png"), dpi=150)
    plt.close(fig)


for level, r in FINAL.items():
    lab = FINAL_LABELS[level]
    M = medoids(level, r, lab)
    try:
        trajectory_figure(level, M, lab)
    except Exception as e:
        log(f"  [{level}] trajectory figure failed: {e}")
    try:
        msd_figure(level, lab)
    except Exception as e:
        log(f"  [{level}] MSD figure failed: {e}")
log("interpretation figures written")

with open(P("interpretation", "stage7_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG) + "\n")
print("\nStage 7 complete")
