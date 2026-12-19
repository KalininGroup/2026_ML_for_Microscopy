"""Stage 12 - comprehensive technical-confounding analysis.

A low ARI between cluster labels and well identity says only that the
clusters are not *the same partition* as the wells.  It says nothing about
whether wells differ in cluster PREVALENCE, nor whether cluster membership is
predictable from technical variables.  This stage tests both.

For every shortlisted model:
  prevalence   per well, per movie, per experimental session, per acquisition
               frame interval
  distribution of every technical covariate by cluster, with effect sizes
  predictability of cluster membership from technical variables alone, using
               leave-one-well-out grouped validation so that a model cannot
               exploit well identity
  figures      well x cluster prevalence heatmap, stacked proportion plots,
               covariate distributions by cluster

Experimental condition labels are never used as clustering inputs; they
appear here only as a description of the result.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import checkpoint as ck

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vfp import io
from vfp.config import OUT, RunConfig, ensure_out

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
fs = io.load_fingerprints(augmented=True, derived=True)
LOG: list[str] = []


def log(m):
    print(m)
    LOG.append(m)


# ------------------------------------------------------ technical covariates
TECH = pd.DataFrame({
    "n_spots": fs.QC["n_spots"],
    "duration_s": fs.QC["duration_s"],
    "frame_interval_s": fs.QC["frame_interval_s"],
    "gap_fraction": fs.QC["gap_fraction"],
    "n_lag1_pairs": fs.QC["n_lag1_pairs"],
    "n_valid_triplets": fs.QC["n_valid_triplets"],
    "msd_logfit_r2": fs.QC["msd_logfit_r2"],
    "max_consec_missing": fs.meta["max_consec_missing"],
    "n_gap_events": fs.meta["n_gap_events"],
    "bad_window_fraction": fs.meta["bad_window_fraction"],
    "max_local_gap_density": fs.meta["max_local_gap_density"],
    "median_local_gap_density": fs.meta["median_local_gap_density"],
    "mean_x": fs.meta["mean_x"],
    "mean_y": fs.meta["mean_y"],
    "start_frame": fs.meta["start_frame"],
}, index=fs.index).replace([np.inf, -np.inf], np.nan)
TECH.to_parquet(P("interpretation", "technical_covariates.parquet"))

GROUPING = pd.DataFrame({
    "well_id": fs.meta["well_id"].astype(str),
    "movie_id": fs.meta["movie_id"].astype(str),
    "experiment": fs.meta["experiment"].astype(str),
    "replicate": fs.meta["replicate"].astype(str),
    "cell_line": fs.meta["cell_line"].astype(str),
    "variant": fs.meta["variant"].astype(str),
    "condition": fs.meta["condition"].astype(str),
    "frame_interval_ms": fs.meta["frame_interval_ms"].astype(str),
}, index=fs.index)
GROUPING["session"] = GROUPING.experiment + "|" + GROUPING.replicate

# ------------------------------------------------------------- shortlist
MET = pd.read_csv(OUT / "clustering" / "cluster_metrics_combined.csv")
MET = MET[MET.silhouette.notna()]
short = []
for (rep, algo, pin), g in MET[MET.config.isin(["canonical", "reduced"])
                               & MET.pca_input.isin(["all", "pc3"])
                               & MET.algorithm.isin(["kmeans", "hdbscan"])
                               ].groupby(["representation", "algorithm",
                                          "pca_input"]):
    r = g.loc[g.silhouette.idxmax()]
    short.append({"representation": rep, "level": rep.split(":")[0],
                  "algorithm": algo, "pca_input": pin, "config": r.config,
                  "job": r.job, "key": r.key, "k": int(r.n_clusters),
                  "silhouette": float(r.silhouette),
                  "noise_fraction": float(r.noise_fraction)})
SHORT = pd.DataFrame(short)

# Union in every model that reached the final multi-lens shortlist (stage 8b), so
# the shortlist table in the report carries real confounding numbers rather than
# numbers borrowed from a near-equivalent configuration.
_sl_path = OUT / "interpretation" / "model_shortlist.csv"
if _sl_path.exists():
    SL = pd.read_csv(_sl_path).drop_duplicates(subset=["model_key"])
    extra = []
    for r in SL.to_dict("records"):
        if r["model_key"] in set(SHORT.job + "__" + SHORT.key):
            continue
        m = MET[(MET.job == r["job"]) & (MET.key == r["key"])]
        if m.empty or not np.isfinite(m.iloc[0].silhouette):
            continue
        m = m.iloc[0]
        extra.append({"representation": m.representation,
                      "level": str(m.representation).split(":")[0],
                      "algorithm": m.algorithm, "pca_input": m.pca_input,
                      "config": m.config, "job": m.job, "key": m.key,
                      "k": int(m.n_clusters), "silhouette": float(m.silhouette),
                      "noise_fraction": float(m.noise_fraction)})
    if extra:
        SHORT = pd.concat([SHORT, pd.DataFrame(extra)], ignore_index=True)
    SHORT = SHORT.drop_duplicates(subset=["job", "key"]).reset_index(drop=True)

SHORT.to_csv(P("interpretation", "confounding_shortlist.csv"), index=False)
log(f"confounding analysis over {len(SHORT)} shortlisted models")


def get_labels(job, key):
    s = pd.read_parquet(OUT / "clustering" / "labels" / f"{job}.parquet")[key]
    return s[s >= 0]


# --------------------------------------------------------------- the job
def confound_job(job: dict) -> pd.DataFrame:
    m = job["model"]
    lab = get_labels(m["job"], m["key"])
    name = f"{m['job']}__{m['key']}"
    rows = []

    # (1) prevalence spread across grouping levels
    for lvl in ["well_id", "movie_id", "session", "frame_interval_ms",
                "cell_line", "condition"]:
        g = GROUPING[lvl].reindex(lab.index)
        ct = pd.crosstab(g, lab)
        ct = ct[ct.sum(axis=1) >= 20]           # ignore tiny groups
        if len(ct) < 2:
            continue
        prev = ct.div(ct.sum(axis=1), axis=0)
        chi2, pval, dof, _ = chi2_contingency(ct)
        cram = float(np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1))))
        rows.append({"model": name, "representation": m["representation"],
                     "algorithm": m["algorithm"], "pca_input": m["pca_input"],
                     "analysis": "prevalence", "grouping": lvl,
                     "n_groups": int(len(ct)),
                     "chi2": float(chi2), "p_value": float(pval),
                     "cramers_v": cram,
                     "max_prevalence_range": float((prev.max() - prev.min()).max()),
                     "median_between_group_sd": float(prev.std(ddof=1).median())})
        prev.to_csv(P("interpretation", "prevalence",
                      f"{name}__by_{lvl}.csv"))

    # (2) technical covariate distributions by cluster
    for q in TECH.columns:
        v = TECH[q].reindex(lab.index)
        groups = [v[lab == c].dropna().to_numpy() for c in sorted(lab.unique())]
        groups = [g for g in groups if len(g) > 1]
        if len(groups) < 2:
            continue
        H, pval = kruskal(*groups)
        n = sum(len(g) for g in groups)
        meds = [float(np.median(g)) for g in groups]
        rows.append({"model": name, "representation": m["representation"],
                     "algorithm": m["algorithm"], "pca_input": m["pca_input"],
                     "analysis": "covariate", "covariate": q,
                     "kruskal_H": float(H), "p_value": float(pval),
                     "epsilon_squared": float((H - len(groups) + 1) /
                                              (n - len(groups))),
                     "median_min": min(meds), "median_max": max(meds),
                     "median_ratio": (max(meds) / min(meds)
                                      if min(meds) > 0 else np.nan)})

    # (3) can technical variables alone predict cluster membership?
    X = TECH.reindex(lab.index)
    ok = X.notna().all(axis=1)
    X, y = X[ok], lab[ok]
    groups = GROUPING["well_id"].reindex(y.index)
    if y.nunique() >= 2 and groups.nunique() >= 3:
        logo = LeaveOneGroupOut()
        preds, truth, base = [], [], []
        for tr, te in logo.split(X, y, groups):
            if y.iloc[tr].nunique() < 2 or len(te) < 10:
                continue
            clf = HistGradientBoostingClassifier(
                max_iter=120, random_state=cfg.seed, early_stopping=False)
            clf.fit(X.iloc[tr], y.iloc[tr])
            preds.append(clf.predict(X.iloc[te]))
            d = DummyClassifier(strategy="prior").fit(X.iloc[tr], y.iloc[tr])
            base.append(d.predict(X.iloc[te]))
            truth.append(y.iloc[te].to_numpy())
        if truth:
            yt = np.concatenate(truth)
            rows.append({"model": name, "representation": m["representation"],
                         "algorithm": m["algorithm"], "pca_input": m["pca_input"],
                         "analysis": "predictability",
                         "n_folds": len(truth), "n_test": int(len(yt)),
                         "balanced_accuracy":
                             float(balanced_accuracy_score(
                                 yt, np.concatenate(preds))),
                         "baseline_balanced_accuracy":
                             float(balanced_accuracy_score(
                                 yt, np.concatenate(base))),
                         "chance_level": 1.0 / y.nunique()})
    return pd.DataFrame(rows)


R = ck.run_checkpointed(
    [{"model": m} for m in SHORT.to_dict("records")], confound_job,
    OUT / "interpretation" / "_checkpoints_confounding",
    lambda j: f"conf__{j['model']['job']}__{j['model']['key']}",
    n_jobs=3, label="confounding")
R.to_csv(P("interpretation", "technical_confounding_full.csv"), index=False)

# ------------------------------------------------------------- reporting
if len(R):
    prev = R[R.analysis == "prevalence"]
    log("\n=== cluster prevalence varies between groups even when the "
        "partition is not the grouping ===")
    for lvl, g in prev.groupby("grouping"):
        log(f"  {lvl:18s} median Cramer's V = {g.cramers_v.median():.3f}, "
            f"max = {g.cramers_v.max():.3f}; median largest prevalence range "
            f"across groups = {g.max_prevalence_range.median():.3f}")

    cov = R[R.analysis == "covariate"]
    log("\n=== technical covariates by cluster (median epsilon^2 over models) ===")
    s = cov.groupby("covariate").epsilon_squared.agg(["median", "max"]).sort_values(
        "median", ascending=False)
    for c, row in s.iterrows():
        log(f"  {c:26s} median eps^2 = {row['median']:.3f}, max = {row['max']:.3f}")

    pr = R[R.analysis == "predictability"]
    if len(pr):
        pr = pr.copy()
        pr["lift"] = pr.balanced_accuracy - pr.baseline_balanced_accuracy
        pr.to_csv(P("interpretation", "technical_predictability.csv"), index=False)
        log("\n=== can technical variables alone predict cluster membership? "
            "(leave-one-well-out) ===")
        log(f"  median balanced accuracy {pr.balanced_accuracy.median():.3f} "
            f"vs prior baseline {pr.baseline_balanced_accuracy.median():.3f} "
            f"(median lift {pr.lift.median():+.3f})")
        for t in pr.nlargest(8, "balanced_accuracy").itertuples():
            log(f"    {t.representation:20s} {t.algorithm:8s} {t.pca_input:4s} "
                f"balanced accuracy {t.balanced_accuracy:.3f} "
                f"(baseline {t.baseline_balanced_accuracy:.3f})")

# ------------------------------------------------------------- figures
def prevalence_figures(m: dict):
    name = f"{m['job']}__{m['key']}"
    f = OUT / "interpretation" / "prevalence" / f"{name}__by_well_id.csv"
    if not f.exists():
        return
    prev = pd.read_csv(f, index_col=0)
    meta = fs.meta.groupby("well_id")[["cell_line", "variant", "condition"]].first()
    prev = prev.join(meta).sort_values(["cell_line", "variant"])
    vals = prev[[c for c in prev.columns if c not in meta.columns]].astype(float)

    fig, ax = plt.subplots(1, 2, figsize=(14, max(4, 0.32 * len(vals))))
    im = ax[0].imshow(vals.to_numpy(), cmap="magma", aspect="auto",
                      vmin=0, vmax=float(vals.to_numpy().max()))
    ax[0].set_yticks(range(len(vals)),
                     [f"{i}  [{prev.loc[i,'condition']}]" for i in vals.index],
                     fontsize=6)
    ax[0].set_xticks(range(vals.shape[1]), vals.columns, fontsize=7)
    ax[0].set_xlabel("cluster")
    ax[0].set_title(f"cluster prevalence by well\n{name}", fontsize=8)
    fig.colorbar(im, ax=ax[0], shrink=0.7, label="fraction of the well")

    bottom = np.zeros(len(vals))
    for j, c in enumerate(vals.columns):
        ax[1].barh(range(len(vals)), vals[c].to_numpy(), left=bottom,
                   label=f"cluster {c}", height=0.8)
        bottom += vals[c].to_numpy()
    ax[1].set_yticks(range(len(vals)), vals.index, fontsize=6)
    ax[1].set_xlabel("proportion of trajectories")
    ax[1].set_title("stacked cluster composition per well", fontsize=8)
    ax[1].legend(fontsize=6, ncol=2)
    ax[1].set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(P("figures", "confounding", f"prevalence_{name}.png"), dpi=140)
    plt.close(fig)


def covariate_figure(m: dict):
    name = f"{m['job']}__{m['key']}"
    lab = get_labels(m["job"], m["key"])
    cols = ["duration_s", "n_spots", "gap_fraction", "frame_interval_s",
            "n_lag1_pairs", "max_local_gap_density"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, q in zip(axes.ravel(), cols):
        v = TECH[q].reindex(lab.index)
        data = [v[lab == c].dropna().to_numpy() for c in sorted(lab.unique())]
        ax.boxplot(data, showfliers=False,
                   labels=[str(c) for c in sorted(lab.unique())])
        ax.set_title(q, fontsize=8)
        ax.set_xlabel("cluster", fontsize=7)
        ax.tick_params(labelsize=6)
        if q in ("duration_s", "n_spots", "n_lag1_pairs"):
            ax.set_yscale("log")
    fig.suptitle(f"technical covariates by cluster - {name}", fontsize=9)
    fig.tight_layout()
    fig.savefig(P("figures", "confounding", f"covariates_{name}.png"), dpi=140)
    plt.close(fig)


FIG_MODELS = SHORT[(SHORT.algorithm == "kmeans") & (SHORT.pca_input == "pc3")]
for m in FIG_MODELS.to_dict("records"):
    try:
        prevalence_figures(m)
        covariate_figure(m)
    except Exception as e:
        log(f"  figure failed for {m['job']}: {e!r}")
log(f"\nfigures written to {OUT / 'figures' / 'confounding'}")

with open(P("interpretation", "stage12_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG) + "\n")
print("\nStage 12 complete")
