"""Stage 3 - principal component analysis of every fingerprint representation.

For each representation and preprocessing configuration:
  explained variance, eigenvalues, loadings, correlation loadings, effective
  rank, component-count criteria, isometry verification, QC association.
Parallel analysis and figures are produced for the canonical configuration.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vfp import io, manifests, pca_tools as pt
from vfp.config import OUT, RunConfig, ensure_out
from vfp.preprocess import Preprocessor, PreprocessOptions

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
fs = io.load_fingerprints(augmented=True, derived=True)

QC_COVARIATES = ["n_spots", "duration_s", "frame_interval_s", "gap_fraction",
                 "n_lag1_pairs", "msd_logfit_r2", "n_segments_global"]
META_COVARIATES = ["max_consec_missing", "bad_window_fraction", "mean_x", "mean_y",
                   "start_frame"]
QCX = pd.concat([fs.QC[QC_COVARIATES],
                 fs.meta[META_COVARIATES].rename(columns=lambda c: f"meta_{c}")], axis=1)

PCA_CONFIGS = ["canonical", "canonical_weighted", "robust", "composition_raw",
               "composition_ilr", "untransformed"]
FIG_CONFIG = "canonical"

INV = pd.read_csv(OUT / "preprocessing" / "matrix_inventory.csv")
LOG: list[str] = []


def log(m):
    print(m)
    LOG.append(m)


# -------------------------------------------------- redundancy-reduced extras
# Build the reduced multi-block matrices now so they go through the same PCA.
extra_rows = []
for level in ("primary", "extended"):
    idx = pd.read_csv(OUT / "preprocessing" /
                      f"population_{level}_full.csv")["track_id"]
    idx = pd.Index(idx)
    for combo in manifests.COMBINATIONS:
        if "+" not in combo:
            continue
        specs, removed = manifests.reduce_redundancy(
            manifests.combo_specs(combo, level), level)
        if not removed:
            continue
        pp = Preprocessor(specs, PreprocessOptions())
        Z = pp.fit_transform(fs, idx)
        tag = f"{level}__{combo.replace('+','')}__reduced"
        Z.to_parquet(P("preprocessing", "matrices", f"{tag}.parquet"))
        joblib.dump(pp, P("models", "preprocessors", f"{tag}.joblib"))
        extra_rows.append({"representation": f"{level}:{combo}", "config": "reduced",
                           "tag": tag, "n_rows": Z.shape[0], "n_columns": Z.shape[1],
                           "dropped_constant": "", "composition": "hellinger",
                           "scaler": "standard", "block_weighting": False,
                           "weight_unit": "", "include_entropy": False,
                           "transforms": True,
                           "removed_redundant": ";".join(removed),
                           "max_abs_value": float(np.abs(Z.to_numpy()).max())})
if extra_rows:
    INV = pd.concat([INV, pd.DataFrame(extra_rows)], ignore_index=True)
    INV.to_csv(OUT / "preprocessing" / "matrix_inventory.csv", index=False)
    pd.concat([manifests.drops_frame("primary"),
               manifests.drops_frame("extended")]).to_csv(
        P("manifests", "redundancy_drops.csv"), index=False)
    log(f"built {len(extra_rows)} redundancy-reduced matrices")

RUN_CONFIGS = PCA_CONFIGS + ["reduced"]
SEL = INV[INV.config.isin(RUN_CONFIGS)].reset_index(drop=True)
log(f"PCA over {len(SEL)} matrices")


# ----------------------------------------------------------------- the loop
var_rows, rank_rows, iso_rows, qc_rows = [], [], [], []
for r in SEL.itertuples():
    Z = pd.read_parquet(OUT / "preprocessing" / "matrices" / f"{r.tag}.parquet")
    p = pt.fit_pca(Z, cfg.seed)
    joblib.dump(p, P("models", "pca", f"{r.tag}.joblib"))

    V = pt.variance_table(p)
    V.insert(0, "tag", r.tag)
    V.insert(1, "representation", r.representation)
    V.insert(2, "config", r.config)
    V.to_csv(P("pca", "variance", f"{r.tag}.csv"), index=False)
    var_rows.append(V)

    L = pt.loadings(p, Z)
    L.to_csv(P("pca", "loadings", f"{r.tag}.csv"))
    CL = pt.correlation_loadings(p, Z)
    CL.to_csv(P("pca", "correlation_loadings", f"{r.tag}.csv"))

    S = pt.scores(p, Z)
    S.to_parquet(P("pca", "scores", f"{r.tag}.parquet"))

    er = pt.effective_rank(p)
    crit = {f"n_for_{int(t*100)}pct": pt.n_components_for(p, t)
            for t in cfg.variance_targets}
    crit["n_elbow"] = pt.elbow_component(p)
    crit["n_kaiser_on_corr"] = int(np.sum(p.explained_variance_ > 1.0)) \
        if r.config in ("canonical", "robust", "composition_raw", "untransformed",
                        "composition_ilr", "reduced") else -1
    rank_rows.append({"tag": r.tag, "representation": r.representation,
                      "config": r.config, "p": Z.shape[1], "n": Z.shape[0],
                      "pc1_pct": 100 * p.explained_variance_ratio_[0],
                      "pc1_2_pct": 100 * p.explained_variance_ratio_[:2].sum(),
                      "pc1_3_pct": 100 * p.explained_variance_ratio_[:3].sum(),
                      **er, **crit})

    iso = pt.check_isometry(Z, p, random_state=cfg.seed)
    iso_rows.append({"tag": r.tag, **iso})

    q = pt.qc_association(S.iloc[:, :5], QCX.reindex(S.index), list(QCX.columns))
    q.insert(0, "tag", r.tag)
    qc_rows.append(q)

VAR = pd.concat(var_rows, ignore_index=True)
VAR.to_csv(P("pca", "explained_variance_all.csv"), index=False)
RANK = pd.DataFrame(rank_rows)
RANK.to_csv(P("pca", "component_selection.csv"), index=False)
ISO = pd.DataFrame(iso_rows)
ISO.to_csv(P("pca", "isometry_check.csv"), index=False)
QCA = pd.concat(qc_rows, ignore_index=True)
QCA.to_csv(P("pca", "qc_association.csv"), index=False)

log(f"isometry: max absolute pairwise-distance difference over all matrices = "
    f"{ISO.max_abs_distance_difference.max():.3e} "
    f"(all-component unwhitened PCA is an exact rotation, so 'no PCA' and "
    f"'all components' are the same clustering input)")

can = RANK[RANK.config == "canonical"].set_index("representation")
for rep in ["primary:F1", "primary:F2", "primary:F3", "primary:F1+F2+F3",
            "extended:F1+F2+F3"]:
    if rep in can.index:
        row = can.loc[rep]
        log(f"PCA [{rep}]: p={int(row.p)}, PC1={row.pc1_pct:.1f}%, "
            f"PC1-2={row.pc1_2_pct:.1f}%, PC1-3={row.pc1_3_pct:.1f}%, "
            f"80%={int(row.n_for_80pct)} PCs, 90%={int(row.n_for_90pct)}, "
            f"95%={int(row.n_for_95pct)}, elbow={int(row.n_elbow)}, "
            f"participation ratio={row.participation_ratio:.2f}")

strong = QCA[(QCA.config if "config" in QCA else QCA.tag).astype(str).str.contains("canonical")
             ] if False else QCA[QCA.tag.str.endswith("canonical")]
strong = strong[strong.spearman_rho.abs() >= 0.3].sort_values(
    "spearman_rho", key=np.abs, ascending=False)
log(f"QC association (canonical): {len(strong)} component-covariate pairs with "
    f"|Spearman| >= 0.3")
for t in strong.head(12).itertuples():
    log(f"    {t.tag:38s} {t.component:4s} ~ {t.qc_variable:22s} rho={t.spearman_rho:+.3f}")


# ------------------------------------------------------- parallel analysis
pa_rows = []
for r in SEL[SEL.config == "canonical"].itertuples():
    Z = pd.read_parquet(OUT / "preprocessing" / "matrices" / f"{r.tag}.parquet")
    pa = pt.horn_parallel_analysis(Z, n_iter=100, random_state=cfg.seed)
    pa.insert(0, "representation", r.representation)
    pa_rows.append(pa)
PA = pd.concat(pa_rows, ignore_index=True)
PA.to_csv(P("pca", "parallel_analysis.csv"), index=False)
npa = PA.groupby("representation")["retained"].sum()
log("parallel analysis (95th percentile of permuted eigenvalues): " +
    ", ".join(f"{k}={int(v)}" for k, v in npa.items()))


# -------------------------------------------------------------- 5. figures
def scree_figure(rep: str, tag: str):
    V = VAR[VAR.tag == tag]
    pa = PA[PA.representation == rep]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(1, len(V) + 1)
    ax[0].bar(x, 100 * V.explained_variance_ratio_ if hasattr(V, "explained_variance_ratio_")
              else 100 * V["explained_variance_ratio"], color="#4C78A8")
    if len(pa):
        ax[0].plot(x[:len(pa)], 100 * pa.observed_eigenvalue.to_numpy() /
                   V["eigenvalue"].sum(), "k.-", lw=1, ms=4, label="observed")
        ax[0].plot(x[:len(pa)], 100 * pa.iloc[:, -2].to_numpy() / V["eigenvalue"].sum(),
                   "r--", lw=1, label="permuted 95th pct")
        ax[0].legend(fontsize=8)
    ax[0].set_xlabel("component")
    ax[0].set_ylabel("explained variance (%)")
    ax[0].set_title(f"scree - {rep}")
    ax[1].plot(x, 100 * V["cumulative_ratio"], "o-", color="#4C78A8", ms=4)
    for t, c in zip([80, 90, 95], ["#999", "#777", "#555"]):
        ax[1].axhline(t, color=c, ls=":", lw=1)
    ax[1].set_xlabel("number of components")
    ax[1].set_ylabel("cumulative explained variance (%)")
    ax[1].set_title("cumulative")
    ax[1].set_ylim(0, 101)
    fig.tight_layout()
    fig.savefig(P("figures", "pca", f"scree_{tag}.png"), dpi=150)
    plt.close(fig)


def loading_heatmap(tag: str, n: int = 5):
    CL = pd.read_csv(OUT / "pca" / "correlation_loadings" / f"{tag}.csv", index_col=0)
    CL = CL.iloc[:, :n]
    fig, ax = plt.subplots(figsize=(1.1 * n + 4.5, 0.32 * len(CL) + 1.5))
    im = ax.imshow(CL.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(CL.shape[1]), CL.columns)
    ax.set_yticks(range(len(CL)), CL.index, fontsize=7)
    for i in range(CL.shape[0]):
        for j in range(CL.shape[1]):
            v = CL.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(v) > 0.6 else "black")
    ax.set_title(f"correlation loadings - {tag}", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Pearson r")
    fig.tight_layout()
    fig.savefig(P("figures", "pca", f"loadings_{tag}.png"), dpi=150)
    plt.close(fig)


def score_scatter(tag: str, rep: str):
    S = pd.read_parquet(OUT / "pca" / "scores" / f"{tag}.parquet")
    dom = fs.F2["dominant_state"].reindex(S.index)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    ax[0].hexbin(S.PC1, S.PC2, gridsize=60, cmap="viridis", bins="log", mincnt=1)
    ax[0].set_xlabel("PC1"); ax[0].set_ylabel("PC2")
    ax[0].set_title(f"density - {rep}")
    colors = {"immobile": "#4C78A8", "confined": "#F58518",
              "free": "#54A24B", "directed": "#E45756"}
    for s, c in colors.items():
        m = (dom == s).to_numpy()
        if m.sum():
            ax[1].scatter(S.PC1[m], S.PC2[m], s=3, alpha=0.35, c=c,
                          label=f"{s} (n={int(m.sum())})", linewidths=0)
    ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2")
    ax[1].set_title("coloured by DC-MSS dominant state (not a clustering input)")
    ax[1].legend(fontsize=7, markerscale=3)
    fig.tight_layout()
    fig.savefig(P("figures", "pca", f"scores_{tag}.png"), dpi=150)
    plt.close(fig)


for r in SEL[SEL.config == FIG_CONFIG].itertuples():
    scree_figure(r.representation, r.tag)
    loading_heatmap(r.tag)
    if INV.loc[INV.tag == r.tag, "n_columns"].iat[0] >= 2:
        score_scatter(r.tag, r.representation)
log(f"figures written to {OUT / 'figures' / 'pca'}")

with open(P("pca", "stage3_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG) + "\n")
print("\nStage 3 complete ->", OUT / "pca")
