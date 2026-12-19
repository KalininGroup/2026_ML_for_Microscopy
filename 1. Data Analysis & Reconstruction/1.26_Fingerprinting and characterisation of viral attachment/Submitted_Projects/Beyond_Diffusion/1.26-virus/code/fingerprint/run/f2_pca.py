"""Stage 2 - preprocessing and PCA90 for the seven primary combinations.

One principal preprocessing strategy (documented in ``vfpfull.prep``).  PCA is
fitted independently per representation on its own complete eligible
population; the component count is re-derived from this dataset and never
inherited from the pilot.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from vfpfull import ckpt
from vfpfull.config import (COMBINATIONS, OUT, P, SEED, VARIANCE_TARGET,
                            ensure_out)
from vfpfull.prep import (PRIMARY_SPECS, REDUNDANCY_DROPS, Preprocessor,
                          effective_rank, fit_pca, reduce_redundancy, specs_for)

ensure_out()
LOG = OUT / "logs" / "stage2_pca.txt"
LOG.write_text("", encoding="utf-8")
pr = ckpt.Progress("Stage 2/6 - Preprocessing and PCA90", len(COMBINATIONS), LOG)


def log(m):
    pr.note(str(m))


# ------------------------------------------------------------------- inputs
F = OUT / "features"
F1 = pd.read_parquet(F / "F1_primary.parquet")
F2 = pd.read_parquet(F / "F2_primary.parquet")
F3 = pd.read_parquet(F / "F3_primary.parquet")
QC = pd.read_parquet(F / "feature_QC.parquet")
META = pd.read_parquet(F / "trajectory_metadata.parquet")
X = pd.concat([F1, F2, F3], axis=1)
assert X.index.is_unique and X.index.equals(META.index), "track_id alignment failure"
log(f"feature matrix {X.shape}; metadata {META.shape}")

# ------------------------------------------------------- manifest + drops
man = pd.DataFrame(PRIMARY_SPECS,
                   columns=["column", "block", "group", "transform", "role"])
man["available_pct"] = [100 * X[c].replace([np.inf, -np.inf], np.nan).notna().mean()
                        if c in X else np.nan for c in man.column]
man.to_csv(P("features", "primary_feature_manifest.csv"), index=False)

plan = []
for combo in COMBINATIONS:
    kept, removed = reduce_redundancy(specs_for(combo))
    plan.append(dict(combination=combo, n_specs_before=len(specs_for(combo)),
                     n_specs_after=len(kept), removed=";".join(removed) or "none"))
pd.DataFrame(plan).to_csv(P("preprocessing", "redundancy_reduction_plan.csv"), index=False)
log("redundancy plan:\n" + pd.DataFrame(plan).to_string(index=False))

# --- verify the drop relationships hold on the FULL population -----------
rows = []
ent = X[[f"time_frac_{s}" for s in ["immobile", "confined", "free", "directed"]]]
p = ent.to_numpy(float)
with np.errstate(divide="ignore", invalid="ignore"):
    lp = np.where(p > 0, p * np.log(p), 0.0)
recon = -np.nansum(lp, axis=1) / np.log(4)
err = np.nanmax(np.abs(recon - X["occupancy_entropy"].to_numpy(float)))
rows.append(dict(dropped="occupancy_entropy", counterpart="time_frac_* composition",
                 statistic="max abs reconstruction error", value=float(err),
                 pilot_value=1.67e-16, material_deviation=bool(err > 1e-9)))
m = X[["D_effective_100ms", "global_D_dcmss_gap_aware_time_weighted_mean"]].dropna()
rho = spearmanr(m.iloc[:, 0], m.iloc[:, 1]).correlation
rows.append(dict(dropped="global_D_dcmss_gap_aware_time_weighted_mean",
                 counterpart="D_effective_100ms", statistic="Spearman rho",
                 value=float(rho), pilot_value=0.987,
                 material_deviation=bool(abs(rho) < 0.90)))
for name, idx in [("single_state", META.index[META.is_multistate == 0]),
                  ("multi_state", META.index[META.is_multistate == 1])]:
    mm = X.loc[idx, ["D_effective_100ms",
                     "global_D_dcmss_gap_aware_time_weighted_mean"]].dropna()
    r = spearmanr(mm.iloc[:, 0], mm.iloc[:, 1]).correlation if len(mm) > 10 else np.nan
    rows.append(dict(dropped="global_D_dcmss_gap_aware_time_weighted_mean",
                     counterpart=f"D_effective_100ms ({name}, n={len(mm)})",
                     statistic="Spearman rho", value=float(r), pilot_value=0.986,
                     material_deviation=bool(np.isfinite(r) and abs(r) < 0.90)))
RV = pd.DataFrame(rows)
RV.to_csv(P("preprocessing", "redundancy_verification_full.csv"), index=False)
log("redundancy verification on the full population:\n" + RV.to_string(index=False))
if RV.material_deviation.any():
    log("!! MATERIAL DEVIATION from the pilot evidence - reported, manifest unchanged")

# ----------------------------------------------- per-representation PCA90
elig_rows, var_rows, load_rows, assoc_rows, report_rows, pop_rows = [], [], [], [], [], []
QC_VARS = ["duration_s", "n_spots", "gap_fraction", "msd_logfit_r2",
           "frame_interval_s", "n_lag1_pairs", "n_valid_triplets",
           "n_gap_events", "max_consec_missing", "bad_window_fraction"]
qc_avail = [c for c in QC_VARS if c in QC.columns]

for combo in COMBINATIONS:
    tag = combo.replace("+", "")
    pp = Preprocessor(combo, reduce=True, block_weighting=True)
    req = pp.required()
    idx = pp.eligible_index(X)
    excl = X.index.difference(idx)

    # why each excluded trajectory is excluded
    sub = X.loc[excl, [c for c in req if c in X.columns]].replace([np.inf, -np.inf], np.nan)
    reasons = sub.isna().sum().sort_values(ascending=False)
    for c, n in reasons.items():
        if n:
            elig_rows.append(dict(combination=combo, column=c, n_missing=int(n),
                                  pct_of_excluded=100 * n / max(len(excl), 1)))

    D = pp.fit_transform(X)
    D.to_parquet(P("preprocessing", f"matrix_{tag}.parquet"))
    rep = pp.report()
    rep.to_csv(P("preprocessing", f"encoding_{tag}.csv"), index=False)
    report_rows.append(rep)

    model, S, VT, ncomp = fit_pca(D, VARIANCE_TARGET, SEED)
    S.to_parquet(P("pca", f"scores_{tag}.parquet"))
    VT["combination"] = combo
    VT.to_csv(P("pca", f"variance_{tag}.csv"), index=False)
    var_rows.append(VT)
    with open(P("pca", f"model_{tag}.pkl"), "wb") as fh:
        pickle.dump({"preprocessor": pp, "pca": model, "n_components": ncomp,
                     "columns": list(D.columns)}, fh)

    L = pd.DataFrame(model.components_[:ncomp].T, index=D.columns,
                     columns=S.columns)
    L.to_csv(P("pca", f"loadings_{tag}.csv"))
    sd = np.sqrt(model.explained_variance_[:ncomp])
    CL = L.mul(sd, axis=1).div(D.std(axis=0, ddof=0), axis=0)
    CL.to_csv(P("pca", f"correlation_loadings_{tag}.csv"))
    for pc in S.columns:
        for col, v in L[pc].items():
            load_rows.append(dict(combination=combo, component=pc, column=col,
                                  loading=float(v),
                                  correlation_loading=float(CL.loc[col, pc])))

    # association of each retained PC with physical and QC variables
    for pc in S.columns:
        for q in qc_avail:
            v = QC.loc[S.index, q]
            ok = v.notna() & np.isfinite(v)
            if ok.sum() > 100:
                r = spearmanr(S.loc[ok[ok].index, pc], v[ok]).correlation
                assoc_rows.append(dict(combination=combo, component=pc,
                                       variable=q, kind="QC",
                                       spearman=float(r), n=int(ok.sum())))
        for q in ["D_effective_100ms", "radius_gyration_um", "alpha_nonnegative",
                  "asymmetry_wagner", "switching_rate_per_s", "longest_run_fraction"]:
            if q not in X.columns:
                continue
            v = X.loc[S.index, q]
            ok = v.notna() & np.isfinite(v)
            if ok.sum() > 100:
                r = spearmanr(S.loc[ok[ok].index, pc], v[ok]).correlation
                assoc_rows.append(dict(combination=combo, component=pc,
                                       variable=q, kind="physical",
                                       spearman=float(r), n=int(ok.sum())))

    ev = model.explained_variance_ratio_
    pop_rows.append(dict(
        combination=combo, n_columns=D.shape[1], n_eligible=len(idx),
        pct_eligible=100 * len(idx) / len(X), n_excluded=len(excl),
        dropped_by_redundancy=";".join(pp.removed) or "none",
        n_components_90=ncomp, variance_at_n=float(np.cumsum(ev)[ncomp - 1]),
        pc1_pct=100 * float(ev[0]), pc1_3_pct=100 * float(np.sum(ev[:3])),
        effective_rank=effective_rank(model.explained_variance_),
        block_dof=json.dumps(pp.state_.get("block_dof", {})),
        block_weight=json.dumps({k: round(v, 4) for k, v in
                                 pp.state_.get("block_weight", {}).items()}),
        n_eligible_multistate=int(META.loc[idx, "is_multistate"].sum()),
        pct_eligible_multistate=100 * float(META.loc[idx, "is_multistate"].mean())))

    # figures
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(range(1, len(ev) + 1), 100 * ev, color="#4C78A8")
    ax[0].axvline(ncomp + 0.5, color="#E45756", ls="--",
                  label=f"PCA90 = {ncomp} components")
    ax[0].set_xlabel("component"); ax[0].set_ylabel("% variance")
    ax[0].set_title(f"{combo}  scree  (n={len(idx):,})"); ax[0].legend(fontsize=8)
    ax[1].plot(range(1, len(ev) + 1), 100 * np.cumsum(ev), "o-", color="#4C78A8")
    ax[1].axhline(90, color="#E45756", ls="--")
    ax[1].set_xlabel("components"); ax[1].set_ylabel("cumulative % variance")
    ax[1].set_title("cumulative")
    fig.tight_layout()
    fig.savefig(P("figures", "pca", f"scree_{tag}.png"), dpi=130)
    plt.close(fig)

    top = CL.abs().max(axis=1).sort_values(ascending=False).head(12).index
    fig, ax = plt.subplots(figsize=(7, max(3, 0.32 * len(top))))
    im = ax.imshow(CL.loc[top].to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1,
                   aspect="auto")
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top, fontsize=7)
    ax.set_xticks(range(len(S.columns))); ax.set_xticklabels(S.columns, fontsize=7)
    ax.set_title(f"{combo}: correlation loadings (PCA90, {ncomp} comp)", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=.8)
    fig.tight_layout()
    fig.savefig(P("figures", "pca", f"loadings_{tag}.png"), dpi=130)
    plt.close(fig)

    pr.step(combo, extra=f"n={len(idx):,}, {D.shape[1]} cols, PCA90={ncomp}")

POP = pd.DataFrame(pop_rows)
POP.to_csv(P("preprocessing", "complete_case_populations.csv"), index=False)
pd.DataFrame(elig_rows).to_csv(P("preprocessing", "exclusion_reasons.csv"), index=False)
pd.concat(report_rows, ignore_index=True).to_csv(
    P("preprocessing", "encoding_report.csv"), index=False)
pd.concat(var_rows, ignore_index=True).to_csv(P("pca", "variance_all.csv"), index=False)
pd.DataFrame(load_rows).to_csv(P("pca", "loadings_all.csv"), index=False)
pd.DataFrame(assoc_rows).to_csv(P("pca", "component_associations.csv"), index=False)

# ------------------------------------------------- eligibility by subgroup
rows = []
for combo in COMBINATIONS:
    pp = Preprocessor(combo)
    idx = pp.eligible_index(X)
    flag = pd.Series(X.index.isin(idx), index=X.index)
    for by in ["cell_condition", "condition", "cell_line", "well_id", "session",
               "virus", "virus_state", "is_multistate", "frame_interval_ms"]:
        if by not in META.columns:
            continue
        g = flag.groupby(META[by].astype(str)).agg(["size", "sum"])
        for grp, r in g.iterrows():
            rows.append(dict(combination=combo, grouping=by, group=grp,
                             n_total=int(r["size"]), n_eligible=int(r["sum"]),
                             pct_eligible=100 * r["sum"] / r["size"]))
E = pd.DataFrame(rows)
E.to_csv(P("preprocessing", "eligibility_by_subgroup.csv"), index=False)

log("\ncomplete-case populations and PCA90:\n" + POP[
    ["combination", "n_columns", "n_eligible", "pct_eligible", "n_components_90",
     "pc1_pct", "effective_rank", "pct_eligible_multistate"]].round(3).to_string(index=False))
worst = E.sort_values("pct_eligible").head(10)
log("\nlowest eligibility subgroups:\n" + worst.round(2).to_string(index=False))
pr.finish(str(OUT / "pca"))
