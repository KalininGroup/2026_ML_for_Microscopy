"""Stage 7b - interpretation of the shortlisted models.

For each shortlisted partition: cluster profiles in original units, cluster
composition against the (non-input) reference partitions, per-well prevalence,
representative trajectories with their DC-MSS state sequences, and
cluster-averaged MSD curves.

Driven by the shortlist rather than by a single automatically selected model,
so that the trade-offs between candidates stay visible.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import checkpoint as ck

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vfp import io, manifests, viz
from vfp.config import OUT, STATES, RunConfig, ensure_out

MAX_MODELS = 8

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
fs = io.load_fingerprints(augmented=True, derived=True)
LOG: list[str] = []


def log(m):
    print(m)
    LOG.append(m)


SHORT = pd.read_csv(OUT / "interpretation" / "model_shortlist.csv")
STRUCT = pd.read_parquet(OUT / "comparison" / "state_structure.parquet")

# one entry per distinct partition, keeping the lens labels
SHORT["model_key"] = SHORT.job + "__" + SHORT.key
grp = (SHORT.groupby("model_key")
       .agg(lenses=("lens", lambda s: " | ".join(sorted(set(s)))),
            job=("job", "first"), key=("key", "first"),
            representation=("representation", "first"),
            level=("level", "first"), combination=("combination", "first"),
            config=("config", "first"), pca_input=("pca_input", "first"),
            algorithm=("algorithm", "first"), k=("n_clusters", "first"),
            silhouette=("silhouette", "first"))
       .reset_index())
# prefer partitions nominated by more lenses, then by stability if present
grp["n_lenses"] = grp.lenses.str.count(r"\|") + 1
MODELS = grp.sort_values(["n_lenses", "silhouette"], ascending=False).head(MAX_MODELS)
MODELS.to_csv(P("interpretation", "interpreted_models.csv"), index=False)
log(f"interpreting {len(MODELS)} shortlisted partitions")

QC_COVS = ["n_spots", "duration_s", "frame_interval_s", "gap_fraction",
           "msd_logfit_r2", "n_lag1_pairs"]


def labels_of(m):
    s = pd.read_parquet(OUT / "clustering" / "labels" / f"{m.job}.parquet")[m.key]
    return s[s >= 0]


def interpret(m) -> None:
    lab = labels_of(m)
    name = m.model_key
    specs = manifests.combo_specs(m.combination, m.level)
    rows = []
    for s in specs:
        v = fs.column(s.column).reindex(lab.index)
        if not np.issubdtype(v.dtype, np.number):
            ct = pd.crosstab(lab, v, normalize="index")
            for (c, lv), val in ct.stack().items():
                rows.append({"descriptor": s.column, "cluster": int(c),
                             "level_value": lv, "statistic": "fraction",
                             "value": float(val)})
            continue
        v = v.replace([np.inf, -np.inf], np.nan)
        overall = v.median()
        groups = [v[lab == c].dropna().to_numpy() for c in sorted(lab.unique())]
        groups = [g for g in groups if len(g) > 1]
        eps2 = np.nan
        if len(groups) >= 2:
            H, _ = kruskal(*groups)
            n = sum(len(g) for g in groups)
            eps2 = float((H - len(groups) + 1) / (n - len(groups)))
        for c in sorted(lab.unique()):
            s_ = v[lab == c]
            rows.append({"descriptor": s.column, "cluster": int(c),
                         "level_value": "", "statistic": "median",
                         "value": float(s_.median()),
                         "q25": float(s_.quantile(.25)),
                         "q75": float(s_.quantile(.75)),
                         "n": int(s_.notna().sum()),
                         "log2_fold_vs_overall":
                             float(np.log2(s_.median() / overall))
                             if overall > 0 and s_.median() > 0 else np.nan,
                         "kruskal_epsilon_squared": eps2})
    pd.DataFrame(rows).to_csv(
        P("interpretation", "profiles", f"{name}__profiles.csv"), index=False)

    size = lab.value_counts().sort_index().rename("n").to_frame()
    size["pct"] = 100 * size.n / size.n.sum()
    size.to_csv(P("interpretation", "profiles", f"{name}__cluster_sizes.csv"))

    for c in ["dominant_state", "occupied_state_set", "first_final_state"]:
        pd.crosstab(lab, STRUCT[c].reindex(lab.index), normalize="index").to_csv(
            P("interpretation", "profiles", f"{name}__vs_{c}.csv"))
    for c in ["cell_line", "variant", "condition"]:
        pd.crosstab(lab, fs.meta[c].reindex(lab.index), normalize="index").to_csv(
            P("interpretation", "profiles", f"{name}__vs_{c}.csv"))

    wells = fs.meta["well_id"].reindex(lab.index)
    prev = pd.crosstab(wells, lab, normalize="index")
    prev.to_csv(P("interpretation", "profiles", f"{name}__prevalence_by_well.csv"))
    ct = pd.crosstab(fs.meta["condition"].reindex(lab.index), lab)
    chi2, pval, _, _ = chi2_contingency(ct)
    cram = float(np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1))))

    # well-level test: the well, not the trajectory, is the replicate
    wc = prev.join(fs.meta.groupby("well_id")["condition"].first())
    kw = {}
    for c in sorted(lab.unique()):
        groups = [g[c].to_numpy() for _, g in wc.groupby("condition") if len(g) > 1]
        if len(groups) >= 2:
            H, p = kruskal(*groups)
            kw[int(c)] = {"kruskal_H": float(H), "p_value": float(p),
                          "n_condition_groups": len(groups)}
    log(f"  [{name}] k={int(m.k)}  sizes "
        f"{', '.join(f'{int(i)}:{int(r.n)} ({r.pct:.1f}%)' for i, r in size.iterrows())}")
    log(f"      condition association: Cramer's V = {cram:.3f} (trajectory level, "
        f"trajectories are not independent); well-level Kruskal p-values "
        f"{[round(v['p_value'], 4) for v in kw.values()]}")

    conf = []
    for q in QC_COVS:
        v = fs.QC[q].reindex(lab.index).replace([np.inf, -np.inf], np.nan)
        groups = [v[lab == c].dropna().to_numpy() for c in sorted(lab.unique())]
        groups = [g for g in groups if len(g) > 1]
        if len(groups) < 2:
            continue
        H, p = kruskal(*groups)
        n = sum(len(g) for g in groups)
        conf.append({"covariate": q, "epsilon_squared":
                     float((H - len(groups) + 1) / (n - len(groups))),
                     "p_value": float(p),
                     **{f"median_cluster_{c}": float(v[lab == c].median())
                        for c in sorted(lab.unique())}})
    CF = pd.DataFrame(conf)
    CF.to_csv(P("interpretation", "profiles", f"{name}__technical.csv"),
              index=False)
    strong = CF[CF.epsilon_squared >= 0.10]
    log(f"      technical covariates with eps^2 >= 0.10: "
        + (", ".join(f"{t.covariate} ({t.epsilon_squared:.2f})"
                     for t in strong.itertuples()) if len(strong) else "none"))


def matrix_for(m) -> pd.DataFrame:
    """Locate the feature matrix a partition was computed on.

    Approach B and the subgroup runs name their matrix after the job itself;
    the grid runs strip the PCA-input suffix.  Try both before giving up.
    """
    base = OUT / "preprocessing" / "matrices"
    for cand in (m.tag_guess, m.job, m.job.rsplit("__", 1)[0]):
        p = base / f"{cand}.parquet"
        if p.exists():
            return pd.read_parquet(p)
    raise FileNotFoundError(f"no feature matrix for {m.job}")


def medoids(m, n_per=2) -> pd.DataFrame:
    lab = labels_of(m)
    Z = matrix_for(m).reindex(lab.index)
    out = []
    for c in sorted(lab.unique()):
        A = Z[lab == c].to_numpy(dtype=float)
        ids = Z.index[lab == c]
        d = np.linalg.norm(A - A.mean(0), axis=1)
        for rank, j in enumerate(np.argsort(d)[:n_per]):
            out.append({"cluster": int(c), "rank": rank, "track_id": ids[j],
                        "dominant_state": STRUCT["dominant_state"].get(ids[j]),
                        "duration_s": float(fs.QC.duration_s.get(ids[j])),
                        "n_spots": int(fs.QC.n_spots.get(ids[j]))})
    return pd.DataFrame(out)


def figures(m):
    name = m.model_key
    lab = labels_of(m)
    try:
        R = medoids(m)
    except Exception as e:
        log(f"      medoid selection failed: {e!r}")
        return
    R.to_csv(P("interpretation", "profiles", f"{name}__representatives.csv"),
             index=False)
    SEG = viz.segments()
    clusters = sorted(R.cluster.unique())
    n_per = int(R["rank"].max()) + 1
    fig, axes = plt.subplots(len(clusters), 2 * n_per, squeeze=False,
                             figsize=(3.0 * 2 * n_per, 2.7 * len(clusters)))
    for i, c in enumerate(clusters):
        for j, t in enumerate(R[R.cluster == c].itertuples()):
            sp = viz.spots(t.track_id, fs.meta.loc[t.track_id, "movie_id"])
            seg = SEG[SEG.track_id == t.track_id]
            viz.plot_trajectory(axes[i][2 * j], sp, seg,
                                f"cluster {c} #{t.rank} [{t.dominant_state}]")
            viz.plot_state_sequence(axes[i][2 * j + 1], sp, seg)
    fig.suptitle(f"representative trajectories - {name}", fontsize=9)
    fig.tight_layout()
    fig.savefig(P("figures", "interpretation", f"representatives_{name}.png"),
                dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    rows = []
    for c in sorted(lab.unique()):
        E = viz.ensemble_msd(lab.index[lab == c], fs.meta, fs.QC,
                             max_lag_s=0.4, max_tracks=120, seed=cfg.seed)
        if not len(E):
            continue
        E["cluster"] = int(c)
        rows.append(E)
        ax.loglog(E.lag_s, E.msd_um2, "o-", ms=3, lw=1.2,
                  label=f"cluster {c} (n={int((lab == c).sum())})")
    if rows:
        pd.concat(rows).to_csv(
            P("interpretation", "profiles", f"{name}__msd_curves.csv"), index=False)
    ax.set_xlabel("lag time (s)")
    ax.set_ylabel(r"ensemble MSD ($\mu$m$^2$)")
    ax.set_title(f"cluster-averaged MSD - {name}", fontsize=8)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(P("figures", "interpretation", f"msd_{name}.png"), dpi=150)
    plt.close(fig)


INV = pd.read_csv(OUT / "preprocessing" / "matrix_inventory.csv")
tagmap = INV.set_index(["representation", "config"])["tag"].to_dict()
MODELS["tag_guess"] = [
    tagmap.get((r.representation, r.config), r.job.rsplit("__", 1)[0])
    for r in MODELS.itertuples()]
for m in MODELS.itertuples():
    try:
        interpret(m)
    except Exception as e:
        log(f"  interpretation failed for {m.model_key}: {e!r}")
    try:
        figures(m)
    except Exception as e:
        log(f"  figures failed for {m.model_key}: {e!r}")

with open(P("interpretation", "stage7b_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG) + "\n")
print("\nStage 7b complete")
