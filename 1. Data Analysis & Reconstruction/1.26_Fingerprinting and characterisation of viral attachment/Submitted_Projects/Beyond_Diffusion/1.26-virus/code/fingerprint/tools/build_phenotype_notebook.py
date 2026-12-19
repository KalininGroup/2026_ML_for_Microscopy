"""Generate the interactive phenotype-discovery notebook (request B12).

The notebook reads saved phenotype-discovery tables only. It never fits a
model, never recomputes a descriptor and never opens a spot table except in
the explicitly on-demand representative-trajectory cell.

    python tools/build_phenotype_notebook.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phen.config import CLEANED

DATASETS = {"full_dataset": CLEANED / "feature_clustering_full_primary_v1",
            "S24_Calu3": CLEANED / "feature_clustering_S24_primary_v1"}

CELLS = []


def md(src):
    CELLS.append({"cell_type": "markdown", "metadata": {},
                  "source": src.strip("\n").splitlines(keepends=True)})


def code(src):
    CELLS.append({"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [], "source": src.strip("\n").splitlines(keepends=True)})


md(r"""
# Phenotype discovery explorer

Cluster-level biological evaluation of every saved clustering model, for both
training populations.

The unit of interpretation here is the **individual cluster**, not the whole
partition. A single motion phenotype can be reproducibly enriched in one
condition while the overall cluster-prevalence distributions of the two
conditions stay close — the aggregate Jensen–Shannon metrics of the earlier
analysis cannot see that, and this notebook is built to.

**This notebook reads saved tables only.** Nothing is refitted.

## How to read the evidence

Trajectories are **not** independent biological replicates. Movies are nested
in wells, wells in sessions, and there are two experimental days. Prefer, in
order: equal-well-weighted differences → consistency of individual well
ordering → movie-level support → trajectory-weighted differences.

Many models and many clusters are being searched at once, so some apparently
strong contrasts will be selection artefacts. Treat everything here as
exploratory phenotype discovery. Effect size, experimental consistency,
observational support and physical interpretability are the criteria;
p-values are deliberately absent.

## Contents

1. Setup and dataset picker
2. Candidate browser — ranking, contrast, regime, support filters
3. Individual cluster report
4. Cluster prevalence across wells and movies
5. Signed biological contrasts across days
6. Absolute versus relative enrichment
7. Enrichment versus within-condition variability
8. Enrichment versus acquisition sensitivity
9. Physical and temporal profile of a cluster
10. Representative trajectories (on demand — reads spot tables)
11. Membership overlap between manually selected candidates
12. Caveats
""")

code(r'''
# ---- 1. Setup -------------------------------------------------------------
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import ipywidgets as W
from IPython.display import display, Markdown, Image
warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 120)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .25,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})

PROJECT = Path(r"__PROJECT__")
sys.path.insert(0, str(PROJECT / "fingerprint"))
DATASETS = __DATASETS__
DATASETS = {k: Path(v) for k, v in DATASETS.items()}
# gated on the table the explorer actually reads: a run that was interrupted
# between the core tables and the ranking stage must not appear as available
AVAILABLE = {k: v for k, v in DATASETS.items()
             if (v / "phenotype_discovery" / "tables"
                 / "cluster_contrasts_with_objectives.csv").exists()}
print("populations with phenotype-discovery results:", list(AVAILABLE))

_CACHE = {}

def load(ds_name):
    """Load every phenotype table for one training population (cached)."""
    if ds_name in _CACHE:
        return _CACHE[ds_name]
    T = AVAILABLE[ds_name] / "phenotype_discovery" / "tables"
    d = {"dir": AVAILABLE[ds_name], "tables": T}
    def rd(name, **kw):
        p = T / name
        return pd.read_csv(p, **kw) if p.exists() else pd.DataFrame()
    d["contrasts"]  = rd("cluster_contrasts_with_objectives.csv")
    d["categories"] = rd("candidate_categories.csv")
    d["ranked"]     = rd("ranked_candidates.csv")
    d["support"]    = rd("cluster_support.csv")
    d["profiles"]   = rd("cluster_profiles.csv")
    d["prevalence"] = rd("cluster_prevalence.csv")
    d["repro"]      = rd("cluster_day_reproducibility.csv")
    d["acq"]        = rd("cluster_acquisition_sensitivity.csv")
    d["plan"]       = rd("comparison_plan.csv")
    p = T / "cluster_prevalence_by_movie.parquet"
    d["prev_movie"] = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    # the acquisition setting is not stored in the metadata parquet; it is
    # joined at run time from the movie acquisition table, exactly as the
    # analysis code does, so the notebook and the tables agree
    from phen.core import _attach_setting
    m = pd.read_parquet(AVAILABLE[ds_name] / "features"
                        / "trajectory_metadata.parquet")
    m = _attach_setting(m)
    m["day"] = m.replicate.astype(str)
    d["meta"] = m
    _CACHE[ds_name] = d
    return d

def labels_of(ds_name, model_id):
    base = AVAILABLE[ds_name]
    for sub in ("clustering/labels", "multistate/labels"):
        p = base / sub / f"{model_id}.parquet"
        if p.exists():
            return pd.read_parquet(p)["cluster"]
    raise FileNotFoundError(model_id)

print({k: load(k)["contrasts"].shape for k in AVAILABLE})
'''.replace("__PROJECT__", str(CLEANED.parent))
   .replace("__DATASETS__", json.dumps({k: str(v) for k, v in DATASETS.items()})))

md(r"""
## 2. Candidate browser

Every selector below is independent. Nothing is pre-filtered for you beyond
the support thresholds you set here, and **all** clusters remain in the
underlying tables — lowering the thresholds reveals more candidates without
any recomputation.

`regime` controls the acquisition matching:

| regime | meaning |
|---|---|
| `all` | complete available population, acquisition **not** matched |
| `common_setting` | restricted to settings both sides share |
| `common_setting_window` | also matched on acquisition window |
| `D1_all` / `D2_all` | one session only, acquisition not matched |
| `D1_common_setting` / `D2_common_setting` | one session, settings matched |
| `stratum_S20` / `stratum_S24` / `stratum_S33` | a single acquisition setting |
""")

code(r'''
# ---- 2. Candidate browser -------------------------------------------------
w_ds   = W.Dropdown(description="population", options=list(AVAILABLE),
                    value=list(AVAILABLE)[0], layout=W.Layout(width="340px"))
w_ana  = W.Dropdown(description="analysis", options=["global", "multi_state", "both"],
                    value="both", layout=W.Layout(width="260px"))
w_con  = W.Dropdown(description="contrast", options=[], layout=W.Layout(width="420px"))
w_reg  = W.Dropdown(description="regime", options=[], layout=W.Layout(width="320px"))
w_rank = W.Dropdown(description="ranking", options=[], layout=W.Layout(width="420px"))
w_rep  = W.SelectMultiple(description="represent.", options=[], rows=5,
                          layout=W.Layout(width="230px"))
w_alg  = W.SelectMultiple(description="algorithm", options=[], rows=4,
                          layout=W.Layout(width="230px"))
w_mintraj  = W.IntText(description="min n/side", value=10, layout=W.Layout(width="200px"))
w_minmov   = W.IntText(description="min movies", value=3, layout=W.Layout(width="200px"))
w_minwell  = W.IntText(description="min wells", value=2, layout=W.Layout(width="200px"))
w_maxshare = W.FloatSlider(description="max 1-movie share", value=0.60, min=0.1,
                           max=1.0, step=0.05, layout=W.Layout(width="330px"),
                           style={"description_width": "initial"})
w_minsil   = W.FloatSlider(description="min silhouette", value=-1.0, min=-1.0,
                           max=1.0, step=0.05, layout=W.Layout(width="330px"),
                           style={"description_width": "initial"})
w_nonoise  = W.Checkbox(description="exclude HDBSCAN noise category", value=True,
                        indent=False)
w_nrows    = W.IntSlider(description="rows", value=30, min=5, max=300, step=5,
                         layout=W.Layout(width="300px"))
w_sort     = W.Dropdown(description="sort by", options=[], layout=W.Layout(width="420px"))
out_tab = W.Output()

def _set(widget, options, prefer=None):
    """Assign options AND a value: a Dropdown built empty keeps value=None."""
    vals = [o[1] if isinstance(o, tuple) else o for o in options]
    widget.options = options
    if not vals:
        widget.value = () if isinstance(widget, W.SelectMultiple) else None
        return
    if isinstance(widget, W.SelectMultiple):
        widget.value = tuple(vals)
        return
    if widget.value in vals:
        return
    widget.value = prefer if prefer in vals else vals[0]

SORTS = ["abs_diff_well_pp", "diff_well_pp", "abs_log2_ratio",
         "log2_prevalence_ratio_haldane", "diff_trajectory_pp",
         "abs_diff_well_over_sd", "frac_well_pairs_same_direction",
         "min_abs_delta_pp", "enrichment_over_acquisition_sensitivity",
         "population_prevalence", "min_cluster_n", "pareto_front"]

#: assigning a widget value fires its observer immediately, so repopulating
#: the selectors would otherwise redraw the table several times against a
#: half-updated selector combination
_BUSY = {"on": False}

def on_ds(_=None):
    if _BUSY["on"]:
        return
    _BUSY["on"] = True
    try:
        _on_ds_inner()
    finally:
        _BUSY["on"] = False
    refresh()

def _on_ds_inner():
    d = load(w_ds.value)
    C = d["contrasts"]
    _set(w_con, sorted(C.contrast.unique()), "Calu3_Wuhan_vs_Omicron")
    _set(w_reg, sorted(C.regime.unique()), "common_setting")
    rk = d["ranked"]
    _set(w_rank, ["(none - sort only)"] + (sorted(rk.ranking.unique())
                                           if len(rk) else []))
    _set(w_rep, sorted(C.representation.dropna().unique())
         if "representation" in C else [])
    _set(w_alg, sorted(C.algorithm.dropna().unique()) if "algorithm" in C else [])
    _set(w_sort, [s for s in SORTS if s in C.columns], "abs_diff_well_pp")

def current():
    d = load(w_ds.value)
    C = d["contrasts"]
    if not len(C) or not {"contrast", "regime"} <= set(C.columns):
        return pd.DataFrame()
    S = C[(C.contrast == w_con.value) & (C.regime == w_reg.value)].copy()
    if w_ana.value != "both" and "analysis" in S:
        S = S[S.analysis == w_ana.value]
    if "representation" in S and w_rep.value:
        S = S[S.representation.isin(w_rep.value) | S.representation.isna()]
    if "algorithm" in S and w_alg.value:
        S = S[S.algorithm.isin(w_alg.value) | S.algorithm.isna()]
    if w_nonoise.value and "is_noise_category" in S:
        S = S[~S.is_noise_category.fillna(False)]
    if "comparison_available" in S:
        S = S[S.comparison_available.fillna(False)]
    if {"n_A", "n_B"} <= set(S.columns):
        S = S[S[["n_A", "n_B"]].min(axis=1) >= w_mintraj.value]
    for col, thr, op in (("n_movies_present", w_minmov.value, "ge"),
                         ("n_wells_present", w_minwell.value, "ge"),
                         ("max_single_movie_share", w_maxshare.value, "le")):
        if col in S:
            v = S[col].fillna(0 if op == "ge" else 1)
            S = S[v >= thr] if op == "ge" else S[v <= thr]
    if "silhouette" in S:
        S = S[S.silhouette.isna() | (S.silhouette >= w_minsil.value)]
    if w_rank.value and not w_rank.value.startswith("("):
        rk = d["ranked"]
        keep = rk[(rk.ranking == w_rank.value) & (rk.contrast == w_con.value)]
        S = S.merge(keep[["model_id", "cluster", "pareto_front",
                          "within_front_rank"]],
                    on=["model_id", "cluster"], how="inner")
    return S

SHOW = ["model_id", "analysis", "cluster", "representation", "algorithm", "k",
        "silhouette", "p_A_well_mean", "p_B_well_mean", "diff_well_pp",
        "diff_trajectory_pp", "log2_prevalence_ratio_haldane",
        "frac_well_pairs_same_direction", "complete_well_separation",
        "diff_well_over_within_sd", "min_abs_delta_pp", "direction_agrees",
        "acquisition_matched_both_days", "acquisition_sensitivity_pp",
        "n_A", "n_B", "n_movies_present", "n_wells_present",
        "max_single_movie_share", "loo_sign_stable", "driven_by_one_movie",
        "technical_quality_flag", "pareto_front"]

def refresh(_=None):
    if _BUSY["on"]:            # selectors are mid-repopulation
        return
    out_tab.clear_output(wait=True)
    with out_tab:
        S = current()
        if S.empty:
            print("no candidate passes the current filters - lower a threshold")
            return
        by = w_sort.value
        if by in S.columns:
            S = S.sort_values(by, ascending=by in ("pareto_front",))
        cols = [c for c in SHOW if c in S.columns]
        display(Markdown(f"**{len(S)} candidates**  ·  contrast "
                         f"`{w_con.value}`  ·  regime `{w_reg.value}`  ·  "
                         f"A = first condition, B = second"))
        note = S.regime_note.iloc[0] if "regime_note" in S else ""
        if note:
            display(Markdown(f"*regime:* {note}"))
        display(S[cols].head(w_nrows.value).round(4))
        global LAST
        LAST = S

for w in (w_ana, w_con, w_reg, w_rank, w_rep, w_alg, w_mintraj, w_minmov,
          w_minwell, w_maxshare, w_minsil, w_nonoise, w_nrows, w_sort):
    w.observe(refresh, names="value")
w_ds.observe(on_ds, names="value")   # on_ds refreshes once it is done

on_ds();
display(W.VBox([W.HBox([w_ds, w_ana]), W.HBox([w_con, w_reg]),
                W.HBox([w_rank, w_sort]),
                W.HBox([w_rep, w_alg,
                        W.VBox([w_mintraj, w_minmov, w_minwell])]),
                W.HBox([w_maxshare, w_minsil]),
                W.HBox([w_nonoise, w_nrows])]))
display(out_tab)
refresh()
''')

md(r"""
## 3–4. Individual cluster report

Pick any `model_id` / `cluster` from the table above (or type one in) and the
cells below show its prevalence across wells and movies, its day contrast, its
physical and temporal profile and its technical characteristics together.
""")

code(r'''
# ---- 3. Cluster picker ----------------------------------------------------
w_model   = W.Combobox(description="model_id", options=[], ensure_option=False,
                       layout=W.Layout(width="540px"))
w_cluster = W.Dropdown(description="cluster", options=[], layout=W.Layout(width="220px"))
out_rep = W.Output()

def on_model(_=None):
    d = load(w_ds.value)
    sup = d["support"]
    s = sup[sup.model_id == w_model.value]
    _set(w_cluster, [str(c) for c in s.cluster.astype(str)])

def fill_models(_=None):
    try:
        opts = list(dict.fromkeys(LAST.model_id.tolist()))
    except Exception:
        opts = sorted(load(w_ds.value)["support"].model_id.unique())
    w_model.options = opts
    if w_model.value not in opts and opts:
        w_model.value = opts[0]
    on_model()

def cluster_report(_=None):
    out_rep.clear_output(wait=True)
    with out_rep:
        d = load(w_ds.value); mid, cl = w_model.value, str(w_cluster.value)
        sup = d["support"].query("model_id == @mid and cluster.astype('str') == @cl")
        prof = d["profiles"].query("model_id == @mid and cluster.astype('str') == @cl")
        C = d["contrasts"].query("model_id == @mid and cluster.astype('str') == @cl")
        display(Markdown(f"### `{mid}` — cluster `{cl}`"))
        if len(sup):
            display(Markdown("**Observational support**"))
            display(sup.T.rename(columns=lambda _c: "value"))
        if len(C):
            display(Markdown("**Biological contrasts** (all contrasts, "
                             "all regimes)"))
            cc = ["contrast", "regime", "p_A_well_mean", "p_B_well_mean",
                  "diff_well_pp", "diff_trajectory_pp",
                  "log2_prevalence_ratio_haldane",
                  "frac_well_pairs_same_direction", "complete_well_separation",
                  "n_A", "n_B", "n_movies_A", "n_movies_B",
                  "fully_confounded_with_setting", "group_support_ok"]
            display(C[[c for c in cc if c in C]].round(4)
                     .sort_values(["contrast", "regime"]))
        if len(prof):
            display(Markdown("**Physical / temporal / technical profile**"))
            p = prof.iloc[0]
            keys = [c for c in prof.columns if c.endswith("__median")]
            display(pd.DataFrame({"median": [p[k] for k in keys]},
                                 index=[k[:-8] for k in keys]).round(4))
            if p.get("technical_quality_flag"):
                display(Markdown(f"> ⚠ **{p['technical_quality_note']}**"))

w_ds.observe(lambda _c: fill_models(), names="value")
w_model.observe(lambda _c: on_model(), names="value")
for w in (w_model, w_cluster):
    w.observe(cluster_report, names="value")
b_fill = W.Button(description="use filtered models")
b_fill.on_click(lambda _b: fill_models())
fill_models()
display(W.HBox([w_model, w_cluster, b_fill])); display(out_rep); cluster_report()
''')

code(r'''
# ---- 4. Prevalence across wells and movies --------------------------------
def plot_cluster_prevalence(ds_name=None, model_id=None, cluster=None):
    ds_name = ds_name or w_ds.value
    model_id = model_id or w_model.value
    cluster = str(cluster or w_cluster.value)
    d = load(ds_name)
    PW = d["prevalence"]
    pw = PW.query("model_id == @model_id and grouping == 'well_id' "
                  "and cluster.astype('str') == @cluster")
    PM = d["prev_movie"]
    pm = PM.query("model_id == @model_id and cluster.astype('str') == @cluster") \
        if len(PM) else pd.DataFrame()
    mv = d["meta"].groupby("movie_id")[["well_id", "cell_condition",
                                        "replicate", "setting"]].first()
    wl = d["meta"].groupby("well_id")[["cell_condition", "replicate",
                                       "setting"]].first()
    if pw.empty:
        print("no well-level prevalence for this cluster"); return
    pw = pw.set_index("group").join(wl)
    pw = pw.sort_values(["cell_condition", "replicate"])
    conds = list(dict.fromkeys(pw.cell_condition))
    cmap = {c: plt.get_cmap("tab10")(i) for i, c in enumerate(conds)}
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.4),
                           gridspec_kw={"width_ratios": [1, 1.25]})
    ax[0].bar(range(len(pw)), pw.p_trajectory_weighted * 100,
              color=[cmap[c] for c in pw.cell_condition], edgecolor="white")
    ax[0].set_xticks(range(len(pw)))
    ax[0].set_xticklabels([f"{i} ({r})" for i, r in zip(pw.index, pw.replicate)],
                          rotation=75, fontsize=7)
    ax[0].set_ylabel("prevalence (%)")
    ax[0].set_title(f"{model_id} — cluster {cluster}: prevalence per well",
                    fontsize=9)
    h = [plt.Rectangle((0, 0), 1, 1, color=cmap[c]) for c in conds]
    ax[0].legend(h, [c.replace(" | ", "/") for c in conds], fontsize=6,
                 frameon=False)
    if len(pm):
        pm = pm.set_index("group").join(mv)
        data, labs, cols = [], [], []
        for c in conds:
            for rep in sorted(pm[pm.cell_condition == c].replicate.unique()):
                v = pm[(pm.cell_condition == c)
                       & (pm.replicate == rep)].p_trajectory_weighted * 100
                if len(v):
                    data.append(v.to_numpy()); labs.append(
                        f"{c.split(' | ')[2][:12]} {rep}"); cols.append(cmap[c])
        if data:
            bp = ax[1].boxplot(data, labels=labs, patch_artist=True, widths=.6)
            for patch, c in zip(bp["boxes"], cols):
                patch.set_facecolor(c); patch.set_alpha(.55)
            for i, v in enumerate(data):
                ax[1].scatter(np.full(len(v), i + 1)
                              + np.random.default_rng(0).uniform(-.12, .12, len(v)),
                              v, s=12, color="black", alpha=.55, zorder=3)
            plt.setp(ax[1].get_xticklabels(), rotation=60, fontsize=7)
    ax[1].set_ylabel("prevalence (%)")
    ax[1].set_title("movie-level distribution per condition and day", fontsize=9)
    fig.tight_layout(); plt.show()

plot_cluster_prevalence()
''')

code(r'''
# ---- 5. Signed biological contrasts across days ---------------------------
def plot_day_contrast(ds_name=None, model_id=None, contrast=None,
                      day_regime="common_setting"):
    ds_name = ds_name or w_ds.value
    model_id = model_id or w_model.value
    contrast = contrast or w_con.value
    d = load(ds_name); R = d["repro"]
    if R.empty:
        print("no day-reproducibility table"); return
    S = R[(R.model_id == model_id) & (R.contrast == contrast)]
    if "day_regime" in S and day_regime in set(S.day_regime):
        S = S[S.day_regime == day_regime]
    if S.empty:
        print(f"contrast not available on both days for this model "
              f"under regime '{day_regime}'"); return
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ok = S.direction_agrees
    ax.scatter(S.delta_D1_pp[ok], S.delta_D2_pp[ok], s=70, color="#1f6f8b",
               edgecolor="white", label="direction agrees", zorder=3)
    ax.scatter(S.delta_D1_pp[~ok], S.delta_D2_pp[~ok], s=70, color="#b03a2e",
               edgecolor="white", label="direction differs", zorder=3)
    for _, r in S.iterrows():
        ax.annotate(str(r.cluster), (r.delta_D1_pp, r.delta_D2_pp), fontsize=7,
                    xytext=(4, 3), textcoords="offset points")
    lim = max(1.0, np.nanmax(np.abs(np.r_[S.delta_D1_pp, S.delta_D2_pp])) * 1.2)
    ax.plot([-lim, lim], [-lim, lim], ls="--", color="#999", lw=1)
    ax.axhline(0, color="black", lw=.8); ax.axvline(0, color="black", lw=.8)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("Δ on D1 (percentage points, equal-well-weighted)")
    ax.set_ylabel("Δ on D2 (percentage points)")
    cos = S.contrast_vector_cosine.iloc[0]
    matched = bool(S.acquisition_matched_both_days.iloc[0])
    ax.set_title(f"{model_id}\n{contrast} — cosine {cos:.3f}"
                 f"{'' if matched else '  ⚠ acquisition NOT matched across days'}",
                 fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    if not matched:
        display(Markdown("> ⚠ The two days were recorded at different "
                         "acquisition settings for this contrast. A consistent "
                         "direction here is **not** evidence of acquisition "
                         "robustness."))
    if bool(S.cosine_unreliable_near_zero_vectors.iloc[0]):
        display(Markdown("> ⚠ At least one day's contrast vector is near zero; "
                         "the cosine similarity is unreliable."))
    fig.tight_layout(); plt.show()

plot_day_contrast()
''')

code(r'''
# ---- 6-8. Enrichment landscapes -------------------------------------------
def _scatter(S, x, y, xlabel, ylabel, title, logx=False, logy=False,
             size="min_cluster_n", colour="analysis"):
    S = S.dropna(subset=[x, y])
    if S.empty:
        print("nothing to plot"); return
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    groups = list(dict.fromkeys(S[colour])) if colour in S else ["all"]
    cmap = {g: plt.get_cmap("tab10")(i) for i, g in enumerate(groups)}
    for g in groups:
        sub = S if colour not in S else S[S[colour] == g]
        sz = (np.clip(pd.to_numeric(sub[size], errors="coerce").fillna(10), 5, 5000)
              ** 0.45 * 2.2) if size in sub else 40
        ax.scatter(sub[x], sub[y], s=sz, alpha=.6, label=str(g),
                   color=cmap[g], edgecolor="white", linewidth=.4)
    if logx: ax.set_xscale("log")
    if logy: ax.set_yscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9); ax.legend(frameon=False, fontsize=8)
    ax.axhline(0, color="black", lw=.7); ax.axvline(0, color="black", lw=.7)
    fig.tight_layout(); plt.show()

S = current()
_scatter(S, "diff_well_pp", "log2_prevalence_ratio_haldane",
         "absolute difference (percentage points, equal-well-weighted)",
         "log2 prevalence ratio (Haldane-corrected)",
         f"6. Absolute versus relative enrichment — {w_con.value} / {w_reg.value}")
_scatter(S, "pooled_within_condition_well_sd", "abs_diff_well_pp",
         "pooled within-condition well SD (proportion)",
         "|difference| (percentage points)",
         f"7. Enrichment versus within-condition variability — {w_con.value}")
_scatter(S, "acquisition_sensitivity_pp", "abs_diff_well_pp",
         "acquisition-associated prevalence change (pp, within-D1 Wuhan S33 vs S24)",
         "|biological difference| (percentage points)",
         f"8. Enrichment versus acquisition sensitivity — {w_con.value}")
display(Markdown("*The acquisition-sensitivity axis is exploratory: the "
                 "within-D1 Wuhan contrast is confounded with imaging order "
                 "(W2) and acquisition window (W1). Points far above the "
                 "diagonal have a biological difference larger than their "
                 "acquisition-associated change; that is a weak screen, not a "
                 "robustness proof.*"))
''')

code(r'''
# ---- 9. Physical and temporal profile of a cluster ------------------------
PHYS = ["D_effective_100ms", "alpha_nonnegative", "radius_gyration_um",
        "asymmetry_wagner", "displacement_autocorr_normalized",
        "trajectory_complexity_index"]
OCC  = ["time_frac_immobile", "time_frac_confined", "time_frac_free",
        "time_frac_directed"]
TEMP = ["switching_rate_per_s", "longest_run_fraction",
        "half_mobility_change_normalized", "n_transitions"]
TECH = ["duration_s", "n_spots", "gap_fraction", "max_consec_missing"]

def plot_profile(ds_name=None, model_id=None):
    ds_name = ds_name or w_ds.value
    model_id = model_id or w_model.value
    P = load(ds_name)["profiles"]
    P = P[P.model_id == model_id].set_index("cluster")
    if P.empty:
        print("no profile"); return
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    for ax, (block, title, logy) in zip(axes, [
            (PHYS, "physical", True), (OCC, "state occupancy", False),
            (TEMP, "temporal", False), (TECH, "technical / observation", True)]):
        cols = [f"{c}__median" for c in block if f"{c}__median" in P.columns]
        if not cols: ax.axis("off"); continue
        M = P[cols]; M.columns = [c[:-8] for c in cols]
        for cl in M.index:
            ax.plot(range(len(M.columns)), M.loc[cl].to_numpy(), "o-",
                    label=str(cl), lw=1.4, ms=4)
        ax.set_xticks(range(len(M.columns)))
        ax.set_xticklabels(M.columns, rotation=70, fontsize=6.5)
        if logy: ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_title(title, fontsize=9)
    axes[0].legend(fontsize=6, frameon=False, ncol=2, title="cluster")
    fig.suptitle(f"{model_id} — cluster medians", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, .93]); plt.show()
    flagged = P[P.technical_quality_flag.fillna(False)]
    if len(flagged):
        display(Markdown("> ⚠ technically flagged clusters (short and/or "
                         f"gappy members): **{list(flagged.index)}**"))

plot_profile()
''')

code(r'''
# ---- 10. Representative trajectories (ON DEMAND - reads spot tables) -------
from phen import profiles as PR

def show_representatives(ds_name=None, model_id=None, cluster=None, n=9):
    """Typical members spanning the whole distance-to-centroid distribution,
    not the most central (or most attractive) ones."""
    ds_name = ds_name or w_ds.value
    model_id = model_id or w_model.value
    cluster = str(cluster or w_cluster.value)
    base = AVAILABLE[ds_name]
    lab = labels_of(ds_name, model_id)
    rep = model_id.split("__")[1] if model_id.startswith("ms__") else model_id.split("__")[0]
    tag = rep.replace("+", "")
    sp = (base / "multistate" / f"scores_{tag}.parquet") if model_id.startswith("ms__") \
        else (base / "pca" / f"scores_{tag}.parquet")
    if not sp.exists():
        print("PCA scores not found for", tag); return
    scores = pd.read_parquet(sp)
    sel = PR.representative_members(lab, scores, cluster, n=n)
    if sel.empty:
        print("no members"); return
    meta = load(ds_name)["meta"]
    S = PR.trajectory_coordinates(sel.index, PROJECT / "cleaned_data" / "spots", meta)
    if S.empty:
        print("spot tables not found"); return
    segs = pd.read_parquet(PROJECT / "cleaned_data" / "datasets" / "all"
                           / "segments.parquet",
                           columns=["track_id", "start_idx", "end_idx", "class_final"])
    segs = segs[segs.track_id.isin(sel.index)]
    colour = {"immobile": "#4c72b0", "confined": "#dd8452",
              "free": "#55a868", "directed": "#c44e52"}
    ncol = 3; nrow = int(np.ceil(len(sel) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 3.2 * nrow),
                             squeeze=False)
    for ax in axes.ravel(): ax.axis("off")
    for ax, tid in zip(axes.ravel(), sel.index):
        ax.axis("on")
        t = S[S.track_id == tid].sort_values("frame")
        x = t.x.to_numpy() - t.x.mean(); y = t.y.to_numpy() - t.y.mean()
        ax.plot(x, y, color="#bbb", lw=.8, zorder=1)
        for _, sg in segs[segs.track_id == tid].iterrows():
            a, b = int(sg.start_idx) - 1, int(sg.end_idx)
            ax.plot(x[a:b], y[a:b], lw=1.8, color=colour.get(sg.class_final, "#000"),
                    zorder=2)
        ax.scatter([x[0]], [y[0]], s=26, color="black", zorder=3)
        ax.set_aspect("equal")
        ax.set_title(f"{tid}\npct {sel.distance_percentile[tid]:.0f}", fontsize=6)
        ax.set_xticks([]); ax.set_yticks([])
    h = [plt.Line2D([], [], color=c, lw=2.5) for c in colour.values()]
    fig.legend(h, list(colour), ncol=4, fontsize=8, frameon=False,
               loc="lower center")
    fig.suptitle(f"{model_id} — cluster {cluster}: representative members "
                 f"(black dot = first detection)", fontsize=10)
    fig.tight_layout(rect=[0, .05, 1, .94]); plt.show()

# call explicitly - this is the only cell that opens spot tables
# show_representatives()
print("call show_representatives() to read spot tables and draw trajectories")
''')

code(r'''
# ---- 11. Membership overlap between manually selected candidates ----------
from phen import overlap as OV
from phen.profiles import PHYSICAL, STATE_OCC, TEMPORAL

def compare_candidates(pairs, ds_name=None):
    """pairs: list of (model_id, cluster). Compared on shared trajectory ids."""
    ds_name = ds_name or w_ds.value
    sl = pd.DataFrame(pairs, columns=["model_id", "cluster"])
    prof = load(ds_name)["profiles"].copy()
    prof["cluster"] = prof.cluster.astype(str)
    cols = [f"{c}__median" for c in PHYSICAL + STATE_OCC + TEMPORAL]
    R = OV.compare_shortlist(sl, lambda m: labels_of(ds_name, m), prof, cols)
    return R.round(4)

def compare_across_populations(model_a, cluster_a, model_b, cluster_b,
                               ds_a="full_dataset", ds_b="S24_Calu3"):
    """Compare a full-dataset cluster with an S24 cluster on shared ids only."""
    la, lb = labels_of(ds_a, model_a), labels_of(ds_b, model_b)
    r = OV.compare_pair(la, cluster_a, lb, cluster_b)
    r.update({"model_a": model_a, "cluster_a": cluster_a, "population_a": ds_a,
              "model_b": model_b, "cluster_b": cluster_b, "population_b": ds_b})
    return pd.Series(r)

print("compare_candidates([('F2__kmeans__k4','0'), ('F1+F2__kmeans__k4','2')])")
print("compare_across_populations('F2__kmeans__k4','0','F2__kmeans__k4','0')")
''')

md(r"""
## 12. Caveats

* **Cluster labels are arbitrary.** Cluster 3 of one model has nothing to do
  with cluster 3 of another. Compare profiles and membership overlap, never
  label numbers.
* **Two experimental days.** Direction agreement across D1 and D2 is the
  strongest reproducibility evidence available and it is still only n = 2.
* **Acquisition matching matters.** A contrast flagged
  `acquisition_matched_both_days = False` compares two days recorded at
  different settings. Consistency there is not acquisition robustness. In the
  full dataset the Wuhan-vs-Omicron contrast is in exactly that position:
  Omicron D2 is S20-only while Wuhan D2 is S24-only.
* **Inoculum volume is a recorded volume, not a measured viral concentration.**
  Volume is carried as metadata only; the dedicated investigation did not
  establish a systematic inoculum effect, and the apparent one was confounded
  with day.
* **Selection bias.** Hundreds of models and thousands of clusters are being
  searched. Some strong-looking contrasts are artefacts of that search. Formal
  confirmatory testing is deliberately not done here.
* **A technically flagged phenotype is not disqualified, but it is not clean
  either.** If a cluster's members are mostly short or gappy, its biological
  enrichment and its technical profile must be read together.
* **Motion fingerprints cannot establish a molecular mechanism.** Nothing here
  demonstrates attachment, internalisation or entry.
""")

NB = {"cells": CELLS,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11.7"}},
      "nbformat": 4, "nbformat_minor": 5}

dests = []
for name, base in DATASETS.items():
    if not (base / "phenotype_discovery").exists():
        continue
    p = base / "phenotype_discovery" / "phenotype_discovery_explorer.ipynb"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(NB, indent=1), encoding="utf-8")
    dests.append(p)
also = Path(__file__).resolve().parents[1] / "notebooks"
also.mkdir(exist_ok=True)
(also / "phenotype_discovery_explorer.ipynb").write_text(
    json.dumps(NB, indent=1), encoding="utf-8")
dests.append(also / "phenotype_discovery_explorer.ipynb")
for p in dests:
    print(f"wrote {p} ({len(CELLS)} cells)")
