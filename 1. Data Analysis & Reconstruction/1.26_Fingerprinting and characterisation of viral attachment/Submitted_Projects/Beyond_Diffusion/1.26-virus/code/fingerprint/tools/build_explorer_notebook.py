"""Generate the results-explorer notebook.

The notebook reads saved results only.  It never fits a model, never computes
a silhouette and never touches the spot tables.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfpfull.config import OUT, ensure_out

ensure_out()

CELLS = []


def md(src):
    # population-dependent placeholders, filled from the globals below
    for key in ("TITLE", "DESC", "EXTRA"):
        src = src.replace(f"__{key}__", globals().get(f"_{key}", ""))
    CELLS.append({"cell_type": "markdown", "metadata": {},
                  "source": src.strip("\n").splitlines(keepends=True)})


def code(src):
    CELLS.append({"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [],
                  "source": src.strip("\n").splitlines(keepends=True)})


import pandas as _pd
_M = _pd.read_parquet(OUT / "features" / "trajectory_metadata.parquet")
_IS_S24 = "S24" in OUT.name
_TITLE = ("S24 homogeneous-acquisition results explorer" if _IS_S24
          else "full-dataset results explorer")
_DESC = (f"**{'S24 Calu-3 homogeneous-acquisition' if _IS_S24 else 'full-dataset'}"
         f" primary-fingerprint analysis** ({len(_M):,} trajectories, "
         f"{_M.well_id.nunique()} wells, {_M.experiment.nunique()} imaging "
         f"sessions, {_M.movie_id.nunique()} movies)")
_EXTRA = ("""
**This population is restricted to one acquisition setting** (nominal frame
interval ~23.9 ms). The associated field-of-view extent (~141.7 um) is
*inferred* from the spread of detections, not independently verified. S20 and
S33 took no part in fitting the preprocessing, scaling, PCA or clustering.

Two comparisons are **structurally unavailable** here and are reported as
missing rather than as zero: Omicron D1-vs-D2 repeatability (Omicron has no
S24 movie on D2) and any cell-line contrast (S24 is Calu-3 only). NL63-active
D1-vs-D2 has limited support: the D2 side is 3 movies in a single well.
""" if _IS_S24 else "")

md(r"""
# Viral fingerprint — __TITLE__

Interactive review of the __DESC__.
__EXTRA__

This notebook **reads saved results only**. It never fits a clustering model,
never recomputes a silhouette and never opens a spot table. Everything you see
was written by stages 1–6 and is on disk.

**Cluster labels are arbitrary.** Cluster 0 of one model has no relationship to
cluster 0 of another. When comparing models, compare *profiles* and *membership
overlap*, not label numbers.

## Contents

1. Setup
2. Model picker (global / multi-state, algorithm, representation, k)
3. Mathematical metrics and cluster sizes
4. Biological prevalence — by condition and by individual well
5. Calu-3 D1 vs D2
6. Within- vs between-condition distances
7. Physical feature profiles
8. State occupancy and temporal characterisation
9. Technical and observation-history characteristics
10. Side-by-side comparison across several k
11. Design reference and caveats
""")

code(r'''
from pathlib import Path
import warnings, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown, HTML
import ipywidgets as W

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 200)
pd.set_option("display.width", 220)

OUT = Path(r"__OUT__")
assert OUT.exists(), OUT

# f7_summary writes a *_refreshed.csv sibling if the main table happens to be
# open in a spreadsheet application; take whichever copy is newer.
_cands = [p for p in [OUT / "clustering" / "ALL_MODELS_comparison.csv",
                      OUT / "clustering" / "ALL_MODELS_comparison_refreshed.csv"]
          if p.exists()]
_table = max(_cands, key=lambda p: p.stat().st_mtime)
ALL  = pd.read_csv(_table)
print(f"model table: {_table.name}")
META = pd.read_parquet(OUT / "features" / "trajectory_metadata.parquet")
QC   = pd.read_parquet(OUT / "features" / "feature_QC.parquet")
SUP  = pd.read_parquet(OUT / "features" / "temporal_supplementary.parquet")
X    = pd.concat([pd.read_parquet(OUT / "features" / (b + "_primary.parquet"))
                  for b in ("F1", "F2", "F3")], axis=1)
DESIGN = pd.read_csv(OUT / "biological" / "well_design.csv", index_col=0)

print(f"{len(ALL)} configurations on file "
      f"({(ALL.analysis=='global').sum()} global, "
      f"{(ALL.analysis=='multi_state').sum()} multi-state)")
print(f"{len(META):,} trajectories | {META.well_id.nunique()} wells | "
      f"{META.session.nunique()} sessions | "
      f"{META.is_multistate.sum():,} multi-state "
      f"({100*META.is_multistate.mean():.2f}%)")
'''.replace("__OUT__", str(OUT)))

code(r"""
CONDITION_ORDER = [
    "Calu-3 | SARS-CoV-2 | Wuhan (ancestral) | na",
    "Calu-3 | SARS-CoV-2 | Omicron BA.1 | na",
    "Calu-3 | NL63 | NL63 | active",
    "Calu-3 | NL63 | NL63 | inactive",
    "LLC | SARS-CoV-2 | Wuhan (ancestral) | na",
    "LLC | NL63 | NL63 | active",
    "LLC | NL63 | NL63 | inactive",
]
SHORT = {c: s for c, s in zip(CONDITION_ORDER, [
    "Calu3 Wuhan", "Calu3 Omicron", "Calu3 NL63 act", "Calu3 NL63 inact",
    "LLC Wuhan", "LLC NL63 act", "LLC NL63 inact"])}

def order_conditions(vals):
    known = [c for c in CONDITION_ORDER if c in set(vals)]
    return known + sorted(set(vals) - set(known))

def well_order(wells):
    d = DESIGN.reindex(wells).assign(w=[str(x) for x in wells])
    return list(d.sort_values(["cell_line", "replicate", "w"]).index)

def labels_of(model_id):
    # Saved cluster assignments for one model; HDBSCAN noise stays as -1 here
    # and is converted to the string 'noise' by as_category().
    row = ALL[ALL.model_id == model_id].iloc[0]
    p = OUT / row.tab_labels
    s = pd.read_parquet(p)["cluster"]
    return s

def as_category(lab):
    return lab.astype(object).where(lab != -1, "noise").astype(str)

def meta_for(model_id):
    row = ALL[ALL.model_id == model_id].iloc[0]
    lab = labels_of(model_id)
    return META.loc[lab.index], lab, row

def show_png(relpath, width=1000):
    # a missing path arrives from the CSV as NaN, which is truthy and is not a
    # string, so it must be rejected before being joined to OUT
    if relpath is None or not isinstance(relpath, str) or not relpath.strip():
        display(Markdown(f"*no figure recorded for this model*"))
        return
    p = OUT / relpath
    if p.exists():
        display(Image(filename=str(p), width=width))
    else:
        display(Markdown(f"*figure not on disk: `{relpath}`*"))
""")

md(r"""
## 2. Model picker

Choose the analysis, algorithm, representation and k. Nothing is recomputed —
the widget only looks up saved rows.
""")

code(r"""
w_analysis = W.Dropdown(options=sorted(ALL.analysis.unique()),
                        value="global", description="analysis:")
w_algo = W.Dropdown(description="algorithm:")
w_rep  = W.Dropdown(description="fingerprint:")
w_cfg  = W.Dropdown(description="k / config:")
out_pick = W.Output()

def _subset():
    d = ALL[ALL.analysis == w_analysis.value]
    if w_algo.value:  d = d[d.algorithm == w_algo.value]
    if w_rep.value:   d = d[d.representation == w_rep.value]
    return d

def _cfg_label(r):
    if r.algorithm == "hdbscan":
        return (f"mcs={int(r.param_min_cluster_size)} ms={int(r.param_min_samples)} "
                f"-> {int(r.n_clusters)} clusters")
    return f"k={int(r.k)}"

def _set_options(widget, options, prefer=None):
    # A Dropdown created without options keeps value=None even after options
    # are assigned, so the value has to be set explicitly. Keep the current
    # selection when it survives the new option list.
    values = [o[1] if isinstance(o, tuple) else o for o in options]
    widget.options = options
    if not values:
        widget.value = None
        return
    if widget.value in values:
        return
    widget.value = prefer if prefer in values else values[0]

def _refresh_algo(*_):
    d = ALL[ALL.analysis == w_analysis.value]
    _set_options(w_algo, sorted(d.algorithm.unique()), prefer="kmeans")
    _refresh_rep()

def _refresh_rep(*_):
    d = ALL[(ALL.analysis == w_analysis.value) & (ALL.algorithm == w_algo.value)]
    order = ["F1","F2","F3","F1+F2","F1+F3","F2+F3","F1+F2+F3","T","T+F2"]
    reps = [c for c in order if c in set(d.representation)]
    _set_options(w_rep, reps + sorted(set(d.representation) - set(reps)),
                 prefer="F2")
    _refresh_cfg()

def _refresh_cfg(*_):
    d = _subset()
    if not len(d):
        _set_options(w_cfg, []); return
    d = d.sort_values(["k", "param_min_cluster_size"], na_position="last")
    _set_options(w_cfg, [(_cfg_label(r), r.model_id) for r in d.itertuples()])

w_analysis.observe(_refresh_algo, "value")
w_algo.observe(_refresh_rep, "value")
w_rep.observe(_refresh_cfg, "value")
_refresh_algo()

display(W.HBox([w_analysis, w_algo]), W.HBox([w_rep, w_cfg]))
display(Markdown("**Selected model is `w_cfg.value`.** "
                 "Re-run the cells below after changing the selection."))
""")

md(r"""
## 3. Mathematical metrics and cluster sizes
""")

code(r"""
def show_metrics(model_id=None):
    model_id = model_id or w_cfg.value
    r = ALL[ALL.model_id == model_id].iloc[0]
    display(Markdown(f"### `{model_id}`"))
    maths = ["representation","algorithm","k","n_clusters","n_points","n_assigned",
             "n_components","silhouette","silhouette_method","silhouette_reliable",
             "silhouette_population_weighted","silhouette_equal_cluster_weighted",
             "calinski_harabasz","davies_bouldin","bic","aic","converged",
             "min_cluster_size","max_cluster_size","min_cluster_prevalence",
             "noise_fraction","screening_status","screening_reason"]
    t = r[[c for c in maths if c in r.index]].to_frame("value")
    display(t)
    lab = labels_of(model_id)
    cat = as_category(lab)
    sz = cat.value_counts().rename("n").to_frame()
    sz["%"] = (100 * sz.n / sz.n.sum()).round(2)
    display(Markdown("**Cluster sizes**")); display(sz)
    show_png(r.fig_sizes, 620)

show_metrics()
""")

md(r"""
## 4. Biological prevalence

Two things are shown and must not be confused:

* **equal-well-weighted** condition means — the well is the replicate unit;
* **pooled trajectory-weighted** proportions — reported for contrast only.

With 23 wells across 3 sessions, a difference that is not consistent across
wells is not evidence.
""")

code(r"""
def prevalence_tables(model_id=None):
    model_id = model_id or w_cfg.value
    mr, lab, r = meta_for(model_id)
    cat = as_category(lab)

    pooled = pd.crosstab(mr["cell_condition"], cat, normalize="index")
    pooled = pooled.reindex(order_conditions(pooled.index))
    pooled.index = [SHORT.get(i, i) for i in pooled.index]

    Wv = pd.read_csv(OUT / r.tab_well_vectors, index_col=0)
    cond = DESIGN.reindex(Wv.index)["cell_condition"]
    eq = Wv.groupby(cond).mean()
    sd = Wv.groupby(cond).std(ddof=1)
    eq = eq.reindex(order_conditions(eq.index)); sd = sd.reindex(eq.index)
    eq.index = [SHORT.get(i, i) for i in eq.index]; sd.index = eq.index

    display(Markdown("**Equal-well-weighted mean prevalence by condition**"))
    display(eq.round(4))
    display(Markdown("**Between-well SD within condition** "
                     "(compare with the differences above — if the SD is of the "
                     "same size, the difference is not reproducible)"))
    display(sd.round(4))
    display(Markdown("**Pooled, trajectory-weighted (for contrast only)**"))
    display(pooled.round(4))
    display(Markdown("**Per-well prevalence vectors**"))
    display(Wv.reindex(well_order(list(Wv.index))).round(4))
    return eq, sd, Wv

_ = prevalence_tables()
""")

code(r"""
def prevalence_figures(model_id=None):
    model_id = model_id or w_cfg.value
    r = ALL[ALL.model_id == model_id].iloc[0]
    for f in ("fig_by_condition", "fig_by_well", "fig_heatmap"):
        show_png(r[f])

prevalence_figures()
""")

md(r"""
## 5. Calu-3 D1 versus D2

D1 (`240305_Calu3_D1`) and D2 (`240313_Calu3_D2`) are intended biological
repetitions of the same four conditions. Their agreement is the key
reproducibility question.

**Caveat carried from the design:** frame interval is partly confounded with
session. Calu-3 Wuhan was imaged at 33.1 ms in D1 and 23.9 ms in D2, and NL63
active / Omicron at 23.9 ms in D1 and 20.0 ms in D2. A D1/D2 difference is
therefore not purely a biological repetition effect.
""")

code(r"""
def d1_d2(model_id=None):
    model_id = model_id or w_cfg.value
    r = ALL[ALL.model_id == model_id].iloc[0]
    p = OUT / r.tab_d1_d2 if r.tab_d1_d2 else None
    if p and p.exists():
        t = pd.read_csv(p)
        display(Markdown("**Jensen–Shannon distance between D1 and D2 "
                         "(0 = identical, 1 = disjoint)**"))
        display(t.round(4))
    cols = ["mean_A_within_cond_within_session","mean_B_within_cond_between_session",
            "mean_C_between_cond_within_session","mean_D_between_cond_between_session",
            "R_within_session","R_overall","d1d2_mean_centroid_distance"]
    display(Markdown("**Repeatability summary for this model**"))
    display(r[[c for c in cols if c in r.index]].to_frame("value"))
    show_png(r.fig_d1_d2)

d1_d2()
""")

md(r"""
## 6. Within- versus between-condition distances

* **A** within condition, within session — experimental repeatability
* **B** within condition, between session — the day effect (D1 vs D2)
* **C** between condition, within session — biological separation, day-controlled
* **D** between condition, between session — separation confounded by day

`R_within_session = C / A` is the informative ratio. R > 1 means biological
separation exceeds experimental variability **on average**; it is descriptive
and is not a significance test.
""")

code(r"""
def distances(model_id=None):
    model_id = model_id or w_cfg.value
    r = ALL[ALL.model_id == model_id].iloc[0]
    show_png(r.fig_distances, 780)
    f = OUT / "biological" / "well_distances.csv"
    if f.exists():
        d = pd.read_csv(f)
        d = d[d.model_id == model_id]
        if len(d):
            display(d.groupby("comparison").distance
                     .agg(["count","mean","median","std","min","max"]).round(4))

distances()
""")

md(r"""
## 7. Physical feature profiles

All six primary F1 descriptors are shown in original physical units, whether or
not they were inputs to this particular clustering.
""")

code(r"""
PHYS = ["D_effective_100ms","alpha_nonnegative","radius_gyration_um",
        "asymmetry_wagner","displacement_autocorr_normalized",
        "trajectory_complexity_index"]

def physical(model_id=None):
    model_id = model_id or w_cfg.value
    mr, lab, r = meta_for(model_id)
    cat = as_category(lab)
    g = X.loc[lab.index, PHYS].groupby(cat)
    t = pd.concat({"median": g.median(), "mean": g.mean(),
                   "q25": g.quantile(.25), "q75": g.quantile(.75),
                   "n": g.count()}, axis=1)
    display(Markdown("**Cluster profiles in original units**"))
    display(t.round(4))
    show_png(r.fig_physical)

physical()
""")

md(r"""
## 8. State occupancy and temporal characterisation

Distinguishes clusters defined by **state composition** from clusters defined
by **temporal behaviour** — two trajectories can occupy the same states with
the same occupancies and still differ in ordering.
""")

code(r"""
def temporal(model_id=None):
    model_id = model_id or w_cfg.value
    mr, lab, r = meta_for(model_id)
    cat = as_category(lab)
    occ = [f"time_frac_{s}" for s in ("immobile","confined","free","directed")]
    tcols = [c for c in ("n_transitions","n_state_runs","n_distinct_states",
                         "switching_rate_per_s","longest_run_fraction",
                         "rate_toward_immobile_per_s","rate_away_immobile_per_s",
                         "rate_immediate_reversals_per_s","transition_entropy",
                         "C100") if c in SUP.columns]
    t = pd.concat([
        X.loc[lab.index, occ].groupby(cat).mean().add_prefix("mean_"),
        SUP.loc[lab.index, tcols].groupby(cat).median().add_prefix("median_"),
        (100 * mr["is_multistate"].groupby(cat).mean()).rename("pct_multistate"),
        mr["dominant_state"].groupby(cat).agg(lambda s: s.mode().iat[0]).rename("modal_dominant"),
        mr["occupied_state_set"].groupby(cat).agg(lambda s: s.mode().iat[0]).rename("modal_state_set"),
        SUP.loc[lab.index,"state_sequence"].groupby(cat).agg(lambda s: s.mode().iat[0]).rename("modal_sequence"),
    ], axis=1)
    display(t.round(3))
    display(Markdown("**Most common merged state sequences per cluster** "
                     "(I immobile, C confined, F free, D directed)"))
    seq = (SUP.loc[lab.index,"state_sequence"].groupby(cat)
             .apply(lambda s: ", ".join(f"{a} ({b/len(s):.0%})"
                                        for a,b in s.value_counts().head(4).items())))
    display(seq.to_frame("top sequences"))
    show_png(r.fig_states, 520)
    show_png(r.fig_single_multi, 560)

temporal()
""")

md(r"""
## 9. Technical and observation-history characteristics

Four categories are kept apart, because they do **not** carry the same
interpretation:

| category | examples | if it differs across clusters |
|---|---|---|
| acquisition parameter | `frame_interval_s` | genuinely technical |
| tracking quality | `gap_fraction`, `n_gap_events` | largely technical |
| **observation history** | `duration_s`, `n_spots` | **mixed** — partly a consequence of the behaviour |
| **motion-derived diagnostic** | `msd_logfit_r2` | **not technical** — a property of the motion regime |

A duration difference between clusters is *not* by itself evidence of an
artefact.
""")

code(r"""
TECH = {"acquisition": ["frame_interval_s"],
        "tracking_quality": ["gap_fraction","n_gap_events","max_consec_missing",
                             "bad_window_fraction"],
        "observation_history": ["duration_s","n_spots","n_lag1_pairs","n_valid_triplets"],
        "motion_derived": ["msd_logfit_r2"],
        "localisation_quality": [c for c in QC.columns if c.startswith("spot_")]}

def technical(model_id=None):
    model_id = model_id or w_cfg.value
    mr, lab, r = meta_for(model_id)
    cat = as_category(lab)
    rows = []
    for kind, cols in TECH.items():
        for c in cols:
            if c not in QC.columns: continue
            m = QC.loc[lab.index, c].groupby(cat).median()
            m.name = f"{kind} | {c}"
            rows.append(m)
    display(pd.concat(rows, axis=1).T.round(4))
    f = OUT / "interpretation" / "technical_associations.csv"
    if f.exists():
        t = pd.read_csv(f); t = t[t.model_id == model_id]
        if len(t):
            display(Markdown("**Kruskal epsilon-squared** (effect size of cluster "
                             "membership on each technical variable)"))
            display(t.sort_values("epsilon_squared", ascending=False)
                     [["category","variable","epsilon_squared"]].round(4)
                     .to_string(index=False))

technical()
""")

md(r"""
## 10. Side-by-side comparison across several k

Remember that cluster numbering is arbitrary: cluster 2 at k=4 is unrelated to
cluster 2 at k=6. Compare the *shape* of the condition profile, not labels.
""")

code(r"""
def compare_k(analysis=None, algorithm=None, representation=None, ks=(2,3,4,5,6)):
    analysis = analysis or w_analysis.value
    algorithm = algorithm or w_algo.value
    representation = representation or w_rep.value
    d = ALL[(ALL.analysis==analysis) & (ALL.algorithm==algorithm)
            & (ALL.representation==representation) & (ALL.k.isin(ks))]
    d = d.sort_values("k")
    if not len(d):
        print("no models match"); return
    cols = ["k","n_clusters","silhouette","davies_bouldin","min_cluster_prevalence",
            "mean_A_within_cond_within_session","mean_B_within_cond_between_session",
            "mean_C_between_cond_within_session","R_within_session",
            "d1d2_mean_centroid_distance","ari_occupied_state_set","screening_status"]
    display(Markdown(f"### {representation} / {algorithm} / {analysis}"))
    display(d[[c for c in cols if c in d.columns]].round(3).to_string(index=False))

    n = len(d)
    fig, axes = plt.subplots(1, n, figsize=(3.3*n, 4.2), squeeze=False, sharey=True)
    for ax, r in zip(axes[0], d.itertuples()):
        lab = labels_of(r.model_id)
        mr = META.loc[lab.index]
        C = pd.crosstab(mr["cell_condition"], as_category(lab), normalize="index")
        C = C.reindex(order_conditions(C.index))
        bottom = np.zeros(len(C))
        for j, cl in enumerate(C.columns):
            ax.barh(range(len(C)), C[cl].values, left=bottom,
                    color=plt.cm.tab20(j % 20), height=.8)
            bottom += C[cl].values
        ax.set_yticks(range(len(C)))
        ax.set_yticklabels([SHORT.get(i,i) for i in C.index], fontsize=7)
        ax.set_title(f"k={int(r.k)}  sil={r.silhouette:.2f}", fontsize=9)
        ax.set_xlim(0,1)
    fig.suptitle(f"{representation} | {algorithm} | cluster prevalence by condition",
                 fontsize=11)
    fig.tight_layout(rect=[0,0,1,.93]); plt.show()

compare_k()
""")

code(r"""
# Summary heatmaps across all k and all representations
for f in sorted((OUT/"figures"/"clustering").glob("SUMMARY_heatmap_*.png")):
    display(Markdown(f"### {f.stem}"))
    display(Image(filename=str(f), width=1400))
""")

md(r"""
## 11. Design reference and caveats

### Experimental design actually present
""")

code(r"""
d = (META.groupby(["cell_line","replicate","session","well_id","virus","variant",
                   "virus_state"])
       .agg(n_tracks=("movie_id","size"), n_movies=("movie_id","nunique"),
            frame_interval_ms=("frame_interval_ms", lambda s: "/".join(
                sorted({f"{v:g}" for v in s}))),
            pct_multistate=("is_multistate", lambda s: round(100*s.mean(),2)))
       .reset_index())
display(d)
CAVEATS = [
 "**Caveats to keep in view**",
 "",
 "* **Cell line is confounded with session.** LLC-MK2 appears only in "
 "`240228_LLC_D1`. A Calu-3/LLC difference cannot be attributed to the cell line.",
 "* **Omicron exists only on Calu-3.** There is no LLC Omicron arm.",
 "* **Frame interval is partly confounded with condition and session** - see the "
 "column above. Calu-3 Wuhan is 33.1 ms in D1 but 23.9 ms in D2.",
 "* **The well is the replicate.** 23 wells, 3 sessions. More trajectories do not "
 "add biological replication.",
 "* **`half_mobility_change_normalized`** (a primary F3 descriptor) had the weakest "
 "perturbation reliability in the pilot (RMSE/IQR 0.881).",
 "* **Successful clustering establishes nothing about attachment, internalisation "
 "or infection**, and particle disappearance is not evidence of entry.",
]
display(Markdown("\n".join(CAVEATS)))
""")

NB = {"cells": CELLS,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11.7"}},
      "nbformat": 4, "nbformat_minor": 5}

# the notebook is population-agnostic; name it after the output directory so
# the full-dataset and S24 explorers never overwrite one another
_tag = "full" if "full_primary" in OUT.name else OUT.name.replace(
    "feature_clustering_", "").replace("_primary_v1", "")
dest = OUT / "reports" / f"viral_fingerprint_{_tag}_results_explorer.ipynb"
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(NB, indent=1), encoding="utf-8")
print(f"wrote {dest} ({len(CELLS)} cells)")

also = Path(__file__).resolve().parents[1] / "notebooks"
also.mkdir(exist_ok=True)
(also / dest.name).write_text(json.dumps(NB, indent=1), encoding="utf-8")
print(f"wrote {also / dest.name}")
