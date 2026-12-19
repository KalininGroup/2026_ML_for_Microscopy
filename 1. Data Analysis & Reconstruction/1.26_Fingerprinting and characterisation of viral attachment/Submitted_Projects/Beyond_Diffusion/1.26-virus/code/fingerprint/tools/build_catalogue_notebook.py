"""Build the supplementary phenotype-catalogue exploration notebook.

The notebook OPENS with the automatically selected catalogue already
displayed: no model, virus pair or cluster has to be chosen before anything
is visible.  The selectors below it are for going further, not for getting
started.
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT = Path(r"C:\PROJECT_ROOT")
OUT = PROJECT / "cleaned_data" / "automatic_motion_phenotype_discovery_v1"
DEST = [OUT / "phenotype_catalogue_explorer.ipynb",
        PROJECT / "fingerprint" / "notebooks" / "phenotype_catalogue_explorer.ipynb"]

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": src.strip("\n").splitlines(keepends=True)})


def code(src):
    src = src.strip("\n").replace("__OUT__", str(OUT).replace("\\", "\\\\"))
    src = src.replace("__PROJECT__", str(PROJECT).replace("\\", "\\\\"))
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": src.splitlines(keepends=True)})


md(r"""
# Automatic motion phenotype catalogue â€” explorer

This notebook is the **supplementary** tool. The primary output is
`reports/automatic_phenotype_catalogue.md`, which is readable without running
anything.

It opens with the catalogue already displayed. Nothing here refits a model,
recomputes a PCA or re-extracts a descriptor; every table is read from disk.

Prevalence is equal-well weighted unless stated otherwise. Trajectories from
one well are not independent biological replicates.
""")

code(r"""
# ---- 1. Setup and load the catalogue ---------------------------------------
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib, matplotlib.pyplot as plt
import ipywidgets as W
from IPython.display import display, Markdown, Image
warnings.filterwarnings("ignore")
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 200)
plt.rcParams.update({"figure.dpi": 110, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})

OUT = Path(r"__OUT__")
sys.path.insert(0, str(Path(r"__PROJECT__") / "fingerprint"))
T = OUT / "tables"

CAT   = pd.read_csv(T / "phenotype_catalogue.csv", low_memory=False)
MEMB  = pd.read_csv(T / "phenotype_family_membership.csv", low_memory=False)
PREV  = pd.read_csv(T / "catalogue_condition_prevalence.csv", low_memory=False)
WELL  = pd.read_parquet(T / "cluster_prevalence_by_well.parquet")
MOV   = pd.read_parquet(T / "cluster_prevalence_by_movie_primary.parquet")
MET   = pd.read_parquet(T / "cluster_multicondition_metrics.parquet")
PROF  = pd.read_parquet(T / "cluster_motion_profiles_primary.parquet")
OVR   = pd.read_parquet(T / "one_versus_rest_by_condition.parquet")
MS    = pd.read_csv(T / "model_shortlist.csv")
MR    = pd.read_csv(T / "model_rankings.csv")
SENS  = pd.read_csv(T / "family_threshold_sensitivity.csv")
DESIGN= pd.read_csv(T / "population_design.csv")
SHORT = pd.read_csv(T / "candidate_shortlist.csv", low_memory=False)
REPRO = pd.read_csv(T / "pattern_reproducibility.csv", low_memory=False)
for d in (CAT, MEMB, PREV, MET, PROF, SHORT, REPRO, WELL, MOV, OVR):
    if "cluster" in d.columns:
        d["cluster"] = d.cluster.astype(str)

KEY = ["family", "model_id", "analysis", "cluster"]
PRIMARY = "P1_Calu3_D1_S24"
COND_COLS = [c for c in CAT.columns if c.startswith("prevalence_")
             and c not in ("prevalence_population", "prevalence_range_pp",
                           "prevalence_max", "prevalence_min", "prevalence_range",
                           "prevalence_sd_across_conditions",
                           "prevalence_mean_across_conditions",
                           "prevalence_population_unconditional")]
CONDITIONS = [c.replace("prevalence_", "") for c in COND_COLS]
COND_COLOR = {"Wuhan": "#1f6f8b", "Omicron": "#b5651d",
              "NL63_active": "#4a7c3f", "NL63_inactive": "#8c6ea8",
              "Calu-3": "#1f6f8b", "LLC": "#b5651d"}

print(f"{len(CAT)} phenotype families "
      f"({(CAT.analysis=='global').sum()} global, "
      f"{(CAT.analysis=='multi_state').sum()} multi-state)")
print(f"from {len(MEMB)} shortlisted clusters across "
      f"{MEMB.model_id.nunique()} models")
print("conditions:", CONDITIONS)
""")

md(r"""
## The catalogue, as selected
""")

code(r"""
# ---- 2. The catalogue, already selected ------------------------------------
SHOW = (["phenotype_family_id", "analysis", "phenotype_name",
         "reference_behaviours", "descriptive_motion_label",
         "phenotype_category", "top_condition", "preferred_conditions"]
        + COND_COLS
        + ["prevalence_range_pp", "biological_specificity_entropy",
           "range_over_within_well_sd", "well_consistency",
           "complete_well_separation", "n_trajectories",
           "n_movies_present_total", "n_wells_present_total",
           "technical_quality_flag", "family_size", "family_n_models"])
display(Markdown("**Phenotype catalogue** â€” prevalence columns are "
                 "equal-well weighted, on the primary population "
                 "(Calu-3, day 1, 23.9 ms)."))
display(CAT[[c for c in SHOW if c in CAT.columns]].round(4))
""")

code(r"""
# ---- 3. The master figures -------------------------------------------------
for name, cap in [
        ("master_heatmap_global.png", "Global population"),
        ("master_heatmap_multistate_conditional.png",
         "Multi-state, conditional prevalence"),
        ("master_heatmap_multistate_unconditional.png",
         "Multi-state, unconditional prevalence"),
        ("profile_heatmap_physical.png", "Physical descriptors"),
        ("profile_heatmap_state_occupancy.png", "Motion-state occupancy"),
        ("profile_heatmap_temporal.png", "Temporal transition structure"),
        ("well_prevalence.png", "Individual well prevalence"),
        ("technical_quality_summary.png", "Technical quality"),
        ("representative_trajectory_gallery.png", "Representative trajectories")]:
    p = OUT / "figures" / name
    if p.exists():
        display(Markdown(f"### {cap}"))
        display(Image(filename=str(p), width=1150))
    else:
        display(Markdown(f"*{cap}: figure not generated*"))
""")

md(r"""
## One phenotype family in detail

The selector starts on the first family; changing it is optional.
""")

code(r"""
# ---- 4. Detail view of one phenotype family --------------------------------
w_pf = W.Dropdown(description="family",
                  options=list(CAT.phenotype_family_id),
                  value=CAT.phenotype_family_id.iloc[0],
                  layout=W.Layout(width="420px"),
                  style={"description_width": "initial"})
out_pf = W.Output()

def _row(pid):
    return CAT[CAT.phenotype_family_id == pid].iloc[0]

def _ref(r):
    v = r.get("reference_behaviours", "")
    if isinstance(v, str) and v.strip():
        return v
    return "none - retained and marked as an unclassified motion pattern"

def plot_conditions(pid):
    r = _row(pid)
    sel = PREV[PREV.phenotype_family_id == pid]
    pops = [p for p in sel.population.unique()]
    fig, axes = plt.subplots(1, len(pops), figsize=(2.9*len(pops), 3.0),
                             squeeze=False)
    for ax, pop in zip(axes[0], pops):
        g = sel[sel.population == pop]
        g = g.sort_values("p_equal_well", ascending=False)
        cols = [COND_COLOR.get(x, "#777") for x in g.group]
        ax.bar(range(len(g)), g.p_equal_well*100, color=cols)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels(g.group, rotation=35, ha="right", fontsize=7)
        ax.set_title(pop, fontsize=7.5, loc="left")
        ax.set_ylabel("prevalence (%)", fontsize=8)
        ax.grid(axis="y", alpha=.25)
    fig.suptitle(f"{pid}  â€”  {r.descriptive_motion_label}", fontsize=9)
    fig.tight_layout(rect=[0,0,1,.92]); plt.show()

def plot_wells(pid):
    r = _row(pid)
    w = WELL[(WELL.population == PRIMARY) & (WELL.family == r.family)
             & (WELL.model_id == r.model_id)
             & (WELL.cluster.astype(str) == str(r.cluster))]
    if w.empty:
        print("no well-level data"); return
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    groups = sorted(w.group.unique())
    for i, grp in enumerate(groups):
        v = w.loc[w.group == grp, "p_conditional"].dropna()*100
        x = np.full(len(v), i) + np.linspace(-.12, .12, max(len(v), 1))
        ax.scatter(x, v, s=50, color=COND_COLOR.get(grp, "#777"),
                   edgecolor="white", zorder=3)
        if len(v):
            ax.hlines(v.mean(), i-.25, i+.25, color="#333", lw=1.6, zorder=4)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, rotation=25, ha="right")
    ax.set_ylabel("prevalence (%)")
    ax.set_title(f"{pid}: every well, primary population", fontsize=9, loc="left")
    ax.grid(axis="y", alpha=.25); plt.show()

def show_detail(pid):
    r = _row(pid)
    display(Markdown(
        f"### {pid} â€” {r.descriptive_motion_label}\n\n"
        f"- category **{r.phenotype_category}**, analysis **{r.analysis}**\n"
        f"- source: `{r.family}` / `{r.model_id}` / cluster `{r.cluster}`\n"
        f"- {int(r.n_trajectories):,} trajectories in "
        f"{int(r.n_movies_present_total)} movies, "
        f"{int(r.n_wells_present_total)} wells\n"
        f"- preferred conditions: **{r.preferred_conditions or 'none (graded)'}**"
        f" (top: {r.top_condition})\n"
        f"- rediscovered by {int(r.family_n_models)} models "
        f"({int(r.family_n_representations)} representations, "
        f"{int(r.family_n_algorithms)} algorithms) â€” recurrence is NOT "
        f"independent biological validation\n"
        f"- technically flagged: **{bool(r.technical_quality_flag)}** "
        f"{r.get('technical_quality_reason','')}\n"
        f"- reference behaviours matched: **{_ref(r)}**\n"
        f"- naming evidence: {r.naming_evidence or '(none)'}\n"
        f"- measurements that are missing: "
        f"{r.missing_measurements or '(none for the behaviours called)'}\n\n"
        f"> {r.mechanism_caution}\n"))
    plot_conditions(pid)
    plot_wells(pid)
    prof = [c for c in CAT.columns if c.endswith("__median")]
    display(Markdown("**motion profile (medians)**"))
    display(CAT.loc[CAT.phenotype_family_id == pid, prof].T
            .rename(columns={CAT.index[CAT.phenotype_family_id == pid][0]: pid})
            .round(4))
    display(Markdown("**all clusters belonging to this family**"))
    display(MEMB[MEMB.phenotype_family_id == pid][
        ["family","model_id","analysis","cluster","representation","algorithm",
         "k","strategies","prevalence_range_pp","top_condition",
         "n_trajectories"]].round(4))

def refresh_pf(_=None):
    out_pf.clear_output(wait=True)
    with out_pf:
        show_detail(w_pf.value)

w_pf.observe(refresh_pf, names="value")
display(w_pf); display(out_pf); refresh_pf()
""")

md(r"""
## Complete clustering models

No single model is selected. These are the partitions that reach the first
Pareto front of several complementary criteria.
""")

code(r"""
# ---- 5. Model shortlist ----------------------------------------------------
display(Markdown("**Model shortlist** â€” `rankings` lists the criteria on "
                 "whose first Pareto front the model appears."))
display(MS.round(4))
display(Markdown("**Per-criterion first fronts**"))
display(MR[MR.pareto_front == 1][
    ["ranking","analysis","family","model_id","representation","algorithm","k",
     "n_families_covered","n_clusters_evaluated","median_silhouette",
     "median_prevalence_range_pp","frac_clusters_clean",
     "internal_profile_redundancy"]].round(4))
""")

md(r"""
## Free exploration of every cluster

The catalogue is a selection. Everything that was measured is here: 5,000+
clusters across 660 models, in every evaluation population.
""")

code(r"""
# ---- 6. Browse every cluster that was measured -----------------------------
w_pop = W.Dropdown(description="population",
                   options=sorted(MET.population.unique()), value=PRIMARY,
                   layout=W.Layout(width="420px"),
                   style={"description_width":"initial"})
w_ana = W.Dropdown(description="analysis", options=["both","global","multi_state"],
                   value="both", layout=W.Layout(width="260px"))
w_top = W.Dropdown(description="top condition", options=["any"],
                   layout=W.Layout(width="300px"),
                   style={"description_width":"initial"})
w_cat = W.Dropdown(description="kind",
                   options=["any","universal","rare","condition-specific",
                            "subset-preferential"],
                   value="any", layout=W.Layout(width="300px"))
w_sortc= W.Dropdown(description="sort by",
                    options=["prevalence_range_pp","range_over_within_well_sd",
                             "biological_specificity_entropy",
                             "top_vs_rest_absolute_pp",
                             "top_vs_rest_log2_ratio_haldane",
                             "well_consistency","prevalence_population"],
                    value="prevalence_range_pp", layout=W.Layout(width="420px"),
                    style={"description_width":"initial"})
w_n    = W.IntSlider(description="rows", value=25, min=5, max=200, step=5)
w_sup  = W.Checkbox(description="supported clusters only", value=True, indent=False)
out_br = W.Output()
_BUSY = {"on": False}

def on_pop(_=None):
    if _BUSY["on"]: return
    _BUSY["on"] = True
    try:
        sub = MET[MET.population == w_pop.value]
        opts = ["any"] + sorted(x for x in sub.top_condition.dropna().unique() if x)
        w_top.options = opts
        if w_top.value not in opts: w_top.value = "any"
    finally:
        _BUSY["on"] = False
    browse()

def browse(_=None):
    if _BUSY["on"]: return
    out_br.clear_output(wait=True)
    with out_br:
        d = MET[MET.population == w_pop.value].copy()
        if w_ana.value != "both": d = d[d.analysis == w_ana.value]
        if w_top.value != "any":  d = d[d.top_condition == w_top.value]
        if w_sup.value:
            d = d[d.cluster_support_ok.fillna(False)
                  & d.population_support_ok.fillna(False)
                  & ~d.is_noise_category.fillna(False)]
        if w_cat.value == "universal":
            d = d[d.universal_phenotype.fillna(False)]
        elif w_cat.value == "rare":
            d = d[d.rare_phenotype.fillna(False)]
        elif w_cat.value == "condition-specific":
            d = d[(d.n_conditions_with_zero >= 1)
                  & d.rare_claim_supported.fillna(False)]
        elif w_cat.value == "subset-preferential":
            d = d[d.n_preferred_conditions.fillna(0) >= 2]
        if d.empty:
            print("nothing matches â€” relax a filter"); return
        by = w_sortc.value
        d = d.sort_values(by, ascending=False)
        cols = ["family","model_id","analysis","cluster","representation",
                "algorithm","k","top_condition","preferred_conditions",
                "prevalence_range_pp","biological_specificity_entropy",
                "range_over_within_well_sd","well_consistency",
                "complete_well_separation","loo_sign_stable",
                "prevalence_population","n_trajectories",
                "n_movies_present_total","n_wells_present_total"]
        print(f"{len(d):,} clusters match; showing {min(w_n.value, len(d))}")
        display(d[[c for c in cols if c in d.columns]].head(w_n.value).round(4))
        global LAST_BROWSE
        LAST_BROWSE = d

w_pop.observe(on_pop, names="value")
for w in (w_ana, w_top, w_cat, w_sortc, w_n, w_sup):
    w.observe(browse, names="value")
on_pop()
display(W.VBox([W.HBox([w_pop, w_ana]), W.HBox([w_top, w_cat]),
                W.HBox([w_sortc, w_n]), w_sup]))
display(out_br); browse()
""")

md(r"""
## Cross-day reproducibility of the whole pattern

Matched-acquisition reproducibility and confounded cross-day consistency are
kept apart. The vectors are always restricted to the conditions the two
populations share.
""")

code(r"""
# ---- 7. Pattern reproducibility -------------------------------------------
if len(REPRO):
    s = (REPRO.groupby(["population_a","population_b","acquisition_matched",
                        "shared_conditions"])
         .agg(n=("cluster","size"),
              median_cosine=("centered_pattern_cosine","median"),
              frac_top_condition_agrees=("top_condition_agrees","mean"),
              median_max_delta_pp=("max_abs_condition_delta_pp","median"))
         .round(4).reset_index())
    display(Markdown("**Reproducibility of the multi-condition pattern on the "
                     "second session.** `acquisition_matched = False` means "
                     "the acquisition setting varies with condition, so "
                     "agreement there is NOT evidence of robustness."))
    display(s)
    cat_rep = REPRO.merge(CAT[["family","model_id","analysis","cluster",
                               "phenotype_family_id","descriptive_motion_label"]],
                          on=KEY, how="inner")
    if len(cat_rep):
        display(Markdown("**For the catalogue representatives**"))
        display(cat_rep[["phenotype_family_id","descriptive_motion_label",
                         "population_b","acquisition_matched",
                         "shared_conditions","centered_pattern_cosine",
                         "top_condition_a","top_condition_b",
                         "top_condition_agrees","max_abs_condition_delta_pp"]]
                .round(4))
else:
    print("no pattern-reproducibility table")
""")

md(r"""
## Family structure sensitivity, and the populations

A catalogue is a choice of threshold. This is how much the choice matters.
""")

code(r"""
# ---- 8. Sensitivity and design --------------------------------------------
display(Markdown("**Family count against the membership threshold**"))
display(SENS.round(3))
display(Markdown("**Evaluation populations** â€” never merged; confounded ones "
                 "are flagged, not hidden."))
d = DESIGN[DESIGN.available.fillna(False) & (DESIGN.family == "FULL")]
display(d.pivot_table(index=["population","label","matched"], columns="group",
                      values=["movies","wells","trajectories"],
                      aggfunc="sum", fill_value=0))
display(Markdown("**Candidate selection strategies**"))
display(pd.read_csv(T / "candidate_shortlist_summary.csv").round(3))
""")

md(r"""
## Literature-informed characterisation

The reference behaviours are an **interpretative vocabulary, not ground
truth**. A family may match several, one, or none; a family matching none is
retained and marked.

Note the difference between `assessable = False` — the decisive measurement
does not exist in this project, so the behaviour can neither be confirmed nor
excluded — and zero matches with `assessable = True`, where the measurements
exist and no selected family met the criteria.
""")

code(r"""
# ---- 9. Reference behaviours ----------------------------------------------
COV = pd.read_csv(T / "reference_behaviour_coverage.csv")
display(Markdown("**Which reference behaviours the measurements support**"))
display(COV)
display(Markdown(
    "**Phenotypes matching no reference behaviour** — retained, not "
    "discarded; these may be additional patterns worth investigating."))
nov = CAT[CAT.matches_no_reference_behaviour]
display(nov[["phenotype_family_id","analysis","descriptive_motion_label",
             "phenotype_category","top_condition","preferred_conditions",
             "prevalence_range_pp","n_trajectories"]].round(4))
display(Markdown("**Naming evidence and measurement gaps, family by family**"))
display(CAT[["phenotype_family_id","phenotype_name","reference_behaviours",
             "naming_evidence","supporting_measurements",
             "missing_measurements"]])
display(Markdown("> " + CAT.mechanism_caution.iloc[0]))
""")

nb = {"cells": cells, "metadata": {
    "kernelspec": {"display_name": "Python 3", "language": "python",
                   "name": "python3"},
    "language_info": {"name": "python", "version": "3.11.7"}},
    "nbformat": 4, "nbformat_minor": 5}

for p in DEST:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {p} ({len(cells)} cells)")

