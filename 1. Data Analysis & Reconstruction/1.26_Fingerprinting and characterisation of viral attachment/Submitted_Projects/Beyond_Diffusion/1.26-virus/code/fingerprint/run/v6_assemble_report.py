"""Assemble reports/final_scientific_findings.md from the narrative template and
the saved tables.  Every table in the report is generated from a CSV in
final_targeted_validation_v1/tables, so no number is transcribed by hand
except in the narrative text (which cites the same tables).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from final import common as C

TAB = C.OUT / "tables"
REP = C.OUT / "reports"
TEMPLATE = REP / "final_scientific_findings.template.md"
PSHORT = {"P1_Calu3_D1_S24": "Calu-3 D1 S24", "P2_Calu3_D1_S24_t0": "Calu-3 D1 S24 t0",
          "P4a_Calu3_D2_S24": "Calu-3 D2 S24", "P4b_Calu3_D2_S20": "Calu-3 D2 S20",
          "P5_LLC_D1_S20_t0": "LLC D1 S20 t0"}


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v)
                                       for v in r) + " |")
    return "\n".join(out)


def cell(d, sep, wells=None, nd=1):
    if d is None or (isinstance(d, float) and np.isnan(d)):
        return "–"
    s = f"{d:+.{nd}f}"
    if sep is True or sep == "True":
        single = False
        if wells and "/" in str(wells):
            try:
                single = min(int(x) for x in str(wells).split("/")) < 2
            except ValueError:
                single = False
        s += " ✓†" if single else " ✓"   # † = one side is a single well
    if wells:
        s += f" ({wells})"
    return s


T = {}

# ------------------------------------------------------------ evidence table
ev = pd.read_csv(TAB / "t1_evidence_table.csv", low_memory=False)
rows = []
for r in ev.itertuples():
    rows.append({
        "Family": r.phenotype_family_id,
        "Model": ("FULL*" if r.model.startswith("FULL") else "S24"),
        "Contrast (a − b)": r.contrast.replace("NL63_", "NL63 "),
        "Prev.": {"global": "global", "conditional": "cond.", "unconditional": "uncond."}[r.prevalence_type],
        "D1 S24": cell(r.D1_diff_pp, r.D1_sep, r.D1_wells),
        "D2 S24": cell(r.D2_diff_pp, r.D2_sep, r.D2_wells),
        "LLC t0": cell(r.LLC_diff_pp, r.LLC_sep, r.LLC_wells),
        "D2 S20": cell(r.D2S20_diff_pp, r.D2S20_sep, r.D2S20_wells),
        "D1 t0": cell(r.D1t0_diff_pp, None, r.D1t0_wells),
        "Evidence class": r.evidence_class.split(" (")[0],
    })
T["evidence"] = md(pd.DataFrame(rows))

# ---------------------------------------------------------------- Task 2
raw = pd.read_csv(TAB / "t2_raw_contrasts.csv")
std = pd.read_csv(TAB / "t2_standardised_contrasts.csv")
fw = pd.read_csv(TAB / "t2_fixed_window_contrasts.csv")
sx = pd.read_csv(TAB / "t2_stratified_contrasts.csv")
pairs = [("Wuhan", "NL63_active"), ("Wuhan", "NL63_inactive"), ("Omicron", "NL63_active"),
         ("Omicron", "NL63_inactive"), ("Wuhan", "Omicron")]
rws = []
for p in ("P1_Calu3_D1_S24", "P4a_Calu3_D2_S24", "P5_LLC_D1_S20_t0"):
    for a, b in pairs:
        r = raw[(raw.population == p) & (raw.metric == "multistate") & (raw.a == a) & (raw.b == b)]
        if r.empty or not r.available.iloc[0]:
            continue
        s = std[(std.population == p) & (std.metric == "multistate") & (std.a == a) & (std.b == b)]
        row = {"Population": PSHORT[p], "Contrast": f"{a} − {b}".replace("NL63_", "NL63 "),
               "Wells": f"{int(r.n_wells_a.iloc[0])}/{int(r.n_wells_b.iloc[0])}",
               "Raw": cell(r["diff"].iloc[0] * 100, r.complete_well_separation.iloc[0], nd=2)}
        if len(s) and s.available.iloc[0]:
            row["Duration-standardised"] = cell(s["diff"].iloc[0] * 100, s.complete_well_separation.iloc[0], nd=2)
            row["Strata used"] = s.strata_used.iloc[0]
        else:
            row["Duration-standardised"] = "–"; row["Strata used"] = ""
        for w in (1.0, 2.0):
            f = fw[(fw.population == p) & (fw.metric == "fw_multistate") & (fw.a == a)
                   & (fw.b == b) & (fw.window_s == w) & (fw.min_overlap_s == 0.1)]
            if len(f) and f.available.iloc[0]:
                row[f"First {w:g} s"] = cell(f["diff"].iloc[0] * 100, f.complete_well_separation.iloc[0], nd=2)
            else:
                row[f"First {w:g} s"] = "–"
        rws.append(row)
T["t2_main"] = md(pd.DataFrame(rws))

rws = []
for p in ("P1_Calu3_D1_S24", "P4a_Calu3_D2_S24", "P5_LLC_D1_S20_t0"):
    x = sx[(sx.population == p) & (sx.metric == "multistate") & (sx.a == "Wuhan")
           & (sx.b == "NL63_inactive") & sx.available]
    for r in x.itertuples():
        rws.append({"Population": PSHORT[p], "Observation duration": r.dur_bin,
                    "Wuhan %": f"{r.mean_a*100:.1f}", "NL63 inactive %": f"{r.mean_b*100:.1f}",
                    "Diff (pp)": cell(r.diff * 100, r.complete_well_separation, nd=2),
                    "Wells": f"{int(r.n_wells_a)}/{int(r.n_wells_b)}"})
T["t2_strata"] = md(pd.DataFrame(rws))

vf = pd.read_csv(TAB / "t2_verified_multistate_fractions.csv")
T["t2_verified"] = md(vf.round(3))

# ---------------------------------------------------------------- Task 3
S = pd.read_csv(TAB / "t3_filter_sensitivity.csv")
SM = pd.read_csv(TAB / "t3_filter_sensitivity_summary.csv")
o = S[S["filter"] == "original"].set_index(["contrast", "population"])
rws = []
for r in SM.itertuples():
    od = o.loc[(r.contrast, r.population)]
    unit = od.unit
    rws.append({"Contrast": r.contrast, "Population": PSHORT[r.population],
                "Original": f"{od['diff']:+.2f} {'pp' if unit == 'pp' else ''}".strip()
                            + (" ✓" if od.complete_well_separation else ""),
                "Sign kept (of 7 filters)": f"{int(r.n_sign_retained)}/7",
                "Separation kept": f"{int(r.n_sep_retained)}/7",
                "Ratio to original (min–max)": f"{r.min_ratio:.2f} – {r.max_ratio:.2f}",
                "Wells a/b (min)": f"{int(r.min_n_wells_a)}/{int(r.min_n_wells_b)}"})
T["t3_filters"] = md(pd.DataFrame(rws))

S2 = pd.read_csv(TAB / "t3_state_definition_sensitivity.csv")
order = ["DC-MSS original classes", "final (reclassified) classes", "threshold x0.5",
         "threshold x0.75", "threshold x1.5", "threshold x2"]
rws = []
for (c, ps), g in S2.groupby(["contrast", "pop_short"]):
    row = {"Contrast": c, "Pop.": ps}
    for k in order:
        x = g[g.state_definition == k]
        if len(x):
            nd = 3 if x.unit.iloc[0] == "per s" else 2
            row[k.replace("final (reclassified) classes", "final classes")] = f"{x['diff'].iloc[0]:+.{nd}f}"
    rws.append(row)
T["t3_state"] = md(pd.DataFrame(rws))

K = pd.read_csv(TAB / "t3_filter_retention.csv")
keepf = ["n_spots>=60", "duration>=2 s", "gap<=0.05", "combined (n>=40, dur>=1 s, gap<=0.10)"]
rt = K[K["filter"].isin(keepf)].pivot_table(index=["population", "condition"], columns="filter",
                                           values="retained_fraction")
rt = (rt[keepf] * 100).round(0).astype(int).astype(str) + "%"
rt = rt.reset_index()
rt["population"] = rt.population.map(PSHORT)
rt.columns = ["Population", "Condition", "n_spots ≥ 60", "duration ≥ 2 s", "gap ≤ 0.05", "combined"]
T["t3_retention"] = md(rt)

T["prior"] = md(pd.read_csv(TAB / "t3_prior_reliability_summary.csv"))
san = pd.read_csv(TAB / "t3_state_definition_sanity.csv")
T["t3_sanity"] = md(san.round(6))

# ---------------------------------------------------------------- Task 4
W = pd.read_csv(TAB / "t4_density_by_well.csv")
W = W[(W.group == "Wuhan") | ((W.group == "NL63_inactive"))].copy()
W["Density median [min–max]"] = [f"{a:.2f} [{b:.2f}–{c:.2f}]" for a, b, c in
                                 zip(W.density_median, W.density_min, W.density_max)]
W = W[["day_setting_window", "group", "well_id", "n_movies", "n_traj", "Density median [min–max]",
       "tracks_per_1000_det_median", "median_duration_s", "multistate_fraction", "PF11_prevalence"]]
W.columns = ["Day/setting/window", "Condition", "Well", "Movies", "Traj.", "Detections/frame/1000 µm² median [range]",
             "Tracks per 1000 detections", "Median duration (s)", "Multi-state frac.", "PF11 prev."]
for c in ("Tracks per 1000 detections", "Median duration (s)", "Multi-state frac.", "PF11 prev."):
    W[c] = W[c].round(3)
T["t4_wells"] = md(W)

R = pd.read_csv(TAB / "t4_density_rank_correlations.csv")
pv = R.pivot_table(index="outcome", columns="subset", values="spearman_rho").round(2)
pv.columns = ["NL63 inactive S24 t0", "Wuhan S24 t0 (D1+D2)", "Wuhan S24 t0, D2 only",
              "all S24 t0 movies (condition confounded)"][:len(pv.columns)] if False else \
    [c.split(" (")[0] for c in pv.columns]
T["t4_corr"] = md(pv.reset_index())

M = pd.read_csv(TAB / "t4_density_matched_D1_vs_D2.csv")
M = M[M.outcome.isin(["multistate_fraction", "median_duration_s", "mean_immobile_occupancy",
                      "mean_free_occupancy", "PF07_prevalence", "PF11_prevalence", "PF10_cond",
                      "tracks_per_1000_detections"])]
M = M[["subset", "outcome", "D1_n_movies", "D2_n_movies", "D1_median", "D2_median",
       "D2_minus_D1_median", "D1_range", "D2_range"]].copy()
for c in ("D1_median", "D2_median", "D2_minus_D1_median"):
    M[c] = M[c].round(3)
M.columns = ["Subset", "Outcome (movie medians)", "D1 W2 movies", "D2 movies", "D1 median",
             "D2 median", "D2 − D1", "D1 range", "D2 range"]
T["t4_matched"] = md(M)

# ---------------------------------------------------------------- Task 5
X = pd.read_csv(TAB / "t5_crosscell_nl63_active.csv")
x = X[(X.subset == "t0 only") & X.available].copy()
x["stratum"] = x.stratum.str.replace(r"standardised \(.*\)", "standardised", regex=True)
xc = x[x.prevalence_type == "conditional"]
rws = []
for r in xc.itertuples():
    rws.append({"Family": r.family, "Duration stratum (t0)": r.stratum,
                "Calu-3 D2 %": f"{r.calu3_eqwell_pct:.2f}", "LLC D1 %": f"{r.llc_eqwell_pct:.2f}",
                "Calu-3 − LLC (pp)": cell(r.diff_calu_minus_llc_pp, r.complete_well_separation, nd=2),
                "Phenotype traj. (Calu/LLC)": f"{r.n_pheno_calu3}/{r.n_pheno_llc}",
                "Wells Calu-3 %": r.wells_calu3_pct, "Wells LLC %": r.wells_llc_pct})
T["t5_t0"] = md(pd.DataFrame(rws))
xu = x[(x.prevalence_type == "unconditional") & (x.stratum == "all durations")]
T["t5_uncond"] = md(pd.DataFrame([{"Family": r.family, "Calu-3 %": f"{r.calu3_eqwell_pct:.2f}",
                                    "LLC %": f"{r.llc_eqwell_pct:.2f}",
                                    "Diff (pp)": cell(r.diff_calu_minus_llc_pp, r.complete_well_separation, nd=2)}
                                   for r in xu.itertuples()]))
SM5 = pd.read_csv(TAB / "t5_crosscell_persistence_summary.csv")
SM5.columns = ["Family", "Catalogue diff (pp; all windows)", "Catalogue separation", "Adequate checks",
               "Same sign", "Same sign + separated", "t0 diff (pp)", "t0 separated", "t0 uncond. diff (pp)"]
T["t5_persist"] = md(SM5.round(2))

L = pd.read_csv(TAB / "t5_within_LLC_S20_t0.csv")
L = L[L.prevalence_type == "conditional"]
T["t5_llc"] = md(pd.DataFrame([{
    "Family": r.phenotype_family_id, "Contrast (a − b)": f"{r.a} − {r.b}".replace("NL63_", "NL63 "),
    "a %": f"{r.mean_a*100:.2f}", "b %": f"{r.mean_b*100:.2f}",
    "Diff (pp)": cell(r.diff_pp, r.complete_well_separation, f"{int(r.n_wells_a)}/{int(r.n_wells_b)}", nd=2)}
    for r in L.itertuples()]))

# ---------------------------------------------------------- day stability
D = pd.read_csv(TAB / "t1_day_stability_D1_vs_D2_S24.csv")
g = (D.groupby(["analysis", "condition"])
     .agg(families=("abs_change_pp", "size"),
          median_abs_change_conditional_pp=("abs_change_pp", "median"),
          median_abs_change_unconditional_pp=("abs_change_uncond_pp", "median")).round(2).reset_index())
g.columns = ["Analysis", "Condition", "Families", "Median |D1→D2| (cond., pp)", "Median |D1→D2| (uncond., pp)"]
T["day"] = md(g)

# ---------------------------------------------------------------- noise
CAT = pd.read_csv(TAB / "t0_catalogue_corrected.csv", low_memory=False)
nz = CAT[CAT.is_hdbscan_noise_label][["phenotype_family_id", "family", "model_id", "cluster",
                                       "n_trajectories", "family_size", "n_noise_members",
                                       "surviving_non_noise_members", "final_shortlist_status"]]
nz.columns = ["Family", "Model family", "Representative model", "Cluster", "Trajectories",
              "Family size", "Noise members", "Non-noise members left", "Status"]
T["noise"] = md(nz)
DEN = pd.read_csv(TAB / "t0_denominator_audit.csv")
prim = DEN[DEN.population.isin(["P1_Calu3_D1_S24", "P2_Calu3_D1_S24_t0", "P4a_Calu3_D2_S24",
                                "P5_LLC_D1_S20_t0", "P4b_Calu3_D2_S20", "P5b_LLC_D1_S20"])]
T["den"] = (f"Primary and secondary populations: parent denominator = eligible-metadata count in "
            f"{int(prim.parent_equals_metadata.sum())}/{len(prim)} rows; multi-state labelled denominator = "
            f"metadata multi-state count in "
            f"{int((prim[prim.analysis == 'multi_state'].labelled_equals_multistate_metadata == True).sum())}/"  # noqa: E712
            f"{int((prim.analysis == 'multi_state').sum())} multi-state rows. "
            f"Mismatches across all {len(DEN)} audited rows: {int((~DEN.parent_equals_metadata).sum())}, "
            f"all in {sorted(DEN[~DEN.parent_equals_metadata].population.unique())} "
            f"for S24-fitted models.")

# ---------------------------------------------------------------- fill
txt = TEMPLATE.read_text(encoding="utf-8")
for k, v in T.items():
    txt = txt.replace(f"@@{k}@@", v)
left = [w for w in txt.split("@@") if w.isidentifier()][:5]
(REP / "final_scientific_findings.md").write_text(txt, encoding="utf-8")
print("report written:", REP / "final_scientific_findings.md", "| unfilled placeholders:", left)
