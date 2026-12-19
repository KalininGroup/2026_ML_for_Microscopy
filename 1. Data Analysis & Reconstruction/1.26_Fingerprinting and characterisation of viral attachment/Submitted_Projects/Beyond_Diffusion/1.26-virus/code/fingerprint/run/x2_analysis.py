"""Integration analysis tables + three figures from saved x1_* tables (no new fitting).
Equal-well weighting for biological comparisons; descriptive; same-data consistency is not validation."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from final import common as C

OUT3 = C.CLEANED / "final_fingerprint_sequence_integration_v1"
TAB, FIG = OUT3 / "tables", OUT3 / "figures"
LOG = (OUT3 / "logs" / "x2_summary.txt").open("w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); LOG.write(s + "\n")


M = pd.read_csv(TAB / "x1_phenotype_behaviour_metrics.csv")
SENS = pd.read_csv(TAB / "x1_sensitivity_dcmss_and_duration.csv")
FL = pd.read_parquet(TAB / "x1_trajectory_flags.parquet")
CATS = pd.read_csv(TAB / "x1_join_check.csv")
REP = CATS.set_index("phenotype_family_id")
MIN_K, MIN_WELLS = 15, 2

BLOCKS = lambda rep: set(__import__("re").findall(r"F1|F2|F3|T", str(rep).replace("+", "")))
ENC = {  # behaviour -> (explicit blocks, partially-linked blocks)
    "start": ({"F3", "T"}, set()), "released": ({"F3", "T"}, {"F2"}), "mobile_to_restricted": ({"F3", "T"}, {"F2"}),
    "pair": ({"T"}, {"F3"}), "triple": (set(), {"T", "F3"}), "entire_immobile": ({"F2", "F3", "T"}, set()),
    "repeated_immobile": ({"T"}, {"F3"}), "imm_then_mobile": ({"T"}, {"F3", "F2"}), "ends_while_immobile": ({"F3", "T"}, set()),
    "ends_at_movie_end": (set(), set()), "multiphase": ({"T"}, {"F3"}), "onset_outcome": ({"T"}, {"F3"})}


def enc_key(b):
    if b.startswith("start_"): return "start"
    if b.startswith("released"): return "released"
    if b.startswith("mobile_to"): return "mobile_to_restricted"
    if b in ("F>C", "C>I", "I>C", "I>F"): return "pair"
    if b in ("F>C>F", "F>I>F", "I>mob>I", "F>C>I", "C>D>C"): return "triple"
    if b.startswith("imm_then"): return "imm_then_mobile"
    if b.startswith("ends_at_movie"): return "ends_at_movie_end"
    if b.startswith("ends_while"): return "ends_while_immobile"
    if b.startswith("multiphase"): return "multiphase"
    if b in ("restored|onset", "persist|onset"): return "onset_outcome"
    return b


def encoding_status(pf, b):
    bl = BLOCKS(REP.loc[pf, "representation"])
    e, p = ENC[enc_key(b)]
    return "explicit" if bl & e else "partial" if bl & p else "indirect"


M["encoding"] = [encoding_status(p, b) for p, b in zip(M.phenotype_family_id, M.behaviour)]
M["support_ok"] = (M.k_phenotype >= MIN_K) & (M.n_wells_used >= MIN_WELLS) & (M.status.isin(["ok"]))
PFS = sorted(REP.index)
KEYB = ["released|startR", "released|init_confined", "released|init_immobile", "imm_then_mobile", "entire_immobile", "repeated_immobile",
        "ends_while_immobile", "ends_at_movie_end_while_immobile", "F>C>F", "I>mob>I", "F>C>I", "C>I", "multiphase(>=4 runs)", "mobile_to_restricted|start_mobile"]

# --------------------------------------------------- best phenotypes per behaviour, all populations
rows = []
for pop in M.population.unique():
    for b in M.behaviour.unique():
        x = M[(M.population == pop) & (M.behaviour == b) & M.support_ok & (M.abs_enrichment_eqwell_pp > 0)].sort_values("f_eqwell", ascending=False).head(5)
        for rank, r in enumerate(x.itertuples(), 1):
            rows.append({"population": pop, "behaviour": b, "rank": rank, "phenotype_family_id": r.phenotype_family_id, "source_family": r.source_family,
                         "representation": r.representation, "encoding": r.encoding, "n_phenotype": r.n_phenotype, "k_phenotype": r.k_phenotype,
                         "purity_eqwell_pct": r.prevalence_pheno_eqwell_pct, "reference_prev_eqwell_pct": r.prevalence_ref_eqwell_pct,
                         "enrichment_eqwell_pp": r.abs_enrichment_eqwell_pp, "coverage_eqwell_pct": r.coverage_eqwell_pct, "f_eqwell": r.f_eqwell, "n_wells": r.n_wells_used})
BEST = pd.DataFrame(rows)
BEST.to_csv(TAB / "x2_best_phenotypes_per_behaviour.csv", index=False)

# --------------------------------------------------- persistence of top D1 associations (other populations, strata, DC-MSS)
rows = []
for b in KEYB:
    top = BEST[(BEST.population == "D1") & (BEST.behaviour == b)].head(3)
    for r in top.itertuples():
        for pop in ("D1", "D2", "LLC"):
            x = M[(M.population == pop) & (M.behaviour == b) & (M.phenotype_family_id == r.phenotype_family_id)]
            s = SENS[(SENS.population == pop) & (SENS.behaviour == b) & (SENS.phenotype_family_id == r.phenotype_family_id)]
            if x.empty:
                rows.append({"behaviour": b, "phenotype_family_id": r.phenotype_family_id, "population": pop, "available": False}); continue
            x, s = x.iloc[0], (s.iloc[0] if len(s) else None)
            rows.append({"behaviour": b, "phenotype_family_id": r.phenotype_family_id, "rank_in_D1": r.rank, "population": pop, "available": True,
                         "n_phenotype": x.n_phenotype, "k_phenotype": x.k_phenotype, "purity_eqwell_pct": x.prevalence_pheno_eqwell_pct,
                         "reference_eqwell_pct": x.prevalence_ref_eqwell_pct, "enrichment_eqwell_pp": x.abs_enrichment_eqwell_pp,
                         "coverage_eqwell_pct": x.coverage_eqwell_pct, "n_wells": x.n_wells_used, "status": x.status,
                         "enrich_final_pooled_pp": s.final_enrich_pp if s is not None else np.nan, "enrich_dcmss_pooled_pp": s.dcmss_enrich_pp if s is not None else np.nan,
                         "purity_dcmss_pct": s.dcmss_purity_pct if s is not None else np.nan, "coverage_dcmss_pct": s.dcmss_coverage_pct if s is not None else np.nan,
                         "enrich_duration_matched_pp": s.duration_matched_enrich_pp if s is not None else np.nan,
                         "duration_matched_strata": s.duration_matched_strata_used if s is not None else np.nan,
                         "duration_matched_share_of_members": s.duration_matched_share_of_members if s is not None else np.nan})
PERS = pd.DataFrame(rows)
PERS.to_csv(TAB / "x2_persistence_top_associations.csv", index=False)

# --------------------------------------------------- representation summary
rows = []
for pop in ("D1", "D2"):
    for b in KEYB:
        x = M[(M.population == pop) & (M.behaviour == b) & M.support_ok & (M.abs_enrichment_eqwell_pp > 0)]
        for key, g in x.groupby(x.representation):
            br = g.sort_values("f_eqwell", ascending=False).iloc[0]
            rows.append({"population": pop, "behaviour": b, "representation": key, "encoding": br.encoding, "best_family": br.phenotype_family_id,
                         "source_family": br.source_family, "f_eqwell": br.f_eqwell, "purity_eqwell_pct": br.prevalence_pheno_eqwell_pct,
                         "coverage_eqwell_pct": br.coverage_eqwell_pct, "enrichment_eqwell_pp": br.abs_enrichment_eqwell_pp, "n_families_supported": len(g)})
RS = pd.DataFrame(rows)
RS.to_csv(TAB / "x2_representation_summary.csv", index=False)
rows = []
for pop in ("D1", "D2"):
    for b in KEYB:
        x = M[(M.population == pop) & (M.behaviour == b) & M.support_ok & (M.abs_enrichment_eqwell_pp > 0)]
        row = {"population": pop, "behaviour": b}
        for enc in ("explicit", "partial", "indirect"):
            g = x[x.encoding == enc].sort_values("f_eqwell", ascending=False)
            row[f"best_{enc}"] = f"{g.iloc[0].phenotype_family_id} ({g.iloc[0].representation}) F={g.iloc[0].f_eqwell:.0f} P={g.iloc[0].prevalence_pheno_eqwell_pct:.0f} C={g.iloc[0].coverage_eqwell_pct:.0f}" if len(g) else "none supported"
        g1 = x[x.representation == "F1"].sort_values("f_eqwell", ascending=False)
        row["best_F1_only"] = f"{g1.iloc[0].phenotype_family_id} F={g1.iloc[0].f_eqwell:.0f} P={g1.iloc[0].prevalence_pheno_eqwell_pct:.0f} C={g1.iloc[0].coverage_eqwell_pct:.0f} enr={g1.iloc[0].abs_enrichment_eqwell_pp:+.0f}" if len(g1) else "none supported"
        rows.append(row)
ES = pd.DataFrame(rows)
ES.to_csv(TAB / "x2_explicit_vs_indirect_encoding.csv", index=False)
say("=== best explicit / partial / indirect / F1-only per behaviour (D1) ===")
say(ES[ES.population == "D1"].drop(columns="population").to_string(index=False))
say("=== D2 ===")
say(ES[ES.population == "D2"].drop(columns="population").to_string(index=False))

# --------------------------------------------------- virus agreement (membership vs direct behaviour within the same reference)
DF = C.load_eligible()
DF["group"] = C.group_label(DF)
POPS = {"D1": C.pop_mask(DF, "P1_Calu3_D1_S24"), "D2": C.pop_mask(DF, "P4a_Calu3_D2_S24"), "LLC": C.pop_mask(DF, "P5_LLC_D1_S20_t0")}
POPS = {k: v.reindex(FL.index).fillna(False).to_numpy() for k, v in POPS.items()}
BMAP = {"released|startR": ("f_released", "d_startR"), "released|init_immobile": ("f_released", "d_init_immobile"),
        "released|init_confined": ("f_released", "d_init_confined"), "imm_then_mobile": ("f_post_mob", "d_all"),
        "entire_immobile": ("f_entire", "d_all"), "repeated_immobile": ("f_repeated", "d_all"), "ends_while_immobile": ("f_end_imm", "d_all"),
        "ends_at_movie_end_while_immobile": ("f_end_imm_movie_end", "d_all"), "F>C>F": ("f_F>C>F", "d_all"), "I>mob>I": ("f_I>mob>I", "d_all"),
        "multiphase(>=4 runs)": ("f_multiphase", "d_all"), "C>I": ("f_C>I", "d_all"), "F>C>I": ("f_F>C>I", "d_all")}
if "d_all" not in FL:
    FL["d_all"] = True


def well_vals(pf, pop, bn):
    flag, den = BMAP[bn]
    ref = FL[f"ref_{pf}"].to_numpy() & POPS[pop]
    mem = FL[f"mem_{pf}"].to_numpy() & ref
    d = ref & FL[den].to_numpy()
    k = FL[flag].to_numpy()
    t = pd.DataFrame({"well_id": FL.well_id.to_numpy(), "group": FL.group.to_numpy(), "n_ref": ref, "n_mem": mem, "n_den": d, "k_den": d & k,
                      "n_den_mem": d & mem, "k_mem": d & mem & k})[ref | mem].groupby(["well_id", "group"]).sum().reset_index()
    t = t[t.n_ref >= 10].copy()
    t["share_pct"] = t.n_mem / t.n_ref * 100
    t["beh_ref_pct"] = np.where(t.n_den > 0, t.k_den / t.n_den.clip(lower=1) * 100, np.nan)
    t["beh_mem_pct"] = np.where(t.n_den_mem >= 5, t.k_mem / t.n_den_mem.clip(lower=1) * 100, np.nan)
    return t


def contrast(t, col, a, b):
    w = t[["well_id", "group", col]].dropna().assign(n_traj=1)
    return C.pair_contrast(w, a, b, col)


PAIRS = [("PF13", "released|init_immobile"), ("PF05", "imm_then_mobile"), ("PF02", "released|startR"), ("PF17", "released|startR"),
         ("PF30", "imm_then_mobile"), ("PF31", "imm_then_mobile"), ("PF06", "entire_immobile"), ("PF11", "entire_immobile"),
         ("PF07", "entire_immobile"), ("PF07", "ends_at_movie_end_while_immobile"), ("PF11", "ends_at_movie_end_while_immobile"),
         ("PF14", "F>C>F"), ("PF04", "I>mob>I"), ("PF12", "I>mob>I"), ("PF32", "multiphase(>=4 runs)"), ("PF33", "multiphase(>=4 runs)"),
         ("PF16", "released|startR"), ("PF05", "released|startR")]
rows, WV = [], []
for pf, bn in PAIRS:
    for pop in ("D1", "D2", "LLC"):
        if not (FL[f"ref_{pf}"].to_numpy() & POPS[pop]).any():
            continue
        t = well_vals(pf, pop, bn)
        t["population"], t["pf"], t["behaviour"] = pop, pf, bn
        WV.append(t)
        for a, b in (("Wuhan", "NL63_inactive"), ("Wuhan", "NL63_active"), ("NL63_active", "NL63_inactive")):
            row = {"phenotype_family_id": pf, "behaviour": bn, "population": pop, "a": a, "b": b}
            ok = False
            for col, lab in (("share_pct", "membership"), ("beh_ref_pct", "direct_in_reference"), ("beh_mem_pct", "within_phenotype")):
                pc = contrast(t, col, a, b)
                if pc.get("available"):
                    ok = True
                    row.update({f"{lab}_diff_pp": pc["diff"], f"{lab}_mean_a": pc["mean_a"], f"{lab}_mean_b": pc["mean_b"],
                                f"{lab}_wells_a": pc["n_wells_a"], f"{lab}_wells_b": pc["n_wells_b"],
                                f"{lab}_separated": bool(pc["complete_well_separation"]) and min(pc["n_wells_a"], pc["n_wells_b"]) >= 2})
            if ok:
                rows.append(row)
AG = pd.DataFrame(rows)
AG["concordant_membership_vs_direct"] = np.sign(AG.membership_diff_pp) == np.sign(AG.direct_in_reference_diff_pp)
AG.to_csv(TAB / "x2_virus_agreement.csv", index=False)
WVd = pd.concat(WV, ignore_index=True)
WVd.to_csv(TAB / "x2_well_level_membership_vs_behaviour.csv", index=False)
say("\n=== virus agreement: Wuhan - NL63_inactive (pp); membership | direct-in-reference | within-phenotype ===")
a = AG[(AG.a == "Wuhan") & (AG.b == "NL63_inactive")]
for r in a.itertuples():
    f = lambda v, s: ("   n/a" if pd.isna(v) else f"{v:+6.1f}{'*' if s else ' '}")
    say(f"{r.phenotype_family_id:5s} {r.behaviour:34s} {r.population:4s} memb {f(r.membership_diff_pp, r.membership_separated)} direct {f(r.direct_in_reference_diff_pp, r.direct_in_reference_separated)} within-PF {f(getattr(r, 'within_phenotype_diff_pp', np.nan), getattr(r, 'within_phenotype_separated', False))} concordant={r.concordant_membership_vs_direct}")

# per-well correlations
rows = []
for (pf, bn), g in WVd.groupby(["pf", "behaviour"]):
    gg = g.dropna(subset=["share_pct", "beh_ref_pct"])
    if len(gg) >= 5:
        rho = spearmanr(gg.share_pct, gg.beh_ref_pct)[0]
    else:
        rho = np.nan
    rows.append({"phenotype_family_id": pf, "behaviour": bn, "n_wells": len(gg), "spearman_membership_vs_behaviour": rho,
                 "populations": ",".join(sorted(gg.population.unique()))})
CORR = pd.DataFrame(rows)
CORR.to_csv(TAB / "x2_well_level_correlations.csv", index=False)
say("\n=== well-level Spearman, PF membership share vs direct behaviour in same reference ===")
say(CORR.round(2).to_string(index=False))

# --------------------------------------------------- PF30 / PF33 and time-course
for pf in ("PF30", "PF33"):
    x = M[(M.phenotype_family_id == pf) & M.population.isin(["ACT_Calu_S20_t0", "ACT_LLC_S20_t0"]) & M.behaviour.isin(
        ["start_free", "start_confined", "start_immobile", "start_directed", "released|startR", "F>C", "C>I", "I>C", "I>F", "F>C>F", "F>I>F", "I>mob>I", "imm_then_mobile",
         "entire_immobile", "ends_while_immobile", "multiphase(>=4 runs)"])]
    say(f"\n=== {pf} sequence profile within phenotype, NL63-active S20 t0 (Calu-3 vs LLC-MK2) ===")
    say(x[["population", "behaviour", "n_phenotype", "k_phenotype", "prevalence_pheno_eqwell_pct", "prevalence_ref_eqwell_pct", "abs_enrichment_eqwell_pp", "status"]].round(1).to_string(index=False))
PFC = pd.read_csv(TAB / "x1_phenotype_prevalence_by_condition.csv")
TCC = pd.read_csv(TAB / "x1_time_course_contribution.csv")
g = TCC.groupby("phenotype_family_id").agg(n_wells=("well_id", "nunique"), n_up=("delta_contribution", lambda s: int((s > 0).sum())),
                                          mean_delta_contribution=("delta_contribution", "mean"), mean_delta_total=("delta_total_occ", "mean"),
                                          mean_share_t0=("share_t0_pct", "mean"), mean_share_30=("share_30_pct", "mean")).reset_index()
g["explained_fraction_of_total_delta"] = g.mean_delta_contribution / g.mean_delta_total
g = g.merge(REP[["source_family", "representation", "analysis"]].reset_index(), on="phenotype_family_id")
g.sort_values("mean_delta_contribution", ascending=False).to_csv(TAB / "x2_time_course_family_ranking.csv", index=False)
say("\n=== time-course: families' contribution to the t0 -> 30 min rise of immobile occupancy (same wells; reference = labelled population) ===")
say(g[g.n_wells >= 4].sort_values("mean_delta_contribution", ascending=False).head(10).round(3).to_string(index=False))

# --------------------------------------------------- PF07 vs PF11 summary print
P = pd.read_csv(TAB / "x1_pf07_vs_pf11.csv")
cols = ["population", "stratum", "set", "n_trajectories", "n_wells", "entire_immobile_pct", "repeated_immobile_pct", "imm_then_mobile|any_imm_pct", "ends_while_immobile_pct",
        "ends_at_movie_end_while_immobile_pct", "start_immobile_pct", "med_duration_s", "med_D_effective_100ms", "med_alpha_nonnegative", "med_radius_gyration_um",
        "episode_median_s_complete", "episode_median_s_boundary_truncated", "n_episodes_complete", "n_episodes_boundary_truncated"]
say("\n=== PF07 vs PF11 ===")
say(P[P.set.isin(["PF07", "PF11"])][[c for c in cols if c in P]].round(2).to_string(index=False))
say(pd.read_csv(TAB / "x1_pf07_pf11_overlap.csv").round(1).to_string(index=False))

# =================================================== FIGURES
RC = {"F1": "#c0392b", "F2": "#2e86c1", "F3": "#27ae60", "T": "#8e44ad", "TF2": "#8e44ad"}


def repcolor(rep):
    return RC.get(rep, "#7f8c8d")


# ---- Figure 1: phenotype x behaviour heat-map (Calu-3 D1 S24)
cols1 = ["start_free", "start_confined", "start_immobile", "start_directed", "start_restricted", "released|startR", "released|init_confined",
         "released|init_immobile", "mobile_to_restricted|start_mobile", "F>C", "C>I", "I>C", "I>F", "F>C>F", "F>I>F", "I>mob>I", "F>C>I", "C>D>C",
         "entire_immobile", "repeated_immobile", "imm_then_mobile", "imm_then_mobile|any_imm", "ends_while_immobile", "ends_at_movie_end_while_immobile",
         "multiphase(>=4 runs)", "restored|onset", "persist|onset"]
order = sorted(PFS, key=lambda p: (["F1", "F2", "F3", "T", "TF2"].index(REP.loc[p, "representation"]) if REP.loc[p, "representation"] in ["F1", "F2", "F3", "T", "TF2"] else 9, p))
D1 = M[M.population == "D1"].set_index(["phenotype_family_id", "behaviour"])
Z = np.full((len(order), len(cols1)), np.nan); TXT = [[""] * len(cols1) for _ in order]; GREY = np.zeros((len(order), len(cols1)), bool)
for i, p in enumerate(order):
    for j, b in enumerate(cols1):
        if (p, b) not in D1.index:
            GREY[i, j] = True; TXT[i][j] = "n/a"; continue
        r = D1.loc[(p, b)]
        if r.status == "undefined_no_phenotype_denominator":
            GREY[i, j] = True; TXT[i][j] = "n/a"; continue
        if r.status in ("low_support", "behaviour_absent_in_reference") or pd.isna(r.abs_enrichment_eqwell_pp):
            GREY[i, j] = True; TXT[i][j] = "" if pd.isna(r.prevalence_pheno_pooled_pct) else f"{r.prevalence_pheno_pooled_pct:.0f}"; continue
        Z[i, j] = r.abs_enrichment_eqwell_pp
        TXT[i][j] = f"{r.prevalence_pheno_eqwell_pct:.0f}" if r.status == "ok" or r.status == "zero_observed" else ""
fig, ax = plt.subplots(figsize=(18.5, 11.5))
ax.imshow(np.where(GREY, 0.5, 0), cmap="Greys", vmin=0, vmax=3, aspect="auto")
im = ax.imshow(np.ma.masked_invalid(np.clip(Z, -50, 50)), cmap="RdBu_r", vmin=-50, vmax=50, aspect="auto")
for i in range(len(order)):
    for j in range(len(cols1)):
        ax.text(j, i, TXT[i][j], ha="center", va="center", fontsize=6.2, color="#777" if GREY[i, j] else "black")
ax.set_xticks(range(len(cols1))); ax.set_xticklabels(cols1, rotation=60, ha="right", fontsize=7.5)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{p} ({REP.loc[p, 'source_family']}, {REP.loc[p, 'representation']}{', ms' if REP.loc[p, 'analysis'] == 'multi_state' else ''}; n={int(REP.loc[p, 'members_D1'])})" for p in order], fontsize=7.5)
for t, p in zip(ax.get_yticklabels(), order):
    t.set_color(repcolor(REP.loc[p, "representation"]))
for x in (4.5, 8.5, 17.5, 24.5):
    ax.axvline(x, color="black", lw=1.2)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label("enrichment over eligible reference (pp, equal-well; clipped at +-50)")
ax.set_title("Figure 1 - Valid phenotype families (Calu-3 D1 S24) vs direct temporal behaviours.  Number = within-phenotype prevalence (%, equal-well); colour = enrichment vs the family's own eligible reference.\n"
             "Grey = fewer than 15 members in the denominator, or behaviour absent from the reference ('n/a': no member satisfies the conditional denominator).  Row text colour = source representation (red F1, blue F2, green F3, purple T/TF2, grey combined).",
             fontsize=8.5, loc="left")
fig.tight_layout()
fig.savefig(FIG / "fig1_phenotype_behaviour_heatmap.png", dpi=150)
plt.close(fig)

# ---- Figure 2: purity vs coverage
F2B = ["released|startR", "released|init_immobile", "imm_then_mobile", "entire_immobile", "repeated_immobile", "ends_at_movie_end_while_immobile",
       "F>C>F", "I>mob>I", "multiphase(>=4 runs)"]
fig, axs = plt.subplots(3, 3, figsize=(15, 12.5))
EC = {"explicit": "#d35400", "partial": "#f1c40f", "indirect": "#34495e"}
for ax, b in zip(axs.ravel(), F2B):
    x = M[(M.population == "D1") & (M.behaviour == b) & M.support_ok]
    for r in x.itertuples():
        ax.scatter(r.coverage_eqwell_pct, r.prevalence_pheno_eqwell_pct, s=60 if r.source_family == "S24" else 70, marker="o" if r.source_family == "S24" else "^",
                   color=repcolor(r.representation), edgecolor=EC[r.encoding], linewidth=2.0, zorder=3, alpha=0.9)
    for r in x.sort_values("f_eqwell", ascending=False).head(4).itertuples():
        ax.annotate(r.phenotype_family_id, (r.coverage_eqwell_pct, r.prevalence_pheno_eqwell_pct), fontsize=7.5, xytext=(4, 4), textcoords="offset points")
    ref = M[(M.population == "D1") & (M.behaviour == b)].prevalence_ref_eqwell_pct.median()
    ax.axhline(ref, color="#999", ls="--", lw=1); ax.text(99, ref + 1.5, "reference prevalence", fontsize=6.5, color="#777", ha="right")
    ax.set_xlim(-3, 103); ax.set_ylim(-3, 103); ax.set_xlabel("coverage: % of behaviour-positive reference trajectories captured (equal-well)", fontsize=7.5)
    ax.set_ylabel("purity: % of members showing the behaviour (equal-well)", fontsize=7.5)
    ax.set_title(b, fontsize=9, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", color=c, ls="", ms=8, label=l) for l, c in (("F1", RC["F1"]), ("F2", RC["F2"]), ("F3", RC["F3"]), ("T / TF2", RC["T"]), ("combined", "#7f8c8d"))]
h += [Line2D([], [], marker="o", mfc="white", mec=c, mew=2, ls="", ms=8, label=f"{l} encoding") for l, c in EC.items()]
h += [Line2D([], [], marker="o", color="k", ls="", ms=7, label="S24-fitted"), Line2D([], [], marker="^", color="k", ls="", ms=7, label="FULL-fitted")]
fig.legend(handles=h, loc="lower center", ncol=10, fontsize=8, frameon=False)
fig.suptitle("Figure 2 - Behaviour recognition in Calu-3 D1 S24: purity vs coverage per phenotype family (>=15 members, >=2 wells)\n"
             "Ring colour = whether the behaviour is explicitly (orange), partly (yellow) or only indirectly (dark) derivable from the family's feature blocks",
             fontsize=9, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.04, 1, 0.96))
fig.savefig(FIG / "fig2_behaviour_recognition_purity_coverage.png", dpi=150)
plt.close(fig)

# ---- Figure 3: biological agreement, well level
P3 = [("PF13", "released|init_immobile"), ("PF05", "imm_then_mobile"), ("PF06", "entire_immobile"), ("PF07", "ends_at_movie_end_while_immobile"),
      ("PF11", "entire_immobile"), ("PF14", "F>C>F")]
COL = {"Wuhan": "#1f6f8b", "NL63_active": "#4a7c3f", "NL63_inactive": "#8c6ea8", "Omicron": "#b5651d"}
MK = {"D1": "o", "D2": "s", "LLC": "^"}
fig, axs = plt.subplots(2, 3, figsize=(15, 9))
for ax, (pf, bn) in zip(axs.ravel(), P3):
    g = WVd[(WVd.pf == pf) & (WVd.behaviour == bn)].dropna(subset=["share_pct", "beh_ref_pct"])
    for r in g.itertuples():
        ax.scatter(r.share_pct, r.beh_ref_pct, color=COL.get(r.group, "#999"), marker=MK[r.population], s=55, edgecolor="white", zorder=3)
    rho = spearmanr(g.share_pct, g.beh_ref_pct)[0] if len(g) >= 5 else np.nan
    ax.set_title(f"{pf} ({REP.loc[pf, 'source_family']}, {REP.loc[pf, 'representation']}) vs {bn}\nwell-level Spearman = {rho:.2f} (n = {len(g)} wells)", fontsize=8.5, loc="left")
    ax.set_xlabel(f"{pf} share of eligible reference in the well (%)", fontsize=8)
    ax.set_ylabel(f"direct behaviour in same reference (%)", fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
h = [Line2D([], [], marker="o", color=c, ls="", ms=8, label=k.replace("_", " ")) for k, c in COL.items()]
h += [Line2D([], [], marker=m, color="k", ls="", ms=7, label={"D1": "Calu-3 D1 S24", "D2": "Calu-3 D2 S24", "LLC": "LLC-MK2 S20 t0"}[k]) for k, m in MK.items()]
fig.legend(handles=h, loc="lower center", ncol=7, fontsize=8, frameon=False)
fig.suptitle("Figure 3 - Agreement between phenotype prevalence and directly measured behaviour across wells (same data: methodological consistency, not independent validation)", fontsize=9.5, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.04, 1, 0.96))
fig.savefig(FIG / "fig3_biological_agreement.png", dpi=150)
plt.close(fig)
say("\nfigures saved")
LOG.close()
