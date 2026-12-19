"""Task 0 (catalogue corrections) and Task 1 (targeted biological validation).

Reads the saved catalogue, the per-well prevalence tables and the metadata.
Nothing is refitted and the catalogue is not rebuilt: corrections are written
as new files in the final output directory; the originals are left untouched.

Evidence classes (rules fixed here, applied identically to every claim):

  replicated                same sign as the primary population in >=2
                            populations, each with >=2 wells per side and
                            complete well separation, and NO sign reversal in
                            any adequately supported population
  partially supported       same sign in >=1 other population but separation or
                            support is incomplete there, with no reversal in an
                            adequately supported population
  contradicted              sign REVERSES in a population with >=2 wells per
                            side
  structurally unavailable  no second population exists for this model (e.g.
                            an S24-fitted model has no labels on LLC-MK2) or
                            the other side of the contrast is absent
  single population only    primary population supports it but no other
                            population was evaluable

Wuhan, Omicron and the NL63 conditions were compared descriptively.  No
trajectory-level hypothesis test is used; the replicate unit is the well.
FULL-model comparisons are NOT held-out validation: those models were fitted
on these very populations.
"""
from __future__ import annotations

import sys
import time
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from final import common as C
from vfpfull.ckpt import Progress

TAB = C.OUT / "tables"
CAT_T = C.CAT_DIR / "tables"
LOG = C.OUT / "logs" / "v1_evidence.txt"
LOG.write_text("", encoding="utf-8")
pr = Progress("Final 1 - catalogue corrections and targeted validation", 5, LOG)

PRIORITY = ["PF01", "PF03", "PF06", "PF10", "PF11", "PF20", "PF07", "PF12",
            "PF30", "PF08", "PF09", "PF13", "PF18", "PF28", "PF25", "PF26",
            "PF32", "PF33"]
ORDER = ["Wuhan", "Omicron", "NL63_active", "NL63_inactive"]
POPS = ["P1_Calu3_D1_S24", "P2_Calu3_D1_S24_t0", "P4a_Calu3_D2_S24",
        "P5_LLC_D1_S20_t0", "P3_Calu3_D2_all_settings", "P4b_Calu3_D2_S20",
        "P5b_LLC_D1_S20"]
MAIN = ["P1_Calu3_D1_S24", "P4a_Calu3_D2_S24", "P5_LLC_D1_S20_t0"]
KEY = ["family", "model_id", "analysis", "cluster"]

CAT = pd.read_csv(CAT_T / "phenotype_catalogue.csv", low_memory=False)
CAT["cluster"] = CAT.cluster.astype(str)
MEM = pd.read_csv(CAT_T / "phenotype_family_membership.csv", low_memory=False)
MEM["cluster"] = MEM.cluster.astype(str)
WELL = pd.read_parquet(CAT_T / "cluster_prevalence_by_well.parquet")
WELL["cluster"] = WELL.cluster.astype(str)

# ===================================================================== TASK 0
# 0a. HDBSCAN noise
is_hdb = CAT.model_id.str.contains("hdbscan")
CAT["is_hdbscan_noise_label"] = is_hdb & (CAT.cluster == "-1")
MEM["is_hdbscan_noise_label"] = MEM.model_id.str.contains("hdbscan") & (MEM.cluster == "-1")
noise_rows = CAT[CAT.is_hdbscan_noise_label]
fam_noise = (MEM.groupby("phenotype_family_id")
             .agg(n_members=("cluster", "size"),
                  n_noise_members=("is_hdbscan_noise_label", "sum")).reset_index())
fam_noise["all_members_noise"] = fam_noise.n_members == fam_noise.n_noise_members
fam_noise["surviving_non_noise_members"] = fam_noise.n_members - fam_noise.n_noise_members

CAT["final_shortlist_status"] = np.where(
    CAT.is_hdbscan_noise_label,
    "EXCLUDED - representative is HDBSCAN noise (label -1)", "retained")
CAT = CAT.merge(fam_noise[["phenotype_family_id", "n_noise_members",
                           "all_members_noise", "surviving_non_noise_members"]],
                on="phenotype_family_id", how="left")

# 0b. wording corrections (observation duration; state reversal)
def reword(s):
    if not isinstance(s, str):
        return s
    for a, b in (("long-lived", "long-observed"), ("short-lived", "short-observed"),
                 ("medium-duration", "medium-observation"),
                 ("directional reversals", "state reversals (A->B->A; not a geometric direction reversal)"),
                 ("directional reversal", "state reversal (A->B->A; not a geometric direction reversal)")):
        s = s.replace(a, b)
    return s

CORR = CAT.copy()
for col in ("descriptive_motion_label", "phenotype_name", "reference_behaviours",
            "naming_evidence", "literature_informed_name"):
    if col in CORR.columns:
        CORR[col] = CORR[col].map(reword)
CORR.to_csv(TAB / "t0_catalogue_corrected.csv", index=False)

changed = {c: int((CAT[c].astype(str) != CORR[c].astype(str)).sum())
           for c in ("descriptive_motion_label", "phenotype_name",
                     "reference_behaviours", "naming_evidence") if c in CAT.columns}

pr.note("\nTASK 0 - HDBSCAN NOISE\n"
        + noise_rows[["phenotype_family_id", "family", "model_id", "cluster",
                      "n_trajectories", "family_size"]].to_string(index=False)
        + "\n\nfamily membership affected:\n"
        + fam_noise[fam_noise.n_noise_members > 0].to_string(index=False)
        + f"\n\nrows reworded in the corrected copy: {changed}")

# 0c. Denominator audit for the priority representatives
meta = C.load_eligible()
meta["group"] = C.group_label(meta)
rows = []
for r in CAT[CAT.phenotype_family_id.isin(PRIORITY)].itertuples(index=False):
    w = WELL[(WELL.family == r.family) & (WELL.model_id == r.model_id)
             & (WELL.cluster == r.cluster)]
    for pk in POPS:
        d = w[w.population == pk]
        if d.empty:
            continue
        for grp, g in d.groupby("group"):
            m = meta[C.pop_mask(meta, pk) & (meta.group == grp)]
            rows.append({
                "phenotype_family_id": r.phenotype_family_id,
                "analysis": r.analysis, "family": r.family,
                "population": pk, "condition": grp,
                "denominator_labelled": int(g.denominator_labelled.sum()),
                "denominator_parent": int(g.denominator_parent.sum()),
                "n_all_trajectories_metadata": len(m),
                "n_multistate_metadata": int(m.multistate.sum()),
                "parent_equals_metadata": int(g.denominator_parent.sum()) == len(m),
                "labelled_equals_multistate_metadata": (
                    int(g.denominator_labelled.sum()) == int(m.multistate.sum())
                    if r.analysis == "multi_state" else np.nan),
                "labelled_over_parent": g.denominator_labelled.sum()
                / max(g.denominator_parent.sum(), 1)})
DEN = pd.DataFrame(rows)
DEN.to_csv(TAB / "t0_denominator_audit.csv", index=False)
bad_parent = DEN[~DEN.parent_equals_metadata]
bad_lab = DEN[(DEN.analysis == "multi_state")
              & (DEN.labelled_equals_multistate_metadata == False)]  # noqa: E712
pr.note("\nTASK 0 - DENOMINATOR AUDIT (priority representatives)\n"
        f"parent denominator == eligible-metadata trajectory count: "
        f"{int(DEN.parent_equals_metadata.sum())}/{len(DEN)} rows\n"
        f"multi-state models: labelled denominator == metadata multi-state "
        f"count: {int((DEN[DEN.analysis=='multi_state'].labelled_equals_multistate_metadata==True).sum())}"  # noqa: E712
        f"/{int((DEN.analysis=='multi_state').sum())} rows\n"
        f"global models: labelled/parent ratio range "
        f"{DEN[DEN.analysis=='global'].labelled_over_parent.min():.4f}-"
        f"{DEN[DEN.analysis=='global'].labelled_over_parent.max():.4f}\n"
        + (f"MISMATCHES (parent):\n{bad_parent.head(10).to_string(index=False)}\n"
           if len(bad_parent) else "")
        + (f"MISMATCHES (multi-state labelled):\n{bad_lab.head(10).to_string(index=False)}\n"
           if len(bad_lab) else ""))
pr.step("task 0")

# ===================================================================== TASK 1
# ---- long table: every priority family x population x condition, both
# prevalence types, with individual wells
cells = []
for r in CAT[CAT.phenotype_family_id.isin(PRIORITY)].itertuples(index=False):
    w = WELL[(WELL.family == r.family) & (WELL.model_id == r.model_id)
             & (WELL.cluster == r.cluster)]
    for (pk, grp), g in w.groupby(["population", "group"]):
        if pk not in POPS:
            continue
        cells.append({
            "phenotype_family_id": r.phenotype_family_id,
            "analysis": r.analysis, "model_family": r.family,
            "model_id": r.model_id, "cluster": r.cluster,
            "population": pk, "condition": grp,
            "n_wells": g.well_id.nunique(),
            "n_movies": int(g.n_movies.sum()),
            "n_phenotype_trajectories": int(g.n.sum()),
            "denominator_labelled": int(g.denominator_labelled.sum()),
            "denominator_parent": int(g.denominator_parent.sum()),
            "conditional_eqwell": g.p_conditional.mean(),
            "unconditional_eqwell": g.p_unconditional.mean(),
            "conditional_wells": ";".join(f"{x:.4f}" for x in g.p_conditional),
            "unconditional_wells": ";".join(f"{x:.4f}" for x in g.p_unconditional),
            "conditional_well_sd": g.p_conditional.std(ddof=1),
            "well_ids": ";".join(g.well_id)})
CELLS = pd.DataFrame(cells)
CELLS.to_csv(TAB / "t1_priority_family_prevalence.csv", index=False)

# ---- all pairwise contrasts, both prevalence types
prs = []
for r in CAT[CAT.phenotype_family_id.isin(PRIORITY)].itertuples(index=False):
    w = WELL[(WELL.family == r.family) & (WELL.model_id == r.model_id)
             & (WELL.cluster == r.cluster)]
    for pk in POPS:
        d = w[w.population == pk]
        if d.empty:
            continue
        conds = [c for c in ORDER if c in set(d.group)]
        for a, b in combinations(conds, 2):
            for ptype, col in (("conditional", "p_conditional"),
                               ("unconditional", "p_unconditional")):
                if r.analysis == "global" and ptype == "unconditional":
                    continue
                res = C.pair_contrast(d, a, b, col)
                if not res["available"]:
                    continue
                na = int(d[d.group == a].n.sum())
                nb = int(d[d.group == b].n.sum())
                ma = res["mean_a"]; mb = res["mean_b"]
                ratio = ma / mb if mb >= 0.005 else np.nan
                prs.append({
                    "phenotype_family_id": r.phenotype_family_id,
                    "analysis": r.analysis, "model_family": r.family,
                    "population": pk, "prevalence_type": ptype,
                    "n_pheno_traj_a": na, "n_pheno_traj_b": nb,
                    "n_movies_a": int(d[d.group == a].n_movies.sum()),
                    "n_movies_b": int(d[d.group == b].n_movies.sum()),
                    "diff_pp": res["diff"] * 100,
                    "relative_enrichment_a_over_b": ratio,
                    "relative_enrichment_meaningful": bool(mb >= 0.005),
                    "population_matched": bool(C.POPULATIONS[pk]["matched"]),
                    **res})
PAIRS = pd.DataFrame(prs)
PAIRS.to_csv(TAB / "t1_pairwise_contrasts_all.csv", index=False)
pr.note(f"\nTASK 1 - {len(PAIRS):,} pairwise contrast rows for "
        f"{len(PRIORITY)} priority families")
pr.step("pairwise contrasts")

# ---- the six claims, verified
def get(pf, pk, a, b, ptype="conditional"):
    t = PAIRS[(PAIRS.phenotype_family_id == pf) & (PAIRS.population == pk)
              & (PAIRS.a == a) & (PAIRS.b == b) & (PAIRS.prevalence_type == ptype)]
    if t.empty:
        t2 = PAIRS[(PAIRS.phenotype_family_id == pf) & (PAIRS.population == pk)
                   & (PAIRS.a == b) & (PAIRS.b == a)
                   & (PAIRS.prevalence_type == ptype)]
        if t2.empty:
            return None
        r = t2.iloc[0].copy()
        r["diff_pp"] = -r["diff_pp"]
        r["diff"] = -r["diff"]
        r["a"], r["b"] = a, b
        r["mean_a"], r["mean_b"] = t2.iloc[0].mean_b, t2.iloc[0].mean_a
        r["n_wells_a"], r["n_wells_b"] = t2.iloc[0].n_wells_b, t2.iloc[0].n_wells_a
        r["n_pheno_traj_a"], r["n_pheno_traj_b"] = (t2.iloc[0].n_pheno_traj_b,
                                                     t2.iloc[0].n_pheno_traj_a)
        r["diff_over_pooled_well_sd"] = -r["diff_over_pooled_well_sd"]
        return r
    return t.iloc[0]

def fmt(r):
    if r is None:
        return "n/a"
    sd = r.get("diff_over_pooled_well_sd")
    return (f"{r['diff_pp']:+.2f} pp (a={r['mean_a']*100:.2f}, b={r['mean_b']*100:.2f}; "
            f"wells {int(r['n_wells_a'])}/{int(r['n_wells_b'])}; sep="
            f"{'Y' if r['complete_well_separation'] else 'N'}"
            f"{'' if pd.isna(sd) else f'; d/sd={sd:+.2f}'})")

claims = []
lines = ["\nTASK 1 - VERIFICATION OF THE SIX CLAIMS FROM THE EXTERNAL REVIEW\n"]
lines.append("1. PF11 inactive NL63 - Wuhan (expected +12.66 / +6.76 / +11.92 pp, complete separation)")
for pk in MAIN + ["P2_Calu3_D1_S24_t0"]:
    lines.append(f"   {pk:22s} {fmt(get('PF11', pk, 'NL63_inactive', 'Wuhan'))}")
lines.append("   PF11 inactive - active (expected +6.28 / +5.87 / +4.62; D1 t0 +2.39)")
for pk in MAIN + ["P2_Calu3_D1_S24_t0"]:
    lines.append(f"   {pk:22s} {fmt(get('PF11', pk, 'NL63_inactive', 'NL63_active'))}")
lines.append("2. PF10 conditional ordering and unconditional inactive-Wuhan")
for pk in MAIN:
    lines.append(f"   {pk:22s} cond   {fmt(get('PF10', pk, 'NL63_inactive', 'Wuhan'))}")
    lines.append(f"   {'':22s} uncond {fmt(get('PF10', pk, 'NL63_inactive', 'Wuhan', 'unconditional'))}")
    c = CELLS[(CELLS.phenotype_family_id == 'PF10') & (CELLS.population == pk)]
    lines.append("   " + " | ".join(f"{x.condition}={x.conditional_eqwell*100:.2f}"
                                    for x in c.itertuples()))
lines.append("3. PF07 Wuhan - inactive NL63 (S24 model: D1, D2 only)")
for pk in ("P1_Calu3_D1_S24", "P4a_Calu3_D2_S24", "P2_Calu3_D1_S24_t0"):
    lines.append(f"   {pk:22s} {fmt(get('PF07', pk, 'Wuhan', 'NL63_inactive'))}")
lines.append("4. PF30 observed counts per condition (non-exclusivity)")
c = CELLS[CELLS.phenotype_family_id == "PF30"]
for pk in MAIN:
    cc = c[c.population == pk]
    lines.append(f"   {pk:22s} " + " | ".join(
        f"{x.condition}: n={x.n_phenotype_trajectories} cond={x.conditional_eqwell*100:.2f}%"
        for x in cc.itertuples()))
lines.append("5. PF25 Omicron - Wuhan, D1 S24 versus D1 S24 t0 (expected +2.86 -> +1.33)")
for pk in ("P1_Calu3_D1_S24", "P2_Calu3_D1_S24_t0"):
    lines.append(f"   {pk:22s} {fmt(get('PF25', pk, 'Omicron', 'Wuhan'))}")
lines.append("6. PF09 active - inactive, conditional")
for pk in ("P1_Calu3_D1_S24", "P4a_Calu3_D2_S24"):
    lines.append(f"   {pk:22s} {fmt(get('PF09', pk, 'NL63_active', 'NL63_inactive'))}")
    cc = CELLS[(CELLS.phenotype_family_id == "PF09") & (CELLS.population == pk)
               & (CELLS.condition == "NL63_active")]
    for x in cc.itertuples():
        lines.append(f"   {'':22s} active-NL63 phenotype trajectories={x.n_phenotype_trajectories} "
                     f"of {x.denominator_labelled} multi-state, wells={x.n_wells}")
pr.note("\n".join(lines))
pr.step("claim verification")


# ---- evidence classification for every priority family
# Two contrasts are evaluated per family:
#   (a) the catalogue's own top-vs-bottom condition in the primary population.
#       That pair was SELECTED on D1 S24, so D1 is not independent evidence for
#       it; the D2 / LLC / D2-S20 populations are the replication test.
#   (b) the pair named in the review claims, where different.
CLAIM_PAIR = {
    "PF07": ("Wuhan", "NL63_inactive"), "PF09": ("NL63_active", "NL63_inactive"),
    "PF10": ("NL63_inactive", "Wuhan"), "PF11": ("NL63_inactive", "Wuhan"),
    "PF25": ("Omicron", "Wuhan"), "PF30": ("Wuhan", "NL63_active"),
    "PF08": ("Wuhan", "NL63_inactive"), "PF20": ("NL63_inactive", "Wuhan"),
}
OTHER = ["P4a_Calu3_D2_S24", "P5_LLC_D1_S20_t0", "P4b_Calu3_D2_S20"]
SHORT = {"P1_Calu3_D1_S24": "D1", "P4a_Calu3_D2_S24": "D2",
         "P5_LLC_D1_S20_t0": "LLC", "P4b_Calu3_D2_S20": "D2S20"}
MIN_PHENO = 5     # phenotype trajectories on the smaller side


def adequate(r):
    return (r is not None and r["n_wells_a"] >= 2 and r["n_wells_b"] >= 2
            and min(r["n_pheno_traj_a"], r["n_pheno_traj_b"]) >= MIN_PHENO)


def classify(pf, a, b, ptype, fam_model_family):
    prim = get(pf, "P1_Calu3_D1_S24", a, b, ptype)
    if prim is None:
        return "primary population not evaluable", None, {}
    sgn = np.sign(prim["diff_pp"])
    res = {pk: get(pf, pk, a, b, ptype) for pk in OTHER}
    avail = {pk: r for pk, r in res.items() if r is not None}
    if not avail:
        why = ("S24-fitted model: no labels outside S24 populations"
               if fam_model_family == "S24" else
               "comparator condition absent from every other population")
        return f"structurally unavailable ({why})", prim, res
    same = {pk: r for pk, r in avail.items() if np.sign(r["diff_pp"]) == sgn}
    rev_ok = {pk: r for pk, r in avail.items()
              if np.sign(r["diff_pp"]) != sgn and adequate(r)}
    rev_weak = {pk: r for pk, r in avail.items()
                if np.sign(r["diff_pp"]) != sgn and not adequate(r)}
    strong = {pk: r for pk, r in same.items()
              if adequate(r) and r["complete_well_separation"]}
    if rev_ok:
        return "contradicted (sign reverses where adequately supported)", prim, res
    if adequate(prim) and prim["complete_well_separation"] and strong and not rev_weak:
        return "replicated", prim, res
    if same:
        return "partially supported", prim, res
    return "partially supported (only weakly supported reversal elsewhere)", prim, res


ev = []
for pf in PRIORITY:
    fam = CAT[CAT.phenotype_family_id == pf].iloc[0]
    pairs_to_do = []
    if isinstance(fam.top_condition, str) and isinstance(fam.bottom_condition, str):
        pairs_to_do.append((fam.top_condition, fam.bottom_condition,
                            "catalogue top-vs-bottom (selected on D1 S24)"))
    if pf in CLAIM_PAIR:
        a, b = CLAIM_PAIR[pf]
        if (a, b) not in [(p[0], p[1]) for p in pairs_to_do]:
            pairs_to_do.append((a, b, "pair named in external review"))
        else:
            pairs_to_do = [(p[0], p[1], p[2] + " = pair named in external review")
                           if (p[0], p[1]) == (a, b) else p for p in pairs_to_do]
    if not pairs_to_do:   # no top/bottom recorded: use NL63 inactive vs Wuhan
        pairs_to_do.append(("NL63_inactive", "Wuhan", "default pair"))
    for a, b, src in pairs_to_do:
        for pt in (("conditional", "unconditional") if fam.analysis == "multi_state"
                   else ("conditional",)):
            cls, prim, res = classify(pf, a, b, pt, fam.family)
            d = {"phenotype_family_id": pf, "phenotype_name": fam.phenotype_name,
                 "model": f"{fam.family}/{fam.model_id}/{fam.cluster}",
                 "analysis": fam.analysis, "contrast": f"{a} - {b}",
                 "contrast_source": src,
                 "prevalence_type": ("global" if fam.analysis == "global" else pt),
                 "evidence_class": cls}
            allr = {"P1_Calu3_D1_S24": prim, **res}
            for pk, r in allr.items():
                s = SHORT[pk]
                d[f"{s}_diff_pp"] = None if r is None else r["diff_pp"]
                d[f"{s}_sep"] = None if r is None else bool(r["complete_well_separation"])
                d[f"{s}_wells"] = None if r is None else f"{int(r['n_wells_a'])}/{int(r['n_wells_b'])}"
                d[f"{s}_n_pheno"] = None if r is None else f"{int(r['n_pheno_traj_a'])}/{int(r['n_pheno_traj_b'])}"
                d[f"{s}_d_over_sd"] = None if r is None else r["diff_over_pooled_well_sd"]
            r2 = get(pf, "P2_Calu3_D1_S24_t0", a, b, pt)
            d["D1t0_diff_pp"] = None if r2 is None else r2["diff_pp"]
            d["D1t0_wells"] = (None if r2 is None
                               else f"{int(r2['n_wells_a'])}/{int(r2['n_wells_b'])}")
            d["model_scope_note"] = (
                "FULL model: fitted on these populations - NOT held-out validation"
                if fam.family == "FULL"
                else "S24 model: labels exist only for S24 trajectories")
            d["noise_representative"] = bool(fam.is_hdbscan_noise_label)
            ev.append(d)
EV = pd.DataFrame(ev)
EV.to_csv(TAB / "t1_evidence_table.csv", index=False)
show = ["phenotype_family_id", "analysis", "prevalence_type", "contrast",
        "D1_diff_pp", "D1_sep", "D2_diff_pp", "D2_sep", "LLC_diff_pp", "LLC_sep",
        "D2S20_diff_pp", "D1t0_diff_pp", "evidence_class"]
pr.note("\nTASK 1 - EVIDENCE TABLE (adequate support = >=2 wells per side and "
        f">={MIN_PHENO} phenotype trajectories on the smaller side)\n"
        + EV[show].round(2).to_string(index=False))
pr.step("evidence table")
pr.finish(str(TAB))
