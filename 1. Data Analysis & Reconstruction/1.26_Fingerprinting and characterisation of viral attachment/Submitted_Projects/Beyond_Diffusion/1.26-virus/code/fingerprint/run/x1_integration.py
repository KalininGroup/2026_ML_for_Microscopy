"""Final integration - cross-reference frozen phenotype assignments with direct
sequence/episode behaviours.  Existing labels, segments and metadata only: no
clustering, PCA, fitting, DC-MSS rerun, feature extraction or spot-level work.
Equal-well weighting for biological comparisons; the well is the replicate unit.
Agreement between a phenotype and a behaviour derived from the same state
sequences is methodological consistency, not independent validation."""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from catalog import fingerprints as FP
from final import common as C
from final import runs as R
from vfpfull.ckpt import Progress

OUT3 = C.CLEANED / "final_fingerprint_sequence_integration_v1"
for sub in ("tables", "figures", "reports", "logs"):
    (OUT3 / sub).mkdir(parents=True, exist_ok=True)
TAB = OUT3 / "tables"
LOG = OUT3 / "logs" / "x1_integration.txt"
LOG.write_text("", encoding="utf-8")
pr = Progress("X1 - phenotype x sequence integration", 8, LOG)
MIN_W, MIN_KR, MIN_NP = 10, 5, 15
INVALID = {"PF15", "PF21", "PF29"}

DF = C.load_eligible()
DF["group"] = C.group_label(DF)
DF["dur_bin"] = DF.dur_bin.astype(str)
DF["cl"] = np.where(DF.cell_line.str.startswith("Calu"), "Calu-3", "LLC")
pm = {"D1": C.pop_mask(DF, "P1_Calu3_D1_S24"), "D2": C.pop_mask(DF, "P4a_Calu3_D2_S24"), "LLC": C.pop_mask(DF, "P5_LLC_D1_S20_t0")}
act = (DF.group == "NL63_active") & (DF.setting == "S20") & (DF.acq_window == "t0") & (
    ((DF.cl == "Calu-3") & (DF.replicate == "D2")) | ((DF.cl == "LLC") & (DF.replicate == "D1")))
POPS = {k: v.reindex(DF.index).fillna(False).to_numpy() for k, v in pm.items()}
POPS["ACT_Calu_S20_t0"] = (act & (DF.cl == "Calu-3")).to_numpy()
POPS["ACT_LLC_S20_t0"] = (act & (DF.cl == "LLC")).to_numpy()
WELL = DF.well_id.to_numpy()
GROUP = DF.group.to_numpy()

# ------------------------------------------------ boundary information and state-sequence flags
seg = R.load_segments(DF.index)
tr_start = seg.groupby("track_id").start_frame.min()
tr_end = seg.groupby("track_id").end_frame.max()
mv_end = seg.groupby("movie_id").end_frame.max()
touch_end = ((DF.movie_id.map(mv_end) - tr_end.reindex(DF.index)) <= 2).to_numpy()


def behaviour_frame(col):
    runs = R.make_runs(seg, col)
    T = R.track_table(runs).reindex(DF.index)
    imm = runs[runs.state == "immobile"].copy()
    imm["right"] = np.where(imm.is_last, "end", np.where(imm.next.isin(R.MOB), "mobile", "confined"))
    imm["left"] = np.where(imm.is_first, "start", np.where(imm.prev.isin(R.MOB), "mobile", "confined"))
    imm["klass"] = np.select([imm.is_first & imm.is_last, imm.is_first, imm.is_last], ["entire", "left_trunc", "right_trunc"], "complete")
    g = imm.assign(post=imm.right == "mobile", endi=imm.right == "end", ent=imm.klass == "entire").groupby("track_id")
    A = g[["post", "endi", "ent"]].any().reindex(DF.index).fillna(False).astype(bool)
    n_imm = g.size().reindex(DF.index).fillna(0)
    has_restr = runs.state.isin(R.RESTRICTED).groupby(runs.track_id).any().reindex(DF.index).fillna(False).astype(bool)
    fs = T.first_state
    b = lambda s: s.fillna(False).astype(bool).to_numpy()
    B = pd.DataFrame(index=DF.index)
    B["d_all"] = True
    B["d_startR"] = b(T.start_restricted); B["d_init_confined"] = (fs == "confined").to_numpy()
    B["d_init_immobile"] = (fs == "immobile").to_numpy(); B["d_start_mobile"] = fs.isin(R.MOB).to_numpy()
    B["d_onset"] = b(T.onset); B["d_any_imm"] = (n_imm > 0).to_numpy()
    for s in ("free", "confined", "immobile", "directed"):
        B[f"f_start_{s}"] = (fs == s).to_numpy()
    B["f_start_restricted"] = b(T.start_restricted)
    B["f_released"] = b(T.released)
    B["f_mob_to_restr"] = has_restr.to_numpy()
    for m in R.MOTIFS:
        B[f"f_{m}"] = b(T[m])
    B["f_entire"] = A.ent.to_numpy()
    B["f_repeated"] = (n_imm >= 2).to_numpy()
    B["f_post_mob"] = A.post.to_numpy()
    B["f_end_imm"] = A.endi.to_numpy()
    B["f_end_imm_movie_end"] = (A.endi.to_numpy() & touch_end)
    B["f_multiphase"] = (T.n_runs >= 4).fillna(False).to_numpy()
    B["f_restored"] = b(T.restored); B["f_persist"] = b(T.persist)
    return B, imm, T


BEHS = ([("start_free", "f_start_free", "d_all"), ("start_confined", "f_start_confined", "d_all"),
         ("start_immobile", "f_start_immobile", "d_all"), ("start_directed", "f_start_directed", "d_all"),
         ("start_restricted", "f_start_restricted", "d_all"),
         ("released|startR", "f_released", "d_startR"), ("released|init_confined", "f_released", "d_init_confined"),
         ("released|init_immobile", "f_released", "d_init_immobile"), ("mobile_to_restricted|start_mobile", "f_mob_to_restr", "d_start_mobile")]
        + [(m, f"f_{m}", "d_all") for m in R.MOTIFS if m != "I>nonI>I"]
        + [("entire_immobile", "f_entire", "d_all"), ("repeated_immobile", "f_repeated", "d_all"),
           ("imm_then_mobile", "f_post_mob", "d_all"), ("imm_then_mobile|any_imm", "f_post_mob", "d_any_imm"),
           ("ends_while_immobile", "f_end_imm", "d_all"), ("ends_at_movie_end_while_immobile", "f_end_imm_movie_end", "d_all"),
           ("multiphase(>=4 runs)", "f_multiphase", "d_all"), ("restored|onset", "f_restored", "d_onset"),
           ("persist|onset", "f_persist", "d_onset")])
NB = len(BEHS)
BNAMES = [b[0] for b in BEHS]
KEY = ["released|startR", "released|init_confined", "released|init_immobile", "entire_immobile", "repeated_immobile",
       "imm_then_mobile", "ends_while_immobile", "ends_at_movie_end_while_immobile", "F>C>F", "I>mob>I", "F>C>I", "C>I",
       "multiphase(>=4 runs)", "start_restricted"]

BF, IMM_F, TT_F = behaviour_frame("class_final")
BD_, IMM_D, TT_D = behaviour_frame("class_dcmss")
FM = np.column_stack([BF[f].to_numpy() for _, f, _ in BEHS])
DM = np.column_stack([BF[d].to_numpy() for _, _, d in BEHS])
FM_d = np.column_stack([BD_[f].to_numpy() for _, f, _ in BEHS])
DM_d = np.column_stack([BD_[d].to_numpy() for _, _, d in BEHS])
pr.step("behaviour flags (final and original DC-MSS)")

# ------------------------------------------------ catalogue and labels
CAT = pd.read_csv(C.OUT / "tables" / "t0_catalogue_corrected.csv", low_memory=False)
CAT = CAT[~CAT.phenotype_family_id.isin(INVALID)].sort_values("phenotype_family_id").reset_index(drop=True)
CAT["cluster"] = CAT.cluster.astype(str)
INV = FP.model_inventory()
assert len(CAT) == 31, len(CAT)


def blocks(rep):
    s = str(rep).replace("+", "")
    return [t for t in re.findall(r"F1|F2|F3|T", s)]


LAB, JC = {}, []
for r in CAT.itertuples():
    path = INV[(INV.family == r.family) & (INV.model_id == r.model_id)].labels_path.iloc[0]
    full = FP.load_labels(path)
    lab = full.reindex(DF.index)
    try:
        num = pd.to_numeric(lab, errors="coerce"); mem = (num == float(r.cluster)).to_numpy()
    except ValueError:
        mem = (lab.astype(str) == r.cluster).to_numpy()
    LAB[r.phenotype_family_id] = (lab.notna().to_numpy(), mem & lab.notna().to_numpy())
    row = {"phenotype_family_id": r.phenotype_family_id, "source_family": r.family, "model_id": r.model_id, "cluster": r.cluster,
           "representation": r.representation, "analysis": r.analysis, "labels_total": len(full),
           "labels_in_eligible": int(full.index.isin(DF.index).sum()), "labels_not_eligible": int((~full.index.isin(DF.index)).sum()),
           "eligible_with_label": int(lab.notna().sum()), "members_total": int(mem.sum()), "duplicated_label_ids": int(full.index.duplicated().sum())}
    for p, m in POPS.items():
        row[f"ref_{p}"] = int((LAB[r.phenotype_family_id][0] & m).sum()); row[f"members_{p}"] = int((LAB[r.phenotype_family_id][1] & m).sum())
    JC.append(row)
JC = pd.DataFrame(JC)
JC.to_csv(TAB / "x1_join_check.csv", index=False)
pr.note(f"join check: label ids not eligible = {int(JC.labels_not_eligible.sum())}; duplicated = {int(JC.duplicated_label_ids.sum())}; families = {len(JC)}")
pr.step("catalogue, labels, join check")


# ------------------------------------------------ core metrics
def per_well(mask, ref, mem, fm, dm):
    wl = pd.unique(WELL[mask])
    nr, kr, npf, kp, gl = [], [], [], [], []
    for w in wl:
        i = mask & (WELL == w)
        n_r = dm[i] & ref[i][:, None]
        nr.append(n_r.sum(0)); kr.append((n_r & fm[i]).sum(0))
        n_p = n_r & mem[i][:, None]
        npf.append(n_p.sum(0)); kp.append((n_p & fm[i]).sum(0)); gl.append(GROUP[i][0])
    return list(wl), gl, np.array(nr), np.array(kr), np.array(npf), np.array(kp)


rows, WCOND = [], []
for r in CAT.itertuples():
    ref, mem = LAB[r.phenotype_family_id]
    for pop, mask in POPS.items():
        if not (ref & mask).any():
            continue
        wl, gl, nr, kr, npf, kp = per_well(mask, ref, mem, FM, DM)
        for j, (bn, _, dn) in enumerate(BEHS):
            n_p, k_p, n_r, k_r = int(npf[:, j].sum()), int(kp[:, j].sum()), int(nr[:, j].sum()), int(kr[:, j].sum())
            ok = npf[:, j] >= MIN_W
            pp_w = np.where(ok, kp[:, j] / np.maximum(npf[:, j], 1), np.nan)
            pr_w = np.where(ok, kr[:, j] / np.maximum(nr[:, j], 1), np.nan)
            okc = ok & (kr[:, j] >= MIN_KR)
            cov_w = np.where(okc, kp[:, j] / np.maximum(kr[:, j], 1), np.nan)
            prev_p = k_p / n_p if n_p else np.nan
            prev_r = k_r / n_r if n_r else np.nan
            status = ("undefined_no_phenotype_denominator" if n_p == 0 else "zero_observed" if k_p == 0 else
                      "low_support" if n_p < MIN_NP else "ok")
            if n_p and k_r == 0:
                status = "behaviour_absent_in_reference"
            eqp, eqr = np.nanmean(pp_w) if ok.any() else np.nan, np.nanmean(pr_w) if ok.any() else np.nan
            cov = np.nanmean(cov_w) if okc.any() else np.nan
            rows.append({"population": pop, "phenotype_family_id": r.phenotype_family_id, "source_family": r.family, "model_id": r.model_id,
                         "cluster": r.cluster, "representation": r.representation, "behaviour": bn, "denominator": dn[2:],
                         "n_phenotype": n_p, "k_phenotype": k_p, "n_reference": n_r, "k_reference": k_r,
                         "prevalence_pheno_pooled_pct": prev_p * 100, "prevalence_ref_pooled_pct": prev_r * 100,
                         "abs_enrichment_pooled_pp": (prev_p - prev_r) * 100 if n_p and n_r else np.nan,
                         "rel_enrichment_pooled": prev_p / prev_r if (n_p and prev_r and prev_r > 0) else np.nan,
                         "purity_pooled_pct": prev_p * 100, "coverage_pooled_pct": k_p / k_r * 100 if k_r > 0 else np.nan,
                         "n_wells_used": int(ok.sum()), "prevalence_pheno_eqwell_pct": eqp * 100, "prevalence_ref_eqwell_pct": eqr * 100,
                         "abs_enrichment_eqwell_pp": (eqp - eqr) * 100 if ok.any() else np.nan,
                         "rel_enrichment_eqwell": eqp / eqr if (ok.any() and eqr > 0) else np.nan,
                         "coverage_eqwell_pct": cov * 100, "n_wells_coverage": int(okc.sum()),
                         "wells_pheno_prev_pct": ";".join(f"{w}:{v*100:.1f}" for w, v in zip(wl, pp_w) if np.isfinite(v)),
                         "status": status})
            for k_, w in enumerate(wl):
                if bn in KEY and npf[k_, j] >= 1:
                    WCOND.append({"population": pop, "phenotype_family_id": r.phenotype_family_id, "behaviour": bn, "well_id": w,
                                  "group": gl[k_], "n_phenotype": int(npf[k_, j]), "k_phenotype": int(kp[k_, j]),
                                  "n_reference": int(nr[k_, j]), "k_reference": int(kr[k_, j])})
MET = pd.DataFrame(rows)
for c in ("purity", "coverage"):
    pass
MET["f_eqwell"] = 2 * MET.prevalence_pheno_eqwell_pct * MET.coverage_eqwell_pct / (MET.prevalence_pheno_eqwell_pct + MET.coverage_eqwell_pct)
MET["f_pooled"] = 2 * MET.purity_pooled_pct * MET.coverage_pooled_pct / (MET.purity_pooled_pct + MET.coverage_pooled_pct)
MET.to_csv(TAB / "x1_phenotype_behaviour_metrics.csv", index=False)
WC = pd.DataFrame(WCOND)
WC.to_csv(TAB / "x1_well_level_phenotype_behaviour.csv", index=False)
pr.step(f"phenotype x behaviour metrics ({len(MET):,} rows)")

# ------------------------------------------------ membership prevalence by condition (equal-well) + direct behaviours by condition
rows = []
for r in CAT.itertuples():
    ref, mem = LAB[r.phenotype_family_id]
    for pop in ("D1", "D2", "LLC"):
        mask = POPS[pop]
        if not (ref & mask).any():
            continue
        t = pd.DataFrame({"well": WELL[mask & ref], "g": GROUP[mask & ref], "m": mem[mask & ref]}).groupby(["well", "g"]).m.agg(["mean", "size"]).reset_index()
        t = t[t["size"] >= MIN_W]
        for g, x in t.groupby("g"):
            rows.append({"population": pop, "phenotype_family_id": r.phenotype_family_id, "group": g, "n_wells": len(x),
                         "n_reference": int(x["size"].sum()), "membership_eqwell_pct": x["mean"].mean() * 100,
                         "wells_pct": ";".join(f"{v*100:.1f}" for v in x["mean"])})
PFC = pd.DataFrame(rows)
PFC.to_csv(TAB / "x1_phenotype_prevalence_by_condition.csv", index=False)
rows = []
for pop in ("D1", "D2", "LLC"):
    mask = POPS[pop]
    wl, gl, nr, kr, _, _ = per_well(mask, np.ones(len(DF), bool), np.zeros(len(DF), bool), FM, DM)
    for k_, w in enumerate(wl):
        for j, bn in enumerate(BNAMES):
            rows.append({"population": pop, "well_id": w, "group": gl[k_], "behaviour": bn, "n_den": int(nr[k_, j]), "k": int(kr[k_, j]),
                         "prev_pct": kr[k_, j] / nr[k_, j] * 100 if nr[k_, j] else np.nan})
DIR = pd.DataFrame(rows)
DIR.to_csv(TAB / "x1_direct_behaviour_by_well.csv", index=False)
# within-phenotype behaviour by condition (key behaviours)
rows = []
if len(WC):
    w = WC.groupby(["population", "phenotype_family_id", "behaviour", "group"]).apply(
        lambda x: pd.Series({"n_wells": int((x.n_phenotype >= MIN_W).sum()), "n_phenotype": int(x.n_phenotype.sum()),
                             "k_phenotype": int(x.k_phenotype.sum()),
                             "eqwell_prev_pct": (x[x.n_phenotype >= MIN_W].k_phenotype / x[x.n_phenotype >= MIN_W].n_phenotype).mean() * 100
                             if (x.n_phenotype >= MIN_W).any() else np.nan})).reset_index()
    w.to_csv(TAB / "x1_within_phenotype_behaviour_by_condition.csv", index=False)
pr.step("condition tables")

# ------------------------------------------------ immobile-episode durations by phenotype
imm = IMM_F.join(DF[["well_id"]], on="track_id")
imm["klass2"] = np.where(imm.klass == "complete", "complete", "boundary_truncated")
pos = pd.Series(np.arange(len(DF)), index=DF.index)
imm["ix"] = imm.track_id.map(pos).to_numpy()
rows = []
for r in CAT.itertuples():
    ref, mem = LAB[r.phenotype_family_id]
    for pop, mask in POPS.items():
        if not (ref & mask).any():
            continue
        e = imm[mask[imm.ix] & ref[imm.ix]]
        for k2 in ("complete", "boundary_truncated"):
            ek = e[e.klass2 == k2]
            ep = ek[mem[ek.ix]]
            def eqmed(x):
                g = x.groupby("well_id").dur.agg(["median", "size"])
                g = g[g["size"] >= 5]
                return (g["median"].mean(), len(g)) if len(g) else (np.nan, 0)
            m_p, w_p = eqmed(ep); m_r, w_r = eqmed(ek)
            rows.append({"population": pop, "phenotype_family_id": r.phenotype_family_id, "episode_class": k2, "n_episodes_pheno": len(ep),
                         "median_s_pooled_pheno": ep.dur.median() if len(ep) else np.nan, "median_s_eqwell_pheno": m_p, "n_wells_pheno": w_p,
                         "n_episodes_ref": len(ek), "median_s_pooled_ref": ek.dur.median() if len(ek) else np.nan,
                         "median_s_eqwell_ref": m_r, "n_wells_ref": w_r})
pd.DataFrame(rows).to_csv(TAB / "x1_episode_duration_by_phenotype.csv", index=False)
pr.step("episode durations by phenotype")

# ------------------------------------------------ sensitivity: original DC-MSS and duration-matched enrichment (pooled over wells)
rows = []
bidx = {b: i for i, b in enumerate(BNAMES)}
dur_bin = DF.dur_bin.to_numpy()
for r in CAT.itertuples():
    ref, mem = LAB[r.phenotype_family_id]
    for pop in ("D1", "D2", "LLC"):
        mask = POPS[pop]
        if not (ref & mask).any():
            continue
        for bn in KEY:
            j = bidx[bn]
            out = {"population": pop, "phenotype_family_id": r.phenotype_family_id, "behaviour": bn}
            for tag, fm, dm in (("final", FM, DM), ("dcmss", FM_d, DM_d)):
                d = dm[:, j] & ref & mask
                p = d & mem
                kp, npp, kr, nrr = (p & fm[:, j]).sum(), p.sum(), (d & fm[:, j]).sum(), d.sum()
                out.update({f"{tag}_n_pheno": int(npp), f"{tag}_k_pheno": int(kp), f"{tag}_purity_pct": kp / npp * 100 if npp else np.nan,
                            f"{tag}_coverage_pct": kp / kr * 100 if kr else np.nan,
                            f"{tag}_enrich_pp": (kp / npp - kr / nrr) * 100 if (npp and nrr) else np.nan})
            d = DM[:, j] & ref & mask
            wsum, used, diff = 0.0, 0, 0.0
            tot_p = (d & mem).sum()
            for s in C.DUR_LABELS:
                sm = d & (dur_bin == s)
                np_, nr_ = (sm & mem).sum(), sm.sum()
                if np_ >= MIN_W and nr_ >= MIN_W:
                    w = np_
                    diff += w * ((sm & mem & FM[:, j]).sum() / np_ - (sm & FM[:, j]).sum() / nr_)
                    wsum += w; used += 1
            out.update({"duration_matched_enrich_pp": diff / wsum * 100 if wsum else np.nan, "duration_matched_strata_used": used,
                        "duration_matched_share_of_members": wsum / tot_p if tot_p else np.nan})
            rows.append(out)
pd.DataFrame(rows).to_csv(TAB / "x1_sensitivity_dcmss_and_duration.csv", index=False)
pr.step("sensitivity (original DC-MSS, duration-matched)")

# ------------------------------------------------ PF07 vs PF11 (distinct forms of observed immobility)
ref7, m7 = LAB["PF07"]; ref11, m11 = LAB["PF11"]
PHYS = ["D_effective_100ms", "alpha_nonnegative", "radius_gyration_um", "asymmetry_wagner", "trajectory_complexity_index",
        "displacement_autocorr_normalized", "duration_s", "gap_fraction", "n_spots", "time_frac_immobile", "time_frac_confined",
        "switching_rate_per_s", "longest_run_fraction"]
PHYS = [c for c in PHYS if c in DF.columns]
rows, ov = [], []
for pop in ("D1", "D2"):
    mask = POPS[pop] & ref7 & ref11
    ov.append({"population": pop, "n_ref_both_labelled": int(mask.sum()), "PF07": int((mask & m7).sum()), "PF11": int((mask & m11).sum()),
               "both": int((mask & m7 & m11).sum()), "P(PF11|PF07)_pct": (mask & m7 & m11).sum() / max((mask & m7).sum(), 1) * 100,
               "P(PF07|PF11)_pct": (mask & m7 & m11).sum() / max((mask & m11).sum(), 1) * 100})
    sets = {"PF07": mask & m7, "PF11": mask & m11, "neither": mask & ~m7 & ~m11}
    for strat in ["all"] + C.DUR_LABELS:
        sm = mask if strat == "all" else mask & (dur_bin == strat)
        for sname, s in sets.items():
            ss = s & sm
            if ss.sum() < MIN_W:
                continue
            cols = {}
            for j, (bn, f, d) in enumerate(BEHS):
                if bn in KEY + ["start_immobile", "start_free", "released|startR"] or True:
                    dd = ss & DM[:, j]
                    cols[bn + "_pct"] = (dd & FM[:, j]).sum() / dd.sum() * 100 if dd.sum() else np.nan
                    cols[bn + "_n_den"] = int(dd.sum())
            pc = {}
            for c in PHYS:
                v = pd.DataFrame({"w": WELL[ss], "v": DF[c].to_numpy()[ss]})
                g = v.groupby("w").v.agg(["median", "size"]); g = g[g["size"] >= MIN_W]
                pc["med_" + c] = g["median"].mean() if len(g) else np.nan
            e = IMM_F[IMM_F.track_id.map(pos).map(lambda x: bool(ss[x]))]
            for k2 in ("complete", "boundary_truncated"):
                ek = e[(e.klass == "complete") if k2 == "complete" else (e.klass != "complete")]
                pc[f"episode_median_s_{k2}"] = ek.dur.median() if len(ek) else np.nan
                pc[f"n_episodes_{k2}"] = len(ek)
            rows.append({"population": pop, "stratum": strat, "set": sname, "n_trajectories": int(ss.sum()),
                         "n_wells": int(pd.Series(WELL[ss]).value_counts().ge(MIN_W).sum()), **cols, **pc})
pd.DataFrame(rows).to_csv(TAB / "x1_pf07_vs_pf11.csv", index=False)
pd.DataFrame(ov).to_csv(TAB / "x1_pf07_pf11_overlap.csv", index=False)
pr.step("PF07 vs PF11")

# ------------------------------------------------ time-course contribution (t0 -> 30 min), same wells
TC = pd.read_csv(OUT3.parent / "final_interaction_patterns_v1" / "tables" / "w1_time_course_within_wells.csv")
occ = DF.time_frac_immobile.to_numpy()
rows = []
for r in CAT.itertuples():
    ref, mem = LAB[r.phenotype_family_id]
    for w, g in TC.groupby("well_id"):
        if not {"t0", "30min"}.issubset(set(g.window)):
            continue
        res = {}
        for win in ("t0", "30min"):
            i = (WELL == w) & (DF.acq_window.to_numpy() == win) & ref
            if i.sum() < MIN_W:
                res = None; break
            res[win] = {"n_ref": int(i.sum()), "share": mem[i].mean(), "occ_in": occ[i & mem].mean() if (i & mem).any() else 0.0,
                        "occ_ref": occ[i].mean(), "contrib": (mem[i] * np.nan_to_num(occ[i])).mean(), "dur": np.median(DF.duration_s.to_numpy()[i])}
        if res is None:
            continue
        rows.append({"phenotype_family_id": r.phenotype_family_id, "source_family": r.family, "analysis": r.analysis, "well_id": w,
                     "group": g.condition.iloc[0], "setting": g.setting.iloc[0], "n_ref_t0": res["t0"]["n_ref"], "n_ref_30": res["30min"]["n_ref"],
                     "share_t0_pct": res["t0"]["share"] * 100, "share_30_pct": res["30min"]["share"] * 100,
                     "occ_in_phenotype_t0": res["t0"]["occ_in"], "occ_in_phenotype_30": res["30min"]["occ_in"],
                     "occ_ref_t0": res["t0"]["occ_ref"], "occ_ref_30": res["30min"]["occ_ref"],
                     "contribution_t0": res["t0"]["contrib"], "contribution_30": res["30min"]["contrib"],
                     "delta_contribution": res["30min"]["contrib"] - res["t0"]["contrib"],
                     "delta_total_occ": res["30min"]["occ_ref"] - res["t0"]["occ_ref"],
                     "median_dur_t0": res["t0"]["dur"], "median_dur_30": res["30min"]["dur"]})
pd.DataFrame(rows).to_csv(TAB / "x1_time_course_contribution.csv", index=False)
fl = BF.copy()
for c in ("well_id", "group", "dur_bin", "setting", "acq_window", "replicate", "cl", "duration_s", "time_frac_immobile"):
    fl[c] = DF[c].to_numpy()
for pf, (rf, mm) in LAB.items():
    fl[f"ref_{pf}"] = rf; fl[f"mem_{pf}"] = mm
fl.to_parquet(TAB / "x1_trajectory_flags.parquet")
pr.step("time-course contribution and trajectory flag table")
pr.finish("done")
print("OK", len(MET), "metric rows;", "status counts:", MET.status.value_counts().to_dict())
