"""Task 5 - NL63-active across cell lines (Calu-3 D2 S20 vs LLC-MK2 D1 S20).

Cell line is confounded with experimental session (Calu-3 D2 vs LLC D1) and
with sample preparation; the two are never pooled and no isolated cell-line
effect is claimed.  Cluster labels are FROZEN FULL-model labels, so these
labels were learned on these very populations (not held-out).

Question: do the PF10 / PF30 / PF33 / PF18 cell-line contrasts that appear in
the catalogue's cross-cell-line population (all windows) persist when restricted
to the t0 window and when observation duration is controlled?
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from catalog import fingerprints as FP
from final import common as C
from vfpfull.ckpt import Progress

TAB = C.OUT / "tables"
FIG = C.OUT / "figures"
LOG = C.OUT / "logs" / "v5_crosscell.txt"
LOG.write_text("", encoding="utf-8")
pr = Progress("Final 5 - NL63-active cross-cell-line", 4, LOG)

MIN_DEN = 10
FAMS = ["PF10", "PF30", "PF33", "PF18"]
STRATA = [("<1 s", 0.0, 1.0), ("1-2 s", 1.0, 2.0), (">=2 s", 2.0, np.inf)]

DF = C.load_eligible()
DF["group"] = C.group_label(DF)
DF["multistate"] = DF.multistate.astype(bool)
CAT = pd.read_csv(TAB / "t0_catalogue_corrected.csv", low_memory=False)
CAT["cluster"] = CAT.cluster.astype(str)
INV = FP.model_inventory()
for pf in FAMS:
    r = CAT[CAT.phenotype_family_id == pf].iloc[0]
    path = INV[(INV.family == r.family) & (INV.model_id == r.model_id)].labels_path.iloc[0]
    lab = FP.load_labels(path).reindex(DF.index)
    DF[pf] = np.where(lab.notna(), (lab == r.cluster).astype(float), np.nan)
    pr.note(f"{pf}: {r.family}/{r.model_id} cluster {r.cluster} ({r.analysis})")

act = DF[(DF.group == "NL63_active") & (DF.setting == "S20")].copy()
act["cl"] = np.where(act.cell_line.str.startswith("Calu"), "Calu-3", "LLC")
act = act[((act.cl == "Calu-3") & (act.replicate == "D2")) |
          ((act.cl == "LLC") & (act.replicate == "D1"))]
pr.note("NL63-active S20 trajectories: "
        + "; ".join(f"{k}: {len(v):,} traj, wells {sorted(v.well_id.unique())}, windows "
                    f"{v.acq_window.value_counts().to_dict()}, median duration "
                    f"{v.duration_s.median():.2f}s, multi-state {v.multistate.mean()*100:.1f}%"
                    for k, v in act.groupby("cl")))

SUBSETS = {"all windows (catalogue P6)": act,
           "t0 only": act[act.acq_window == "t0"]}


def well_prev(d, pf):
    """Per-well conditional (among multi-state) and unconditional prevalence."""
    ms = d[d.multistate & d[pf].notna()]
    num = ms.groupby("well_id")[pf].sum()
    dcond = ms.groupby("well_id")[pf].count()
    dall = d.groupby("well_id").size()
    out = pd.DataFrame({"n_pheno": num, "den_cond": dcond, "den_all": dall}).fillna(0)
    out["cond"] = out.n_pheno / out.den_cond.where(out.den_cond > 0)
    out["uncond"] = out.n_pheno / out.den_all.where(out.den_all > 0)
    out["cl"] = d.groupby("well_id").cl.first()
    return out.reset_index()


rows = []


def add(pf, sub_name, stratum, wp, ptype):
    col, den = ("cond", "den_cond") if ptype == "conditional" else ("uncond", "den_all")
    w = wp[wp[den] >= MIN_DEN].dropna(subset=[col]).rename(columns={"cl": "group"})
    r = C.pair_contrast(w.rename(columns={col: "value"}), "Calu-3", "LLC", "value")
    if not r["available"]:
        rows.append({"family": pf, "subset": sub_name, "stratum": stratum,
                     "prevalence_type": ptype, "available": False})
        return
    rows.append({"family": pf, "subset": sub_name, "stratum": stratum,
                 "prevalence_type": ptype, "available": True,
                 "calu3_eqwell_pct": r["mean_a"] * 100, "llc_eqwell_pct": r["mean_b"] * 100,
                 "diff_calu_minus_llc_pp": r["diff"] * 100,
                 "n_wells_calu3": r["n_wells_a"], "n_wells_llc": r["n_wells_b"],
                 "n_pheno_calu3": int(w[w.group == "Calu-3"].n_pheno.sum()),
                 "n_pheno_llc": int(w[w.group == "LLC"].n_pheno.sum()),
                 "denominator_calu3": int(w[w.group == "Calu-3"][den].sum()),
                 "denominator_llc": int(w[w.group == "LLC"][den].sum()),
                 "diff_over_pooled_well_sd": r["diff_over_pooled_well_sd"],
                 "complete_well_separation": r["complete_well_separation"],
                 "wells_calu3_pct": ";".join(f"{x*100:.2f}" for x in
                                             w[w.group == "Calu-3"][col]),
                 "wells_llc_pct": ";".join(f"{x*100:.2f}" for x in
                                           w[w.group == "LLC"][col])})


for pf in FAMS:
    for sn, d in SUBSETS.items():
        # whole subset
        wp = well_prev(d, pf)
        for pt in ("conditional", "unconditional"):
            add(pf, sn, "all durations", wp, pt)
        # duration strata (by observation duration of the trajectory)
        for lab, lo, hi in STRATA:
            ds = d[(d.duration_s >= lo) & (d.duration_s < hi)]
            wps = well_prev(ds, pf)
            for pt in ("conditional", "unconditional"):
                add(pf, sn, lab, wps, pt)
        # standardised to the pooled multi-state duration distribution, using
        # only strata where EVERY well has >= MIN_DEN multi-state trajectories
        ok, wts = [], {}
        per = {}
        for lab, lo, hi in STRATA:
            ds = d[(d.duration_s >= lo) & (d.duration_s < hi)]
            wps = well_prev(ds, pf).set_index("well_id")
            per[lab] = wps
            allw = d.well_id.unique()
            if all((w in wps.index) and wps.loc[w, "den_cond"] >= MIN_DEN for w in allw):
                ok.append(lab)
                wts[lab] = int(d[d.multistate & (d.duration_s >= lo) & (d.duration_s < hi)].shape[0])
        if ok:
            tot = sum(wts.values())
            std = []
            for w in d.well_id.unique():
                v = sum(per[l].loc[w, "cond"] * wts[l] / tot for l in ok)
                std.append({"well_id": w, "cl": d[d.well_id == w].cl.iloc[0], "cond": v,
                            "den_cond": sum(per[l].loc[w, "den_cond"] for l in ok),
                            "n_pheno": sum(per[l].loc[w, "n_pheno"] for l in ok),
                            "uncond": np.nan, "den_all": np.nan})
            add(pf, sn, "standardised (" + ",".join(ok) + ")", pd.DataFrame(std), "conditional")
            excl = 1 - tot / d.multistate.sum()
            rows[-1]["excluded_multistate_fraction"] = excl
X = pd.DataFrame(rows)
X.to_csv(TAB / "t5_crosscell_nl63_active.csv", index=False)
pr.note("\nCALU-3 (D2, S20) minus LLC (D1, S20), NL63 ACTIVE; conditional prevalence among multi-state trajectories\n"
        + X[(X.prevalence_type == "conditional") & X.available][
            ["family", "subset", "stratum", "calu3_eqwell_pct", "llc_eqwell_pct",
             "diff_calu_minus_llc_pp", "n_wells_calu3", "n_wells_llc", "n_pheno_calu3",
             "n_pheno_llc", "complete_well_separation"]].round(2).to_string(index=False))
pr.note("\nUNCONDITIONAL (share of all trajectories)\n"
        + X[(X.prevalence_type == "unconditional") & X.available
            & X.stratum.isin(["all durations"])][
            ["family", "subset", "stratum", "calu3_eqwell_pct", "llc_eqwell_pct",
             "diff_calu_minus_llc_pp", "complete_well_separation"]].round(2).to_string(index=False))
pr.step("cross-cell-line table")

# persistence summary: sign of the t0 / strata / standardised contrast vs the
# catalogue (all windows) sign, with complete well separation
ref = X[(X.subset.str.startswith("all windows")) & (X.stratum == "all durations")
        & (X.prevalence_type == "conditional")].set_index("family")
sm = []
for pf in FAMS:
    s0 = np.sign(ref.loc[pf, "diff_calu_minus_llc_pp"])
    sub = X[(X.family == pf) & (X.prevalence_type == "conditional") & X.available
            & ~((X.subset.str.startswith("all windows")) & (X.stratum == "all durations"))]
    sub = sub[(sub.n_wells_calu3 >= 2) & (sub.n_wells_llc >= 2)]
    sm.append({"family": pf,
               "catalogue_diff_pp": ref.loc[pf, "diff_calu_minus_llc_pp"],
               "catalogue_separation": bool(ref.loc[pf, "complete_well_separation"]),
               "n_checks_adequate": len(sub),
               "n_same_sign": int((np.sign(sub.diff_calu_minus_llc_pp) == s0).sum()),
               "n_same_sign_and_separated": int(((np.sign(sub.diff_calu_minus_llc_pp) == s0)
                                                 & sub.complete_well_separation).sum()),
               "t0_diff_pp": float(X[(X.family == pf) & (X.subset == "t0 only")
                                     & (X.stratum == "all durations")
                                     & (X.prevalence_type == "conditional")].diff_calu_minus_llc_pp.iloc[0]),
               "t0_separation": bool(X[(X.family == pf) & (X.subset == "t0 only")
                                       & (X.stratum == "all durations")
                                       & (X.prevalence_type == "conditional")].complete_well_separation.iloc[0]),
               "unconditional_t0_diff_pp": float(X[(X.family == pf) & (X.subset == "t0 only")
                                                   & (X.stratum == "all durations")
                                                   & (X.prevalence_type == "unconditional")].diff_calu_minus_llc_pp.iloc[0])})
SM = pd.DataFrame(sm)
SM.to_csv(TAB / "t5_crosscell_persistence_summary.csv", index=False)
pr.note("\nPERSISTENCE SUMMARY (checks = t0 restriction, duration strata, standardised; adequate = >=2 wells per cell line)\n"
        + SM.round(2).to_string(index=False))

# ---- within LLC S20 t0: Wuhan / active / inactive (existing per-well tables)
P = pd.read_csv(TAB / "t1_pairwise_contrasts_all.csv", low_memory=False)
L = P[(P.population == "P5_LLC_D1_S20_t0") & (P.phenotype_family_id.isin(FAMS + ["PF11"]))]
L = L[["phenotype_family_id", "prevalence_type", "a", "b", "mean_a", "mean_b", "diff_pp",
       "n_wells_a", "n_wells_b", "n_pheno_traj_a", "n_pheno_traj_b",
       "diff_over_pooled_well_sd", "complete_well_separation", "wells_a", "wells_b"]]
L.to_csv(TAB / "t5_within_LLC_S20_t0.csv", index=False)
pr.note("\nWITHIN LLC (D1, S20, t0): pairwise contrasts for the four families + PF11\n"
        + L[["phenotype_family_id", "prevalence_type", "a", "b", "mean_a", "mean_b", "diff_pp",
             "n_wells_a", "n_wells_b", "complete_well_separation"]].round(3).to_string(index=False))
pr.step("persistence + within-LLC")

# ---------------------------------------------------------------- figure
fig, axs = plt.subplots(1, 4, figsize=(17, 4.6), sharey=False)
sub_order = [("all windows (catalogue P6)", "all durations"), ("t0 only", "all durations"),
             ("t0 only", "<1 s"), ("t0 only", "1-2 s"), ("t0 only", ">=2 s")]
cols = {"Calu-3": "#1b6ca8", "LLC": "#b5651d"}
for ax, pf in zip(axs, FAMS):
    for i, (sn, st) in enumerate(sub_order):
        r = X[(X.family == pf) & (X.subset == sn) & (X.stratum == st)
              & (X.prevalence_type == "conditional") & X.available]
        if r.empty:
            continue
        r = r.iloc[0]
        for k, (lab, key) in enumerate((("Calu-3", "wells_calu3_pct"), ("LLC", "wells_llc_pct"))):
            vals = [float(v) for v in r[key].split(";")]
            ax.scatter(np.full(len(vals), i + (k - .5) * .3), vals, s=34, color=cols[lab],
                       label=lab if i == 0 else None, zorder=3)
            ax.hlines(np.mean(vals), i + (k - .5) * .3 - .12, i + (k - .5) * .3 + .12,
                      color=cols[lab], lw=2)
    ax.set_xticks(range(len(sub_order)))
    ax.set_xticklabels(["all windows", "t0", "t0 <1 s", "t0 1-2 s", "t0 ≥2 s"],
                       rotation=40, ha="right", fontsize=8)
    ax.set_title(f"{pf}: {CAT[CAT.phenotype_family_id == pf].iloc[0].phenotype_name[:34]}",
                 fontsize=9, loc="left")
    ax.set_ylabel("% of multi-state trajectories (well)")
    ax.grid(alpha=.25)
axs[0].legend(fontsize=8)
fig.suptitle("NL63 active: Calu-3 (D2, S20) vs LLC-MK2 (D1, S20); dots = wells, bars = equal-well mean. "
             "Cell line is confounded with session; FULL-model labels are not held out.", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "fig4_nl63_active_cross_cell_line.png", dpi=140)
plt.close(fig)
pr.step("figure")
pr.finish(str(TAB))
