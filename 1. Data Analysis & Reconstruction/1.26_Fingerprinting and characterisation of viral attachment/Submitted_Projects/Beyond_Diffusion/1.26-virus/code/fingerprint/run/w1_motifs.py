"""Task 1 (+ time-course and first-passage hazard) - motion-state sequence
fingerprints from the existing segments.  No refit, no DC-MSS rerun, no
clustering.  Equal-well weighting; the replicate unit is the well; observed
differences are descriptive (no trajectory-level tests).  Runs are observation
episodes, not binding events.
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
from final import runs as R
from vfpfull.ckpt import Progress

OUT2 = C.CLEANED / "final_interaction_patterns_v1"
for sub in ("tables", "figures", "reports", "logs"):
    (OUT2 / sub).mkdir(parents=True, exist_ok=True)
TAB = OUT2 / "tables"
LOG = OUT2 / "logs" / "w1_motifs.txt"
LOG.write_text("", encoding="utf-8")
pr = Progress("W1 - motion-state sequence fingerprints", 7, LOG)
t0 = time.time()

MIN_DEN = 15      # trajectories (or exits) per well
MIN_N = 15        # trajectories per well per duration stratum
ORDER = ["Wuhan", "Omicron", "NL63_active", "NL63_inactive"]
MOT = list(R.MOTIFS)
DENS = ["all", "ms", "init_free", "init_confined", "init_immobile"]
EXTRA = [("trend_increase", "trend_inc", "ms"), ("trend_decrease", "trend_dec", "ms"),
         ("restored|onset", "restored", "onset"), ("persist|onset", "persist", "onset"),
         ("onset|all", "onset", "all"), ("released|startR", "released", "startR"),
         ("startR|all", "start_restricted", "all")]

DF = C.load_eligible()
DF["group"] = C.group_label(DF)
DF["dur_bin"] = DF.dur_bin.astype(str)
M = DF[["well_id", "group", "dur_bin", "setting", "acq_window", "replicate", "cell_line",
        "time_frac_immobile", "duration_s"]].copy()
M["cl"] = np.where(DF.cell_line.str.startswith("Calu"), "Calu-3", "LLC")

masks = {"D1": C.pop_mask(DF, "P1_Calu3_D1_S24"), "D2": C.pop_mask(DF, "P4a_Calu3_D2_S24"),
         "LLC": C.pop_mask(DF, "P5_LLC_D1_S20_t0")}
act_t0 = (M.group == "NL63_active") & (M.setting == "S20") & (M.acq_window == "t0") & (
    ((M.cl == "Calu-3") & (M.replicate == "D2")) | ((M.cl == "LLC") & (M.replicate == "D1")))
POPS = {k: (v, "group") for k, v in masks.items()}
POPS["CL_active_S20_t0"] = (act_t0, "cl")
for cond in ("Wuhan", "NL63_inactive"):      # environment shift: Calu-3 D2 S24 t0 vs LLC S20 t0
    POPS[f"ENV_{cond}"] = (((M.group == cond) & (M.acq_window == "t0") & (
        ((M.cl == "Calu-3") & (M.replicate == "D2") & (M.setting == "S24")) |
        ((M.cl == "LLC") & (M.setting == "S20")))), "cl")
POPS["ENV_NL63_active"] = (act_t0, "cl")

seg = R.load_segments(DF.index)
bc = R.boundary_check(seg)
pd.DataFrame([bc]).to_csv(TAB / "w1_boundary_check.csv", index=False)
pr.note(f"segments {len(seg):,}; boundary check: {bc}")

# ------------------------------------------------ track tables per variant/window
TT, TR = {}, {}
for variant, col in (("final", "class_final"), ("dcmss", "class_dcmss")):
    for wname, W in (("full", None), ("first1s", 1.0), ("first2s", 2.0)):
        s = seg if W is None else R.clip_window(seg, W)
        runs = R.make_runs(s, col)
        T = R.track_table(runs)
        T["trend_inc"] = T.trend == "increase"
        T["trend_dec"] = T.trend == "decrease"
        TT[(variant, wname)] = T
        TR[(variant, wname)] = R.transitions(runs).merge(
            M[["well_id", "group", "cl"]], left_on="track_id", right_index=True)
        if (variant, wname) == ("final", "full"):
            RUNS_FINAL = runs
pr.note("tracks per table: " + "; ".join(f"{k[0]}/{k[1]}={len(v):,}" for k, v in TT.items()))
pr.step("runs and motif flags")


def den_mask(d, den):
    if den == "all":
        return np.ones(len(d), bool)
    return {"ms": d.multistate, "init_free": d.first_state == "free",
            "init_confined": d.first_state == "confined",
            "init_immobile": d.first_state == "immobile", "onset": d.onset,
            "startR": d.start_restricted}[den].to_numpy()


def std_wells(cm, cn, a, b):
    sel = cm.index.get_level_values("grp").isin([a, b])
    cmm, cnn = cm[sel], cn[sel]
    if cnn.empty:
        return None
    nunits = len(cnn.index.droplevel("stratum").unique())
    sup = [s for s, v in cnn.groupby(level="stratum") if len(v) == nunits and (v >= MIN_N).all()]
    if not sup:
        return None
    keep = cnn.index.get_level_values("stratum").isin(sup)
    w = cnn[keep].groupby(level="stratum").sum()
    w = w / w.sum()
    vals = cmm[cmm.index.get_level_values("stratum").isin(sup)]
    wv = vals.mul(vals.index.get_level_values("stratum").map(w).to_numpy(), axis=0)
    res = wv.groupby(level=["well_id", "grp"]).sum().reset_index().rename(columns={"grp": "group"})
    ex = 1 - cnn[keep].groupby(level="grp").sum() / cnn.groupby(level="grp").sum()
    return res, sup, ex.to_dict()


def pairs_in(groups):
    present = [g for g in ORDER if g in groups]
    if not present:                       # cell-line populations
        present = sorted(groups)          # Calu-3 before LLC
    return list(combinations(present, 2))


# --------------------------------------------------------------- main contrasts
rows = []
tasks = {}
for m in MOT:
    for den in DENS:
        tasks.setdefault(den, []).append((m, m))
for name, col, den in EXTRA:
    tasks.setdefault(den, []).append((name, col))

for (variant, wname), T in TT.items():
    for pname, (mask, gcol) in POPS.items():
        if variant == "dcmss" and pname.startswith("ENV"):
            continue
        sub = T.join(M[mask].assign(grp=M[mask][gcol])[["well_id", "grp", "dur_bin"]], how="inner")
        for den, lst in tasks.items():
            d = sub[den_mask(sub, den)]
            if d.empty:
                continue
            cols = [c for _, c in lst]
            names = dict((c, n) for n, c in lst)
            g = d.groupby(["well_id", "grp"], observed=True)
            wt = g[cols].mean()
            wt["n"] = g.size()
            wt = wt[wt.n >= MIN_DEN].reset_index().rename(columns={"grp": "group"})
            ks = d.groupby("grp")[cols].sum()
            ns = d.groupby("grp").size()
            controls = [("raw", None)]
            if wname == "full":
                cm = d.groupby(["well_id", "grp", "dur_bin"], observed=True)[cols].mean()
                cn = d.groupby(["well_id", "grp", "dur_bin"], observed=True).size()
                cm.index = cm.index.set_names(["well_id", "grp", "stratum"])
                cn.index = cn.index.set_names(["well_id", "grp", "stratum"])
                controls.append(("standardised", (cm, cn)))
            for a, b in pairs_in(set(d.grp)):
                for ctrl, extra in controls:
                    if ctrl == "raw":
                        w2, strata, excl = wt, "", {}
                    else:
                        out = std_wells(extra[0], extra[1], a, b)
                        if out is None:
                            continue
                        w2, sup, excl = out
                        strata = ";".join(sup)
                    for c in cols:
                        r = C.pair_contrast(w2, a, b, c)
                        if not r["available"]:
                            continue
                        rows.append({
                            "variant": variant, "window": wname, "control": ctrl, "population": pname,
                            "outcome": names[c], "denominator": den, "a": a, "b": b,
                            "diff_pp": r["diff"] * 100, "mean_a_pct": r["mean_a"] * 100,
                            "mean_b_pct": r["mean_b"] * 100, "n_wells_a": r["n_wells_a"],
                            "n_wells_b": r["n_wells_b"], "k_a": int(ks.loc[a, c]) if a in ks.index else 0,
                            "n_a": int(ns.get(a, 0)), "k_b": int(ks.loc[b, c]) if b in ks.index else 0,
                            "n_b": int(ns.get(b, 0)),
                            "diff_over_pooled_well_sd": r["diff_over_pooled_well_sd"],
                            "complete_well_separation": r["complete_well_separation"],
                            "wells_a": r["wells_a"], "wells_b": r["wells_b"],
                            "strata_used": strata,
                            "excluded_fraction_a": excl.get(a, np.nan), "excluded_fraction_b": excl.get(b, np.nan)})
X = pd.DataFrame(rows)
X.to_csv(TAB / "w1_motif_contrasts_all.csv", index=False)
pr.note(f"motif/outcome contrast rows: {len(X):,}")
pr.step("motif contrasts")

# --------------------- per-condition equal-well prevalence (final, full, raw)
prev = []
for pname, (mask, gcol) in POPS.items():
    if pname.startswith("ENV") or pname.startswith("CL"):
        continue
    sub = TT[("final", "full")].join(M[mask].assign(grp=M[mask][gcol])[["well_id", "grp"]], how="inner")
    for den, lst in tasks.items():
        d = sub[den_mask(sub, den)]
        for name, col in lst:
            g = d.groupby(["well_id", "grp"], observed=True)[col].agg(["mean", "sum", "size"]).reset_index()
            g = g[g["size"] >= MIN_DEN]
            for cnd, gg in g.groupby("grp"):
                prev.append({"population": pname, "condition": cnd, "outcome": name, "denominator": den,
                             "eqwell_pct": gg["mean"].mean() * 100, "n_wells": len(gg),
                             "n_traj": int(gg["size"].sum()), "n_positive": int(gg["sum"].sum()),
                             "wells_pct": ";".join(f"{x*100:.2f}" for x in gg["mean"])})
pd.DataFrame(prev).to_csv(TAB / "w1_motif_prevalence_by_condition.csv", index=False)

# ------------------------------------------------ transition probabilities
trs = []
for (variant, wname), tr in TR.items():
    for pname, (mask, gcol) in POPS.items():
        if variant == "dcmss" and pname.startswith("ENV"):
            continue
        t = tr[tr.track_id.isin(M.index[mask])].copy()
        t["grp"] = t[gcol]
        cnt = t.groupby(["well_id", "grp", "frm", "to"]).size().rename("n").reset_index()
        ex = cnt.groupby(["well_id", "grp", "frm"]).n.sum().rename("exits").reset_index()
        cnt = cnt.merge(ex, on=["well_id", "grp", "frm"])
        cnt = cnt[cnt.exits >= 20]
        cnt["p"] = cnt.n / cnt.exits
        for (frm, to), g in cnt.groupby(["frm", "to"]):
            wt = g.rename(columns={"grp": "group", "p": "value"})
            for a, b in pairs_in(set(wt.group)):
                r = C.pair_contrast(wt, a, b, "value")
                if not r["available"]:
                    continue
                trs.append({"variant": variant, "window": wname, "population": pname,
                            "from": frm, "to": to, "a": a, "b": b, "diff_pp": r["diff"] * 100,
                            "mean_a_pct": r["mean_a"] * 100, "mean_b_pct": r["mean_b"] * 100,
                            "n_wells_a": r["n_wells_a"], "n_wells_b": r["n_wells_b"],
                            "exits_a": int(wt[wt.group == a].exits.sum()),
                            "exits_b": int(wt[wt.group == b].exits.sum()),
                            "complete_well_separation": r["complete_well_separation"],
                            "diff_over_pooled_well_sd": r["diff_over_pooled_well_sd"],
                            "wells_a": r["wells_a"], "wells_b": r["wells_b"]})
TP = pd.DataFrame(trs)
TP.to_csv(TAB / "w1_transition_probability_contrasts.csv", index=False)
# per-condition transition probabilities (final, full)
tp = []
tr = TR[("final", "full")]
for pname in ("D1", "D2", "LLC"):
    t = tr[tr.track_id.isin(M.index[masks[pname]])]
    cnt = t.groupby(["well_id", "group", "frm", "to"]).size().rename("n").reset_index()
    ex = cnt.groupby(["well_id", "group", "frm"]).n.sum().rename("exits").reset_index()
    cnt = cnt.merge(ex, on=["well_id", "group", "frm"])
    cnt = cnt[cnt.exits >= 20]
    cnt["p"] = cnt.n / cnt.exits
    g = cnt.groupby(["group", "frm", "to"]).agg(p=("p", "mean"), n_wells=("p", "size"),
                                               exits=("exits", "sum"), wells=("p", lambda x: ";".join(f"{v*100:.1f}" for v in x))).reset_index()
    g["population"] = pname
    tp.append(g)
pd.concat(tp).to_csv(TAB / "w1_transition_probability_by_condition.csv", index=False)
pr.note(f"transition-probability contrast rows: {len(TP):,}")
pr.step("transition probabilities")

# --------------------------------------------- first-passage hazard (final/full)
runs = RUNS_FINAL
first = runs[runs.ri == 0].set_index("track_id")
Hh = pd.DataFrame({"s0": first.state, "d1": first.dur, "event": first.n_seg.notna()})
nr = runs.groupby("track_id").size()
Hh["event"] = nr.reindex(Hh.index) >= 2
BANDS = [(0, 0.5), (0.5, 1), (1, 2), (2, 5), (5, 10), (10, 1e9)]
hz = []
for pname, (mask, gcol) in POPS.items():
    if pname.startswith("ENV"):
        continue
    d = Hh.join(M[mask].assign(grp=M[mask][gcol])[["well_id", "grp"]], how="inner")
    for s0 in ("free", "confined", "immobile"):
        ds = d[d.s0 == s0]
        for lo, hi in BANDS:
            band = f"{lo:g}-{hi:g}s" if hi < 1e8 else f">={lo:g}s"
            exp = np.clip(np.minimum(ds.d1, hi) - lo, 0, None)
            ev = (ds.event & (ds.d1 >= lo) & (ds.d1 < hi)).astype(float)
            g = pd.DataFrame({"well_id": ds.well_id, "grp": ds.grp, "exp": exp, "ev": ev}).groupby(
                ["well_id", "grp"]).sum().reset_index()
            g = g[(g.exp >= 10) & (g.ev >= 2)]
            g["value"] = g.ev / g.exp
            wt = g.rename(columns={"grp": "group"})
            for a, b in pairs_in(set(wt.group)):
                r = C.pair_contrast(wt, a, b, "value")
                if not r["available"]:
                    continue
                hz.append({"population": pname, "initial_state": s0, "band": band, "a": a, "b": b,
                           "hazard_a_per_s": r["mean_a"], "hazard_b_per_s": r["mean_b"],
                           "diff_per_s": r["diff"], "ratio_a_over_b": r["mean_a"] / r["mean_b"] if r["mean_b"] > 0 else np.nan,
                           "n_wells_a": r["n_wells_a"], "n_wells_b": r["n_wells_b"],
                           "events_a": int(wt[wt.group == a].ev.sum()), "events_b": int(wt[wt.group == b].ev.sum()),
                           "complete_well_separation": r["complete_well_separation"],
                           "wells_a": r["wells_a"], "wells_b": r["wells_b"]})
HZ = pd.DataFrame(hz)
HZ.to_csv(TAB / "w1_first_passage_hazard_contrasts.csv", index=False)
# per-condition hazard values for the figure
hc = []
for pname in ("D1", "D2", "LLC"):
    d = Hh.join(M[masks[pname]][["well_id", "group"]], how="inner")
    for s0 in ("free", "confined", "immobile"):
        ds = d[d.s0 == s0]
        for lo, hi in BANDS:
            exp = np.clip(np.minimum(ds.d1, hi) - lo, 0, None)
            ev = (ds.event & (ds.d1 >= lo) & (ds.d1 < hi)).astype(float)
            g = pd.DataFrame({"well_id": ds.well_id, "group": ds.group, "exp": exp, "ev": ev}).groupby(
                ["well_id", "group"]).sum().reset_index()
            g = g[(g.exp >= 10) & (g.ev >= 2)]
            g["h"] = g.ev / g.exp
            for cnd, gg in g.groupby("group"):
                hc.append({"population": pname, "initial_state": s0,
                           "band": f"{lo:g}-{hi:g}s" if hi < 1e8 else f">={lo:g}s",
                           "lo": lo, "condition": cnd, "hazard_per_s": gg.h.mean(), "n_wells": len(gg),
                           "events": int(gg.ev.sum()), "exposure_s": gg.exp.sum()})
pd.DataFrame(hc).to_csv(TAB / "w1_first_passage_hazard_by_condition.csv", index=False)
pr.note(f"hazard contrast rows: {len(HZ):,}")
pr.step("first-passage hazard")

# ----------------------------------------- time-course within wells (same setting)
Tf = TT[("final", "full")].join(M, how="inner")
Tf["imm_occ"] = Tf.time_frac_immobile
multi = Tf.groupby(["well_id", "setting"]).acq_window.transform("nunique") > 1
tc = []
for (well, setting), d in Tf[multi].groupby(["well_id", "setting"]):
    d = d.assign(grp=d.acq_window)
    cols = ["imm_occ", "multistate", "onset"]
    d2 = d[cols + ["well_id", "grp", "dur_bin"]].astype({"multistate": float, "onset": float})
    cm = d2.groupby(["well_id", "grp", "dur_bin"])[cols].mean()
    cn = d2.groupby(["well_id", "grp", "dur_bin"]).size()
    cm.index = cm.index.set_names(["well_id", "grp", "stratum"])
    cn.index = cn.index.set_names(["well_id", "grp", "stratum"])
    sup = [s for s, v in cn.groupby(level="stratum") if len(v) == d.acq_window.nunique() and (v >= MIN_N).all()]
    w = cn[cn.index.get_level_values("stratum").isin(sup)].groupby(level="stratum").sum() if sup else None
    for win, dw in d.groupby("acq_window"):
        row = {"well_id": well, "setting": setting, "condition": dw.group.iloc[0], "cell_line": dw.cl.iloc[0],
               "replicate": dw.replicate.iloc[0], "window": win, "n_traj": len(dw),
               "n_movies": DF.loc[dw.index, "movie_id"].nunique(), "median_duration_s": dw.duration_s.median(),
               "imm_occ_raw": dw.imm_occ.mean(), "multistate_raw": dw.multistate.mean(), "onset_raw": dw.onset.mean(),
               "strata_used": ";".join(sup)}
        if sup:
            vals = cm.xs(win, level="grp")
            vals = vals[vals.index.get_level_values("stratum").isin(sup)]
            ww = (w / w.sum()).reindex(vals.index.get_level_values("stratum")).to_numpy()
            for c in cols:
                row[f"{c}_std"] = float((vals[c].to_numpy() * ww).sum())
        tc.append(row)
TC = pd.DataFrame(tc)
TC.to_csv(TAB / "w1_time_course_within_wells.csv", index=False)
pr.note("time-course rows: " + str(len(TC)))
pr.step("time-course")

# ------------------------------------------------- consistency / ranking table
VIRUS_PAIRS = [("Wuhan", "NL63_inactive"), ("Wuhan", "NL63_active"), ("NL63_active", "NL63_inactive")]
rk = []
base = X[(X.variant == "final") & (X.window == "full") & (X.control == "standardised")
         & X.population.isin(["D1", "D2", "LLC"])]
for (outc, den), _ in base.groupby(["outcome", "denominator"]):
    for a, b in VIRUS_PAIRS:
        g = base[(base.outcome == outc) & (base.denominator == den) & (base.a == a) & (base.b == b)]
        if g.population.nunique() < 2:
            continue
        sg = np.sign(g.diff_pp)
        adequate = (g.n_wells_a >= 2) & (g.n_wells_b >= 2)
        same = sg.nunique() == 1 and (sg != 0).all()
        sepd = int((g.complete_well_separation & adequate).sum())

        def other(variant, window, control):
            o = X[(X.variant == variant) & (X.window == window) & (X.control == control)
                  & (X.outcome == outc) & (X.denominator == den) & (X.a == a) & (X.b == b)
                  & X.population.isin(g.population)]
            return o
        o1, o2, od = other("final", "first1s", "raw"), other("final", "first2s", "raw"), other("dcmss", "full", "standardised")
        sign_ok = lambda o: bool(len(o) > 0 and (np.sign(o.diff_pp) == sg.iloc[0]).all()) if same else False
        rk.append({"outcome": outc, "denominator": den, "contrast": f"{a} - {b}",
                   "populations": ",".join(g.population), "std_diffs_pp": ";".join(f"{x:+.2f}" for x in g.diff_pp),
                   "same_sign_all_populations": bool(same), "n_populations": g.population.nunique(),
                   "n_separated_adequate": sepd,
                   "min_abs_std_diff_pp": float(g.diff_pp.abs().min()),
                   "first1s_same_sign": sign_ok(o1), "first2s_same_sign": sign_ok(o2),
                   "dcmss_std_same_sign": sign_ok(od),
                   "min_n_wells": int(min(g.n_wells_a.min(), g.n_wells_b.min())),
                   "min_positive_trajectories": int(min(g.k_a.min(), g.k_b.min()))})
RK = pd.DataFrame(rk)
RK["robust"] = (RK.same_sign_all_populations & (RK.n_separated_adequate >= 2) & RK.first2s_same_sign
                & RK.dcmss_std_same_sign & (RK.min_positive_trajectories >= 20))
RK = RK.sort_values(["robust", "min_abs_std_diff_pp"], ascending=False)
RK.to_csv(TAB / "w1_consistent_contrasts.csv", index=False)
pr.note("ROBUST CROSS-POPULATION CONTRASTS (same sign in all evaluable populations, >=2 separated with >=2 wells per side, "
        "same sign in first 2 s and in original DC-MSS states, >=20 positive trajectories)\n"
        + RK[RK.robust].head(25)[["outcome", "denominator", "contrast", "populations", "std_diffs_pp", "n_separated_adequate",
                                   "min_positive_trajectories"]].to_string(index=False))
pr.note(f"\nrobust contrasts: {int(RK.robust.sum())} of {len(RK)} evaluated; same-sign in all populations: "
        f"{int(RK.same_sign_all_populations.sum())}")
pr.step("consistency table")
pr.finish(str(TAB))
