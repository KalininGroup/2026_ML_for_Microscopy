"""Task 2 - heterogeneity of observed immobile episodes.  Existing segments only
(no refit, no DC-MSS rerun).  Equal-well weighting; descriptive; an episode is an
OBSERVED run of immobile segments, not a binding lifetime.  A run touching the
track start/end is boundary-truncated and is reported separately."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from catalog import fingerprints as FP
from final import common as C
from final import runs as R
from vfpfull.ckpt import Progress

OUT2 = C.CLEANED / "final_interaction_patterns_v1"
TAB = OUT2 / "tables"
LOG = OUT2 / "logs" / "w2_episodes.txt"
LOG.write_text("", encoding="utf-8")
pr = Progress("W2 - immobile episode heterogeneity", 6, LOG)
MIN_DEN, MIN_N = 15, 15
BANDS = [(0, .5, "0-0.5s"), (.5, 1, "0.5-1s"), (1, 2, "1-2s"), (2, 5, "2-5s"), (5, 10, "5-10s"), (10, np.inf, ">=10s")]
COMPS = [("Wuhan", "NL63_inactive"), ("Wuhan", "NL63_active"), ("NL63_active", "NL63_inactive")]

DF = C.load_eligible()
DF["group"] = C.group_label(DF)
DF["dur_bin"] = DF.dur_bin.astype(str)
masks = {"D1": C.pop_mask(DF, "P1_Calu3_D1_S24"), "D2": C.pop_mask(DF, "P4a_Calu3_D2_S24"),
         "LLC": C.pop_mask(DF, "P5_LLC_D1_S20_t0")}
seg = R.load_segments(DF.index)

# ---- movie / track boundary information (frames); movie end ~ latest segment end of the movie
tr_start = seg.groupby("track_id").start_frame.min()
tr_end = seg.groupby("track_id").end_frame.max()
fi = seg.groupby("track_id").frame_interval_s.first()
mv_end = seg.groupby("movie_id").end_frame.max()
mv_start = seg.groupby("movie_id").start_frame.min()
BD = pd.DataFrame({"movie_id": DF.movie_id}).join(pd.DataFrame({"ts": tr_start, "te": tr_end, "fi": fi}))
BD["touch_movie_end"] = (BD.movie_id.map(mv_end) - BD.te) <= 2
BD["touch_movie_start"] = (BD.ts - BD.movie_id.map(mv_start)) <= 2
BD["remaining_frac"] = ((BD.te - BD.ts) / (BD.movie_id.map(mv_end) - BD.ts).clip(lower=1)).clip(upper=1)


def episodes(variant_col):
    runs = R.make_runs(seg, variant_col)
    gr = runs.groupby("track_id")
    runs["n_runs"] = gr.run.transform("size") if "run" in runs else gr.ri.transform("size")
    imm = runs[runs.state == "immobile"].copy()
    imm["left"] = np.where(imm.is_first, "start", np.where(imm.prev.isin(R.MOB), "mobile", "confined"))
    imm["right"] = np.where(imm.is_last, "end", np.where(imm.next.isin(R.MOB), "mobile", "confined"))
    imm["klass"] = np.select([imm.is_first & imm.is_last, imm.is_first, imm.is_last],
                             ["entire", "left_trunc", "right_trunc"], "complete")
    imm["track_dur"] = imm.track_id.map(runs.groupby("track_id").t1.max())
    return runs, imm


def track_cats(imm):
    T = DF[["well_id", "group", "dur_bin", "movie_id", "setting", "acq_window", "duration_s"]].copy()
    g = imm.assign(pre_mob=imm.left == "mobile", post_mob=imm.right == "mobile",
                   surr=(imm.left == "mobile") & (imm.right == "mobile"),
                   entire=imm.klass == "entire", end_imm=imm.right == "end",
                   start_trunc=imm.klass == "left_trunc", end_trunc=imm.klass == "right_trunc"
                   ).groupby("track_id")
    A = g[["pre_mob", "post_mob", "surr", "entire", "end_imm", "start_trunc", "end_trunc"]].any()
    T = T.join(A)
    for c in A.columns:
        T[c] = T[c].fillna(False).astype(bool)
    T["n_imm"] = g.size().reindex(T.index).fillna(0).astype(int)
    T["any_imm"] = T.n_imm > 0
    T["repeated"] = T.n_imm >= 2
    return T


def std_wt(d, col, a, b):
    g = d.groupby(["well_id", "group", "dur_bin"])[col].agg(["mean", "size"]).reset_index()
    cnt = g.pivot_table(index="well_id", columns="dur_bin", values="size", aggfunc="sum", fill_value=0)
    sup = [s for s in cnt.columns if (cnt[s] >= MIN_N).all()]
    if not sup:
        return None, []
    gg = g[g.dur_bin.isin(sup)]
    w = gg.groupby("dur_bin")["size"].sum()
    w = w / w.sum()
    gg = gg.assign(wv=gg["mean"] * gg.dur_bin.map(w))
    wt = gg.groupby(["well_id", "group"]).agg(v=("wv", "sum"), n_traj=("size", "sum")).reset_index().rename(columns={"v": col})
    return wt, sup


def contrast_rows(T, outs, variant):
    rows = []
    for pop, pm in masks.items():
        for a, b in COMPS:
            for name, col, den in outs:
                d = T[pm.reindex(T.index).fillna(False) & T.group.isin([a, b])]
                if den is not None:
                    d = d[d[den]]
                wt = d.groupby(["well_id", "group"])[col].agg(["mean", "size"]).reset_index().rename(columns={"mean": col, "size": "n_traj"})
                wt = wt[wt.n_traj >= MIN_DEN]
                for ctrl in ("raw", "standardised"):
                    if ctrl == "raw":
                        w, sup = wt, []
                    else:
                        w, sup = std_wt(d[d.well_id.isin(wt.well_id)], col, a, b)
                        if w is None:
                            continue
                    pc = C.pair_contrast(w, a, b, col)
                    if not pc.get("available"):
                        continue
                    rows.append({"variant": variant, "population": pop, "outcome": name, "denominator": den or "all",
                                 "control": ctrl, "a": a, "b": b, "diff_pp": pc["diff"] * 100,
                                 "mean_a_pct": pc["mean_a"] * 100, "mean_b_pct": pc["mean_b"] * 100,
                                 "n_wells_a": pc["n_wells_a"], "n_wells_b": pc["n_wells_b"],
                                 "diff_over_pooled_well_sd": pc["diff_over_pooled_well_sd"],
                                 "complete_well_separation": pc["complete_well_separation"],
                                 "n_pos_a": int(round(d[(d.group == a)][col].sum())), "n_pos_b": int(round(d[(d.group == b)][col].sum())),
                                 "strata_used": ";".join(sup)})
    return pd.DataFrame(rows)


OUTS = [("any_immobile", "any_imm", None), ("entire_immobile", "entire", None),
        ("imm_preceded_by_mobile", "pre_mob", None), ("imm_followed_by_mobile", "post_mob", None),
        ("imm_surrounded_by_mobile", "surr", None), ("repeated_immobile", "repeated", None),
        ("ends_while_immobile", "end_imm", None), ("starts_immobile_left_trunc", "start_trunc", None),
        ("entire|any_imm", "entire", "any_imm"), ("followed_by_mobile|any_imm", "post_mob", "any_imm"),
        ("repeated|any_imm", "repeated", "any_imm"), ("ends_while_immobile|any_imm", "end_imm", "any_imm"),
        ("surrounded|any_imm", "surr", "any_imm")]

# --------------------------------------------------------- 1. track categories + contrasts
EP, TT, CT = {}, {}, []
for variant, col in (("final", "class_final"), ("dcmss", "class_dcmss")):
    runs, imm = episodes(col)
    EP[variant] = (runs, imm)
    TT[variant] = track_cats(imm)
    CT.append(contrast_rows(TT[variant], OUTS, variant))
    pr.note(f"{variant}: {len(imm):,} immobile episodes in {imm.track_id.nunique():,} tracks")
CT = pd.concat(CT, ignore_index=True)
CT.to_csv(TAB / "w2_track_category_contrasts.csv", index=False)
pr.step("track categories and contrasts")

runs, imm = EP["final"]
imm = imm.join(DF[["well_id", "group", "dur_bin", "setting", "acq_window", "replicate", "cell_line"]], on="track_id")
imm = imm.join(BD[["touch_movie_end", "touch_movie_start", "remaining_frac"]], on="track_id")
imm["pop"] = ""
for p, m in masks.items():
    imm.loc[imm.track_id.map(m).fillna(False).astype(bool), "pop"] = p
imm[imm["pop"] != ""][["track_id", "pop", "well_id", "group", "setting", "acq_window", "dur", "left", "right", "klass", "track_dur",
                        "n_seg", "touch_movie_end", "touch_movie_start", "dur_bin"]].to_csv(TAB / "w2_immobile_episodes.csv", index=False)

# --------------------------------------------------------- 2. duration distributions by class
rows = []
for pop in masks:
    e = imm[imm["pop"] == pop]
    for klass in ["complete", "left_trunc", "right_trunc", "entire"]:
        wq = e[e.klass == klass].groupby(["group", "well_id"]).dur.agg(
            n="size", median="median", p75=lambda s: s.quantile(.75), p90=lambda s: s.quantile(.9)).reset_index()
        wq = wq[wq.n >= MIN_DEN]
        for grp, g in wq.groupby("group"):
            rows.append({"population": pop, "klass": klass, "group": grp, "n_wells": len(g), "n_episodes": int(g.n.sum()),
                         "median_s_eqwell": g["median"].mean(), "p75_s_eqwell": g.p75.mean(), "p90_s_eqwell": g.p90.mean(),
                         "wells_median_s": ";".join(f"{v:.2f}" for v in g["median"])})
    # shares of total immobile time per class (per-well, then equal-well)
    for grp in ["Wuhan", "NL63_active", "NL63_inactive"]:
        eg = e[e.group == grp]
        if eg.empty:
            continue
        sh = eg.groupby(["well_id", "klass"]).dur.sum().unstack(fill_value=0)
        sh = sh[eg.groupby("well_id").size().reindex(sh.index) >= MIN_DEN]
        if sh.empty:
            continue
        sh = sh.div(sh.sum(axis=1), axis=0)
        ge5 = eg.assign(ge5=np.where(eg.dur >= 5, eg.dur, 0)).groupby("well_id").apply(lambda x: x.ge5.sum() / x.dur.sum()).reindex(sh.index)
        rows.append({"population": pop, "klass": "time_share", "group": grp, "n_wells": len(sh), "n_episodes": len(eg),
                     **{f"share_{k}": sh[k].mean() if k in sh else 0.0 for k in ["complete", "left_trunc", "right_trunc", "entire"]},
                     "share_in_episodes_ge5s": ge5.mean()})
DUR = pd.DataFrame(rows)
DUR.to_csv(TAB / "w2_episode_duration_by_class.csv", index=False)
pr.step("episode duration by class")

# --------------------------------------------------------- 3. entire-immobile / end-immobile by duration stratum
rows = []
T = TT["final"]
for pop, pm in masks.items():
    d = T[pm.reindex(T.index).fillna(False)]
    for outc in ["entire", "end_imm", "any_imm", "post_mob", "repeated"]:
        wt = d.groupby(["well_id", "group", "dur_bin"])[outc].agg(["mean", "size"]).reset_index()
        wt = wt[wt["size"] >= MIN_N]
        for (grp, ds), g in wt.groupby(["group", "dur_bin"]):
            rows.append({"population": pop, "outcome": outc, "group": grp, "dur_bin": ds, "n_wells": len(g),
                         "eqwell_pct": g["mean"].mean() * 100, "wells_pct": ";".join(f"{v*100:.1f}" for v in g["mean"]),
                         "n_traj": int(g["size"].sum())})
BYD = pd.DataFrame(rows)
BYD.to_csv(TAB / "w2_by_duration_stratum.csv", index=False)
# stratum-wise Wuhan - inactive contrasts (sign crossover = distinct short/long regimes)
rows = []
for pop, pm in masks.items():
    d = T[pm.reindex(T.index).fillna(False)]
    for outc in ["entire", "end_imm", "any_imm", "post_mob", "repeated"]:
        for ds in C.DUR_LABELS:
            wt = d[d.dur_bin == ds].groupby(["well_id", "group"])[outc].agg(["mean", "size"]).reset_index().rename(columns={"mean": outc})
            wt = wt[wt["size"] >= MIN_N].rename(columns={"size": "n_traj"})
            for a, b in COMPS[:2]:
                pc = C.pair_contrast(wt, a, b, outc)
                if pc.get("available"):
                    rows.append({"population": pop, "outcome": outc, "dur_bin": ds, "a": a, "b": b, "diff_pp": pc["diff"] * 100,
                                 "mean_a_pct": pc["mean_a"] * 100, "mean_b_pct": pc["mean_b"] * 100, "n_wells_a": pc["n_wells_a"],
                                 "n_wells_b": pc["n_wells_b"], "complete_well_separation": pc["complete_well_separation"]})
SC = pd.DataFrame(rows)
SC.to_csv(TAB / "w2_stratum_contrasts.csv", index=False)
pr.step("duration-stratum comparisons")

# --------------------------------------------------------- 4. censoring-aware immobile-exit hazard
ons = imm[(imm.left != "start")].copy()          # onset observed; right-censored at track end
ons["event"] = ons.right != "end"
rows = []
for pop in masks:
    e = ons[ons["pop"] == pop]
    for grp in ["Wuhan", "NL63_active", "NL63_inactive"]:
        eg = e[e.group == grp]
        for lo, hi, lab in BANDS:
            exp = (np.clip(eg.dur, lo, hi) - lo).clip(lower=0)
            in_band = (eg.dur >= lo) & (eg.dur < hi)
            ev = {"any": in_band & eg.event, "to_mobile": in_band & (eg.right == "mobile"), "to_confined": in_band & (eg.right == "confined")}
            tab = pd.DataFrame({"well_id": eg.well_id, "exp": exp, **{k: v.astype(int) for k, v in ev.items()}}).groupby("well_id").sum()
            tab = tab[tab.exp >= 10]
            for cause in ("any", "to_mobile", "to_confined"):
                t = tab[tab[cause] >= 0]
                ok = t[(t.exp >= 10) & (tab[cause] >= 2)] if cause == "any" else t
                if len(ok) == 0:
                    continue
                rows.append({"population": pop, "group": grp, "band": lab, "lo": lo, "cause": cause, "n_wells": len(ok),
                             "hazard_per_s_eqwell": (ok[cause] / ok.exp).mean(), "events": int(ok[cause].sum()),
                             "exposure_s": ok.exp.sum(), "wells_hazard": ";".join(f"{v:.3f}" for v in (ok[cause] / ok.exp)),
                             "n_episodes_with_onset": len(eg)})
HZ = pd.DataFrame(rows)
HZ.to_csv(TAB / "w2_immobile_exit_hazard.csv", index=False)
pr.step("immobile-exit hazard")

# --------------------------------------------------------- 5. PF07 / PF11 labels vs boundaries
CAT = pd.read_csv(C.OUT / "tables" / "t0_catalogue_corrected.csv", low_memory=False)
CAT["cluster"] = CAT.cluster.astype(str)
INV = FP.model_inventory()
for pf in ("PF11", "PF07"):
    r = CAT[CAT.phenotype_family_id == pf].iloc[0]
    path = INV[(INV.family == r.family) & (INV.model_id == r.model_id)].labels_path.iloc[0]
    lab = FP.load_labels(path).reindex(DF.index)
    DF[pf] = np.where(lab.notna(), (lab == r.cluster).astype(float), np.nan)
X = T.join(DF[["PF07", "PF11"]]).join(BD[["touch_movie_end", "touch_movie_start", "remaining_frac"]])
X["long10"] = X.duration_s >= 10
rows = []
for pop, pm in masks.items():
    d = X[pm.reindex(X.index).fillna(False)]
    subsets = {"all": d, "long>=10s": d[d.long10], "PF11": d[d.PF11 == 1], "PF07": d[d.PF07 == 1],
               "other_long(non-PF07)": d[d.long10 & (d.PF07 == 0)]}
    for sname, s in subsets.items():
        for grp, g in s.groupby("group"):
            w = g.groupby("well_id").agg(n=("entire", "size"), med_dur=("duration_s", "median"), entire=("entire", "mean"),
                                         end_imm=("end_imm", "mean"), mv_end=("touch_movie_end", "mean"),
                                         mv_start=("touch_movie_start", "mean"), rem=("remaining_frac", "median"),
                                         post_mob=("post_mob", "mean"))
            w = w[w.n >= 10]
            if w.empty:
                continue
            rows.append({"population": pop, "subset": sname, "group": grp, "n_wells": len(w), "n_traj": int(w.n.sum()),
                         "median_duration_s_eqwell": w.med_dur.mean(), "entire_immobile_pct": w.entire.mean() * 100,
                         "ends_while_immobile_pct": w.end_imm.mean() * 100, "touches_movie_end_pct": w.mv_end.mean() * 100,
                         "starts_at_movie_start_pct": w.mv_start.mean() * 100,
                         "median_fraction_of_available_time_observed": w.rem.mean(), "followed_by_mobile_pct": w.post_mob.mean() * 100})
PFB = pd.DataFrame(rows)
PFB.to_csv(TAB / "w2_label_vs_boundary_check.csv", index=False)
pr.step("PF07/PF11 boundary check")

# --------------------------------------------------------- 6. density association (movie level, within-well)
t4 = pd.read_csv(C.OUT / "tables" / "t4_movie_density_and_descriptors.csv")
keep = [c for c in ("movie_id", "density_per_1000um2", "tracks_per_1000_detections", "detections_per_frame", "PF07_prevalence",
                    "median_duration_s") if c in t4.columns]
mvT = T.groupby("movie_id").agg(entire=("entire", "mean"), end_imm=("end_imm", "mean"), post_mob=("post_mob", "mean"),
                                n_traj=("entire", "size"), well_id=("well_id", "first"), group=("group", "first"),
                                setting=("setting", "first"), acq_window=("acq_window", "first"))
mvT["imm_time_share"] = DF.groupby("movie_id").time_frac_immobile.mean()
mv = mvT.join(t4[keep].set_index("movie_id"), how="inner")
rows = []
for (grp, setting, win), g in mv[mv.acq_window == "t0"].groupby(["group", "setting", "acq_window"]):
    for metric in ["entire", "end_imm", "post_mob", "imm_time_share", "PF07_prevalence", "median_duration_s"]:
        if metric not in g or g[metric].notna().sum() < 4:
            continue
        for dcol in ("density_per_1000um2", "tracks_per_1000_detections"):
            rr = []
            for w, gw in g.groupby("well_id"):
                gw = gw.dropna(subset=[metric, dcol])
                if len(gw) >= 4:
                    rr.append((spearmanr(gw[dcol], gw[metric])[0], len(gw)))
            gd = g.dropna(subset=[metric, dcol]).copy()
            gd["_x"] = gd[dcol] - gd.groupby("well_id")[dcol].transform("mean")
            gd["_y"] = gd[metric] - gd.groupby("well_id")[metric].transform("mean")
            pooled = spearmanr(gd._x, gd._y)[0] if len(gd) >= 6 else np.nan
            rows.append({"group": grp, "setting": setting, "window": win, "metric": metric, "density_measure": dcol,
                         "n_movies": len(gd), "n_wells": gd.well_id.nunique(),
                         "within_well_spearman_mean": np.mean([r for r, _ in rr]) if rr else np.nan,
                         "within_well_spearman_values": ";".join(f"{r:+.2f}(n={n})" for r, n in rr),
                         "demeaned_pooled_spearman": pooled})
DEN = pd.DataFrame(rows)
DEN.to_csv(TAB / "w2_density_association.csv", index=False)
pr.step("density association")
pr.finish("done")
print("OK", {k: len(v) for k, v in dict(CT=CT, DUR=DUR, BYD=BYD, SC=SC, HZ=HZ, PFB=PFB, DEN=DEN, EPIS=imm).items()})
