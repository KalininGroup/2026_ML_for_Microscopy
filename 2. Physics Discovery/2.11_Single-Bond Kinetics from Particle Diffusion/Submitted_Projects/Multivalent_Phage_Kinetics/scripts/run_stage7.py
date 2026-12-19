"""Stage 7 - separating koff and kdig with LPS mass balance.

    python scripts/run_stage7.py

Per movie: B_total(t) = B_obs(t) / (label_fraction * (1 - p_missing)), I(t) = int_0^t B_total,
joint Poisson fit of arrivals + upward transitions with c(t) = 1 - kappa I(t) (kappa = kdig / LPS0),
LRT kappa = 0 vs kappa > 0. LPS0 = L_ref * rel_lps_conc (field size is the same everywhere);
L_ref is calibrated on the examples_kinetics movies with kdig > 0 and checked on the kdig = 0 movie.
kloss is the CT-HMM estimate; koff = kloss - kdig (negative values are diagnosed, not clipped silently).
Test movies get rel_lps_conc from a condition classifier trained on the data movies.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict

from phagekin import plotting
from phagekin.config import CAT, FIGURES, RESULTS, ROOT, TEXT2
from phagekin.depletion import _nll_movie, joint_fit, pooled_fit, single_fit
from phagekin.io import load_all_movies, load_conditions, load_kinetics_truth

plotting.setup()
import matplotlib.pyplot as plt  # noqa: E402

FITS = RESULTS / "fits"; OUT = RESULTS / "stage7"; FIG = FIGURES / "stage7"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
NB = 12
EPS = dict(kon=1e-4, koff=1e-4, kdig=1e-4, D_anchor=1e-3)

meta = load_all_movies().set_index("movie_id")
conds = load_conditions().set_index("condition_id")
kt = load_kinetics_truth().set_index("movie_id")
qc = pd.read_csv(RESULTS / "stage1" / "movie_qc.csv").set_index("movie_id")


def movie_inputs(info, z):
    T = info["n_frames"] * info["dt"]
    edges = np.linspace(0, T, NB + 1); Delta = np.diff(edges)
    a = np.histogram(z["first_frame"][~z["frame0"]] * info["dt"], edges)[0].astype(float)
    p_miss = float(qc.loc[info["movie_id"], "frac_steps_gap"]) if info["movie_id"] in qc.index else 0.03
    Btot = z["B_obs"] / (info["label_fraction"] * (1 - p_miss))
    Icum = np.cumsum(Btot) * info["dt"]
    mid_frames = np.clip(((0.5 * (edges[1:] + edges[:-1])) / info["dt"]).astype(int), 0, info["n_frames"] - 1)
    return dict(a=a, Delta=Delta, U=z["up_b"], F=z["free_exp_b"], I=Icum[mid_frames], Btot=Btot,
                Bbin=np.array([Btot[int(e0 / info["dt"]):int(e1 / info["dt"])].mean() for e0, e1 in zip(edges[:-1], edges[1:])]))


rows, store = [], {}
for jf in sorted(FITS.glob("*.json")):
    info = json.load(open(jf)); mid = info["movie_id"]
    z = np.load(FITS / f"{mid}.npz")
    x = movie_inputs(info, z)
    jfit = joint_fit(x["a"], x["Delta"], x["U"], x["F"], x["I"])
    k_arr = single_fit(x["a"], x["Delta"], x["I"]); k_up = single_fit(x["U"], x["F"], x["I"])
    store[mid] = (info, x, jfit)
    cid = meta.loc[mid, "condition_id"] if mid in meta.index and isinstance(meta.loc[mid, "condition_id"], str) else None
    rows.append(dict(movie_id=mid, split=info["split"], condition_id=cid, N=info["N"], dt=info["dt"],
                     label_fraction=info["label_fraction"], kappa=jfit["kappa"], kappa_arr=k_arr, kappa_up=k_up,
                     lrt=jfit["lrt"], p_kdig=jfit["p_value"], kon_joint=jfit["kon"], kon_bin0=info["u"][0],
                     kloss=info["kloss"], D_anchor=info["D_anchor"], I_end=x["I"][-1], B_mean=x["Btot"].mean(),
                     depletion_at_end=jfit["kappa"] * x["I"][-1]))
tab = pd.DataFrame(rows).set_index("movie_id")

# ---------------------------------------------------------------- test-movie condition classifier
feat_cols = ["dt_meta", "label_fraction", "n_tracks_obs", "len_median", "len_mean", "frac_tracks_censored_end",
             "D_cve", "frac_tracks_lt10"]
F = qc[feat_cols].copy()
F["N_fit"] = tab["N"].reindex(F.index)
F["kon0"] = tab["kon_bin0"].reindex(F.index); F["kloss"] = tab["kloss"].reindex(F.index)
F["D_anchor"] = tab["D_anchor"].reindex(F.index); F["B_per_track"] = (tab["B_mean"] * tab["label_fraction"]).reindex(F.index)
F["tracks_per_label"] = qc["n_tracks_obs"] / qc["label_fraction"]
known = F.index[qc["condition_id"].notna() & F.notna().all(1)]
test = F.index[(qc["split"] == "test") & F.notna().all(1)]
cond_pred = {}
if len(known) > 20:
    y = qc.loc[known, "condition_id"]
    rf = RandomForestClassifier(n_estimators=500, random_state=0, min_samples_leaf=1)
    cv = cross_val_predict(rf, F.loc[known], y, cv=5)
    lps_known = conds.loc[y, "rel_lps_conc"].to_numpy(); lps_cv = conds.loc[cv, "rel_lps_conc"].to_numpy()
    print(f"condition classifier: 5-fold CV exact {np.mean(cv == y):.3f}, rel_lps correct {np.mean(lps_cv == lps_known):.3f}, "
          f"N correct {np.mean(conds.loc[cv, 'max_multivalency'].to_numpy() == conds.loc[y, 'max_multivalency'].to_numpy()):.3f}")
    pd.DataFrame({"true": y, "cv_pred": cv}).to_csv(OUT / "condition_classifier_cv.csv")
    rf.fit(F.loc[known], y)
    if len(test):
        pr = rf.predict(F.loc[test]); pp = rf.predict_proba(F.loc[test]).max(1)
        cond_pred = dict(zip(test, pr))
        pd.DataFrame({"pred_condition": pr, "proba": pp}, index=test).to_csv(OUT / "test_condition_pred.csv")


def rel_lps(mid):
    cid = tab.loc[mid, "condition_id"] or cond_pred.get(mid)
    return float(conds.loc[cid, "rel_lps_conc"]) if cid in conds.index else 1.0, cid


tab["rel_lps"], tab["cond_used"] = zip(*[rel_lps(m) for m in tab.index])

# ------------------------------------------------- condition-pooled depletion (shared kappa = kdig / LPS0)
# Kinetics are set per condition (README: same known settings can still differ in the unknowns), movies scatter
# around them; a single movie rarely depletes enough to measure kappa, so kappa is fitted jointly per condition.
pool = {}
for cid in sorted(tab["condition_id"].dropna().unique()):
    ms = tab.index[tab["condition_id"] == cid]
    pf = pooled_fit([store[m][1] for m in ms])
    pool[cid] = dict(pf, movies=list(ms), n_movies=len(ms), rel_lps=float(conds.loc[cid, "rel_lps_conc"]))
    for m, kon_m in zip(ms, pf["kon"]):
        tab.loc[m, "kon_pooled"] = kon_m
# model choice kdig = 0 vs kdig > 0 per condition: quasi-Poisson LRT at the 5 % level
ALPHA = 0.05
for cid, d in pool.items():
    d["kdig_zero"] = bool(d["p_value_q"] > ALPHA)
    d["kappa_used"] = 0.0 if d["kdig_zero"] else d["kappa"]
pool_tab = pd.DataFrame({c: {k: v for k, v in d.items() if k not in ("kon", "movies")} for c, d in pool.items()}).T
tab["kappa_cond"] = tab["cond_used"].map(lambda c: pool[c]["kappa_used"] if c in pool else np.nan)
# test movies: kon re-profiled at the kappa of their predicted condition
for m in tab.index[tab["kon_pooled"].isna() if "kon_pooled" in tab else tab.index]:
    k_ = tab.loc[m, "kappa_cond"]
    x = store[m][1]
    tab.loc[m, "kon_pooled"] = _nll_movie(k_ if np.isfinite(k_) else tab.loc[m, "kappa"], x["a"], x["Delta"], x["U"], x["F"], x["I"])[2]

# ---------------------------------------------------------------- calibrate LPS0 on known-kinetics movies
# L_ref = kdig_true / (kappa_cond * rel_lps) from kinetics movies with kdig > 0; leave-one-out for validation.
cal = {}
for m in kt.index:
    c_ = tab.loc[m, "cond_used"] if m in tab.index else None
    if c_ in pool and kt.loc[m, "kdig"] > 0 and pool[c_]["kappa_used"] > 0:
        cal[m] = kt.loc[m, "kdig"] / (pool[c_]["kappa_used"] * pool[c_]["rel_lps"])
L_ref = float(np.exp(np.mean(np.log(list(cal.values()))))) if cal else np.nan
L_ref_loo = {m: (float(np.exp(np.mean(np.log([v for o, v in cal.items() if o != m])))) if len(cal) > 1 else np.nan)
             for m in kt.index}
print("L_ref calibration values:", {k: round(v, 1) for k, v in cal.items()}, "-> L_ref =", L_ref)
pool_tab["kdig_cond"] = pool_tab["kappa_used"].astype(float) * L_ref * pool_tab["rel_lps"].astype(float)
pool_tab["kdig_lo"] = pool_tab["kappa_lo_q"].astype(float) * L_ref * pool_tab["rel_lps"].astype(float)
pool_tab["kdig_hi"] = pool_tab["kappa_hi_q"].astype(float) * L_ref * pool_tab["rel_lps"].astype(float)
pool_tab.to_csv(OUT / "condition_depletion.csv")
print(pool_tab[["n_movies", "rel_lps", "kappa", "phi", "lrt", "lrt_q", "p_value_q", "kdig_zero", "kdig_cond", "kdig_lo", "kdig_hi"]].to_string(float_format=lambda v: f"{v:.4g}"))
tab["LPS0"] = L_ref * tab["rel_lps"]
tab["kdig_raw"] = tab["kappa_cond"] * tab["LPS0"]                 # condition-level kdig (same for all its movies)
tab["koff_raw"] = tab["kloss"] - tab["kdig_raw"]
tab["koff_negative"] = tab["koff_raw"] < 0
# Movie values scatter around the condition (README), and kloss is estimated per movie. Split each movie's kloss
# with the condition's digestion fraction f = kdig_cond / median(kloss of the condition's movies), so koff and kdig
# stay non-negative and movie-specific. f is capped at F_MAX: as f -> 1 the log error of koff explodes while the
# gain for kdig is small (examples: f = 0.55 and 0.73); F_MAX = 0.7 minimises the worst-case koff+kdig log error for true f in 0.5-0.8.
F_MAX = 0.7
med_kloss = tab[tab["condition_id"].notna()].groupby("condition_id")["kloss"].median()
tab["f_dig_raw"] = tab["kdig_raw"] / tab["cond_used"].map(med_kloss)
tab["f_dig"] = tab["f_dig_raw"].clip(upper=F_MAX)
tab["kdig_capped"] = tab["f_dig_raw"] > F_MAX
tab["kdig"] = tab["f_dig"] * tab["kloss"]
tab["koff"] = tab["kloss"] - tab["kdig"]
pool_tab["f_dig"] = (pool_tab["kdig_cond"].astype(float) / med_kloss.reindex(pool_tab.index)).round(3)
pool_tab.to_csv(OUT / "condition_depletion.csv")
print("digestion fraction f per condition:", pool_tab["f_dig"].to_dict())
tab["kon"] = tab["kon_pooled"]

# ---------------------------------------------------------------- validation against truth
val = []
for m in kt.index:
    if m not in tab.index:
        continue
    r = dict(movie_id=m)
    for k_ in ("kon", "koff", "kdig", "D_anchor"):
        r[f"{k_}_true"] = kt.loc[m, k_]; r[f"{k_}_hat"] = tab.loc[m, k_]
        r[f"{k_}_log10err"] = abs(np.log10((max(tab.loc[m, k_], 0) + EPS[k_]) / (kt.loc[m, k_] + EPS[k_])))
    r["kloss_true"] = kt.loc[m, "koff"] + kt.loc[m, "kdig"]; r["kloss_hat"] = tab.loc[m, "kloss"]
    # leave-one-out: L_ref from the other calibration movie(s) only
    kd_loo = (min(tab.loc[m, "kappa_cond"] * L_ref_loo[m] * tab.loc[m, "rel_lps"]
                  / med_kloss[tab.loc[m, "cond_used"]], F_MAX) * tab.loc[m, "kloss"]) \
        if np.isfinite(L_ref_loo[m]) else tab.loc[m, "kdig"]
    r["kdig_hat_loo"] = kd_loo; r["koff_hat_loo"] = tab.loc[m, "kloss"] - kd_loo
    for k_, v_ in (("kdig", kd_loo), ("koff", tab.loc[m, "kloss"] - kd_loo)):
        r[f"{k_}_log10err_loo"] = abs(np.log10((max(v_, 0) + EPS[k_]) / (kt.loc[m, k_] + EPS[k_])))
    r["p_kdig_movie"] = tab.loc[m, "p_kdig"]
    r["p_kdig_condition"] = pool[tab.loc[m, "cond_used"]]["p_value_q"] if tab.loc[m, "cond_used"] in pool else np.nan
    val.append(r)
val = pd.DataFrame(val)
val.to_csv(OUT / "kinetics_validation.csv", index=False)
tab.to_csv(OUT / "movie_kinetics.csv")

# ---------------------------------------------------------------- figure: pooled depletion and a cross-movie test
fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.8))
pt = pool_tab.copy()
pt = pt.loc[sorted(pt.index)]
yy = np.arange(len(pt))
sig = ~pt["kdig_zero"].astype(bool)
for j_, (cid, r) in enumerate(pt.iterrows()):
    col = CAT[0] if sig[cid] else TEXT2
    lo, hi = float(r["kdig_lo"]), float(r["kdig_hi"])
    axs[0].plot([lo, hi], [j_, j_], "-", color=col, lw=2, solid_capstyle="round")
    axs[0].plot([float(r["kdig_cond"])], [j_], "o", color=col, ms=6, markeredgecolor="white")
axs[0].set_yticks(yy); axs[0].set_yticklabels(pt.index, fontsize=7); axs[0].invert_yaxis()
axs[0].set_xlabel("condition kdig (1/s), quasi-Poisson 95% CI")
axs[0].set_title("Condition-pooled digestion (grey: kdig = 0 not rejected)", fontsize=9)
for m_, kd_ in kt["kdig"].items():
    c_ = tab.loc[m_, "cond_used"] if m_ in tab.index else None
    if c_ in pt.index:
        axs[0].plot([kd_], [list(pt.index).index(c_)], "*", color=CAT[1], ms=11, markeredgecolor="white")
axs[0].plot([], [], "*", color=CAT[1], ms=10, label="true kdig (kinetics examples)"); axs[0].legend(fontsize=7, loc="lower right")
# observed end-of-movie depletion (Stage 6, last 3 bins, mean of the two observables) vs mass-balance prediction
agree = pd.read_csv(RESULTS / "stage6" / "depletion_agreement.csv").set_index("movie_id")
pred_dep, obs_dep, cols = [], [], []
for m_ in tab.index:
    if m_ not in agree.index or not np.isfinite(tab.loc[m_, "kappa_cond"]) or tab.loc[m_, "split"] == "test":
        continue
    x_ = store[m_][1]
    pred_dep.append(float(np.mean(np.clip(tab.loc[m_, "kappa_cond"] * x_["I"][-3:], 0, 1))))
    obs_dep.append(1 - float(0.5 * (agree.loc[m_, "c_arr_end"] + agree.loc[m_, "c_up_end"])))
    cols.append(CAT[0] if tab.loc[m_, "kappa_cond"] > 0 else TEXT2)
pred_dep, obs_dep = np.array(pred_dep), np.array(obs_dep)
axs[1].scatter(pred_dep, obs_dep, s=16, c=cols, edgecolor="white", lw=0.5)
lim = max(pred_dep.max(), obs_dep.max()) * 1.1
axs[1].plot([0, lim], [0, lim], "--", color=TEXT2, lw=0.8); axs[1].axhline(0, color=TEXT2, lw=0.5)
r_ = np.corrcoef(pred_dep, obs_dep)[0, 1]
axs[1].set_xlabel(r"predicted depletion $\kappa_{cond}\,I(T)$ (mass balance)")
axs[1].set_ylabel(r"observed depletion $1-c(T)$ (Stage 6)")
axs[1].set_title(f"Each movie: does depletion follow bound-LPS exposure? r = {r_:.2f}", fontsize=9)
known_tab = tab[tab["condition_id"].notna()]
axs[2].scatter(known_tab["kloss"], known_tab["kdig"], s=14, color=CAT[0], label="known-condition movies")
if len(val):
    axs[2].scatter(val["kloss_true"], val["kdig_true"], marker="*", s=80, color=CAT[1], label="truth (kinetics examples)")
    axs[2].scatter(val["kloss_hat"], val["kdig_hat"], marker="x", s=40, color=CAT[1], label="estimate (kinetics examples)")
lim = max(known_tab["kloss"].max() if len(known_tab) else 0.02, 0.02)
axs[2].plot([0, lim], [0, lim], "--", color=TEXT2, lw=0.8)
axs[2].set_xlabel("kloss = koff + kdig (1/s)"); axs[2].set_ylabel("kdig (1/s)"); axs[2].legend(fontsize=7)
axs[2].set_title("kdig must lie below the diagonal", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "s7_mass_balance.png"); plt.close(fig)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(val.round(5).T.to_string() if len(val) else "no kinetics truth fitted yet")
print(tab[["split", "condition_id", "cond_used", "N", "kappa", "kappa_arr", "kappa_up", "p_kdig", "kon", "kloss", "kdig",
           "koff_raw", "D_anchor"]].round(5).to_string())
