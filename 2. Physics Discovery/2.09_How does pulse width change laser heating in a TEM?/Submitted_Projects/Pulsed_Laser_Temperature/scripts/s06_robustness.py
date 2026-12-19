import json
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- settings ---
R = "results/"
FIG = "fig/"
T0 = 298.0
P_NOM = 9.2
CASES = ["S1 graphene, 10 ms", "S2 MoSe2, 10 ms", "S2 MoSe2, 300 us"]
LABELS = {"k_graphene": "k graphene", "k_mose2": "k MoSe2", "k_sin": "k SiNx",
          "rc_sin": "heat cap. SiNx", "t_prec": "precursor thickness", "r_out": "sink radius",
          "abs_mose2": "absorptance MoSe2", "abs_prec": "absorptance precursor",
          "cw_slope": "CW slope (calibration)", "spot_is_fwhm": "spot = FWHM (vs 1/e2)",
          "cal_all": "H1 (vs H2)"}

# --- load ---
mc_all = json.load(open(R + "heat_mc.json"))
rec = json.load(open(R + "recommendation.json"))
mc = [x for x in mc_all if x["kind"] == "mc"]
out = {"sensitivity": {}, "overlap": {}, "movie_constrained": {}}

# --- 1) which assumptions drive each range: Spearman rank correlation ---
fig, axs = plt.subplots(1, 4, figsize=(22, 4.8))
for j, case in enumerate(CASES):
    rows = [x for x in mc if x["case"] == case]
    y = np.array([x["T_end_hole"] for x in rows])
    sens = {}
    for key in LABELS:
        if key in ("spot_is_fwhm", "cal_all"):
            v = np.array([x[key] for x in rows], float)
        else:
            v = np.array([x["inputs"][key] for x in rows])
        if np.std(v) == 0:
            continue
        sens[key] = float(stats.spearmanr(v, y)[0])
    out["sensitivity"][case] = sens
    order = sorted(sens, key=lambda k: abs(sens[k]))
    axs[j].barh([LABELS[k] for k in order], [sens[k] for k in order],
                color=["tab:red" if sens[k] > 0 else "tab:blue" for k in order])
    axs[j].axvline(0, color="k", lw=0.8)
    axs[j].set_xlim(-1, 1)
    axs[j].set_title("drivers of end-of-pulse T:\n" + case, fontsize=10)
    axs[j].set_xlabel("Spearman rank correlation")

# --- 2) overlap of the MoSe2 ranges vs the paired (same-draw) difference ---
by = {}
for x in mc:
    by.setdefault(x["draw"], {})[x["case"]] = x
dT10 = np.array([by[d]["S2 MoSe2, 10 ms"]["T_end_hole"] - T0 for d in by])
dT03 = np.array([by[d]["S2 MoSe2, 300 us"]["T_end_hole"] - T0 for d in by])
ratio = dT03 / dT10
hyp = np.array([by[d]["S2 MoSe2, 10 ms"]["cal_all"] for d in by])
sens_r = {}
for key in LABELS:
    if key in ("spot_is_fwhm", "cal_all"):
        v = np.array([by[d]["S2 MoSe2, 10 ms"][key] for d in by], float)
    else:
        v = np.array([by[d]["S2 MoSe2, 10 ms"]["inputs"][key] for d in by])
    if np.std(v) > 0:
        sens_r[key] = float(stats.spearmanr(v, ratio)[0])
out["overlap"] = {"fraction_300us_cooler": float(np.mean(dT03 < dT10)),
                  "paired_drop_K_p05_p50_p95": [float(np.percentile(dT10 - dT03, q))
                                                for q in (5, 50, 95)],
                  "ratio_p05_p50_p95": [float(np.percentile(ratio, q)) for q in (5, 50, 95)],
                  "ratio_drivers": sens_r}
order = sorted(sens_r, key=lambda k: abs(sens_r[k]))
axs[3].barh([LABELS[k] for k in order], [sens_r[k] for k in order],
            color=["tab:red" if sens_r[k] > 0 else "tab:blue" for k in order])
axs[3].axvline(0, color="k", lw=0.8)
axs[3].set_xlim(-1, 1)
axs[3].set_title("drivers of the 300 us / 10 ms ratio\n(MoSe2, paired draws)", fontsize=10)
axs[3].set_xlabel("Spearman rank correlation")
fig.tight_layout()
fig.savefig(FIG + "f06_sensitivity.png", dpi=85)
print("overlap: 300 us cooler in %.0f%% of draws; paired drop %s K; ratio %s"
      % (100 * out["overlap"]["fraction_300us_cooler"],
         np.round(out["overlap"]["paired_drop_K_p05_p50_p95"]),
         np.round(out["overlap"]["ratio_p05_p50_p95"], 2)))
print("ratio drivers:", {k: round(v, 2) for k, v in sorted(sens_r.items(), key=lambda t: -abs(t[1]))[:4]})

# --- 3) movie-constrained calibration: make MoSe2 heat like graphene per mW ---
target = rec["same_threshold_test"]["implied_mose2_over_graphene_heating"]
g_nom = [x for x in mc_all if x["draw"] == 1 and x["case"] == "S1 graphene, 10 ms"][0]
dTg = g_nom["T_end_hole"] - T0
ks = sorted({x["inputs"]["k_mose2"] for x in mc_all if x["kind"] == "kscan"})
scan = []
for k in ks:
    r10 = [x for x in mc_all if x["kind"] == "kscan" and x["inputs"]["k_mose2"] == k
           and x["case"] == "S2 MoSe2, 10 ms"][0]
    r03 = [x for x in mc_all if x["kind"] == "kscan" and x["inputs"]["k_mose2"] == k
           and x["case"] == "S2 MoSe2, 300 us"][0]
    scan.append({"k_mose2": k, "mose2_over_graphene": (r10["T_end_hole"] - T0) / dTg,
                 "ratio_300_10": (r03["T_end_hole"] - T0) / (r10["T_end_hole"] - T0),
                 "centre_edge_300us": r03["centre_minus_edge"]})
    print("k_MoSe2 %6.0f: MoSe2/graphene heating %.2f, 300us/10ms %.3f, centre-edge %.0f K"
          % (k, scan[-1]["mose2_over_graphene"], scan[-1]["ratio_300_10"],
             scan[-1]["centre_edge_300us"]))
mg = np.array([s["mose2_over_graphene"] for s in scan])
lk = np.log(np.array(ks))
order = np.argsort(mg)
k_fit = float(np.exp(np.interp(target, mg[order], lk[order])))
inside = (target >= mg.min()) and (target <= mg.max())
r_fit = float(np.interp(np.log(k_fit), lk, [s["ratio_300_10"] for s in scan]))
ce_fit = float(np.interp(np.log(k_fit), lk, [s["centre_edge_300us"] for s in scan]))
out["movie_constrained"] = {
    "target_mose2_over_graphene": target, "kscan": scan,
    "via_conductivity": {"k_mose2_needed": k_fit, "within_scan": bool(inside),
                         "ratio_300_10": r_fit, "centre_edge_300us_K": ce_fit,
                         "P_equiv_mW": P_NOM / r_fit},
    "via_absorption": {"note": "scaling absorbed power leaves the ratio unchanged (linear model)",
                       "ratio_300_10": rec["H2"]["ratio_nominal"],
                       "absorption_scale": target / (rec["same_threshold_test"]["H2"]["model_ratio"])}}
print("movie-constrained via conductivity: k_MoSe2 ~ %.0f W/m/K (in scan: %s) -> ratio %.3f, "
      "matched power %.1f mW, centre-edge %.0f K" % (k_fit, inside, r_fit, P_NOM / r_fit, ce_fit))
print("movie-constrained via absorption: MoSe2 absorbed power x%.2f -> ratio %.3f"
      % (out["movie_constrained"]["via_absorption"]["absorption_scale"],
         rec["H2"]["ratio_nominal"]))
json.dump(out, open(R + "robustness.json", "w"), indent=1)
print("saved f06")
