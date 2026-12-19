import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- settings ---
R = "results/"
FIG = "fig/"
P_NOM = 9.2
T0 = 298.0
FAR_UM = 10.0                     # where "heat spread" into the membrane is read
A_HOLE_UM = 1.25
W_BEAM_UM = 0.5 * np.sqrt(5.2 * 3.7)

# --- load ---
mc = json.load(open(R + "heat_mc.json"))
summ = json.load(open(R + "heat_summary.json"))
tr = np.load(R + "heat_traces_nominal.npz")
cry = json.load(open(R + "crystallinity_summary.json")) if os.path.exists(
    R + "crystallinity_summary.json") else {}

# --- paired ratio 300 us / 10 ms on MoSe2 for every Monte Carlo draw ---
by_draw = {}
for x in mc:
    by_draw.setdefault(x["draw"], {})[x["case"]] = x
ratios = {"H1": [], "H2": []}
for dr, cs in by_draw.items():
    if cs["S2 MoSe2, 10 ms"]["kind"] != "mc":
        continue
    r10 = cs["S2 MoSe2, 10 ms"]["T_end_hole"] - T0
    r03 = cs["S2 MoSe2, 300 us"]["T_end_hole"] - T0
    hyp = "H1" if cs["S2 MoSe2, 10 ms"]["cal_all"] == 1 else "H2"
    ratios[hyp].append(r03 / r10)
rec = {}
for hyp in ["H1", "H2"]:
    nom10 = tr["%s_S2_MoSe2_10_ms" % hyp][:, 2]
    nom03 = tr["%s_S2_MoSe2_300_us" % hyp][:, 2]
    t10 = tr["%s_S2_MoSe2_10_ms" % hyp][:, 0]
    t03 = tr["%s_S2_MoSe2_300_us" % hyp][:, 0]
    dT10 = float(np.interp(10e-3, t10, nom10) - T0)
    dT03 = float(np.interp(0.3e-3, t03, nom03) - T0)
    ratio = dT03 / dT10
    rr = np.array(ratios[hyp])
    p_equiv = P_NOM / ratio
    # spread into the membrane: temperature rise 10 um from centre, end of pulse
    pr10 = tr["%s_S2_MoSe2_10_ms_profile" % hyp]
    pr03 = tr["%s_S2_MoSe2_300_us_profile" % hyp]
    far10 = float(np.interp(FAR_UM * 1e-6, pr10[:, 0], pr10[:, 1]) - T0)
    far03 = float(np.interp(FAR_UM * 1e-6, pr03[:, 0], pr03[:, 1]) - T0)
    rec[hyp] = {"dT_10ms_K": dT10, "dT_300us_K": dT03, "ratio_nominal": ratio,
                "ratio_mc_p05_p95": [float(np.percentile(rr, 5)), float(np.percentile(rr, 95))],
                "P_equiv_300us_mW": p_equiv,
                "P_equiv_mc_p05_p95": [float(P_NOM / np.percentile(rr, 95)),
                                       float(P_NOM / np.percentile(rr, 5))],
                "energy_10ms_uJ": P_NOM * 10.0, "energy_300us_same_P_uJ": P_NOM * 0.3,
                "energy_300us_equiv_uJ": p_equiv * 0.3,
                "membrane_rise_at_10um_10ms_K": far10,
                "membrane_rise_at_10um_300us_K": far03 * (p_equiv / P_NOM)}
    print("%s: MoSe2 dT 10 ms %.0f K, 300 us %.0f K (ratio %.2f, MC %.2f-%.2f); "
          "300 us needs %.1f mW to match; membrane rise at 10 um: %.0f K (10 ms) vs %.0f K "
          "(300 us at matched power)" % (hyp, dT10, dT03, ratio, *rec[hyp]["ratio_mc_p05_p95"],
                                         p_equiv, far10, rec[hyp]["membrane_rise_at_10um_300us_K"]))

# --- graphene temperature at the observed crystallisation onset (movie S1) ---
onset = None
if "S1" in cry:
    onset = cry["S1"]["onset_mW"]["inplane_0.28nm"]
g_onset = {}
for hyp in ["H1", "H2"]:
    g = tr["%s_S1_graphene_10_ms" % hyp]
    dTg = float(np.interp(10e-3, g[:, 0], g[:, 2]) - T0)
    g_onset[hyp] = {"T_at_9p2": T0 + dTg,
                    "T_at_onset": T0 + dTg * (onset / P_NOM) if onset else None}
    print("%s: graphene hole T at 9.2 mW %.0f K; at the S1 lattice onset (%s mW) %s K"
          % (hyp, T0 + dTg, onset, "%.0f" % g_onset[hyp]["T_at_onset"] if onset else "-"))
rec["graphene_onset"] = {"onset_mW": onset, "by_hypothesis": g_onset}
# --- MoSe2 consistency check, once movie S2 is analysed ---
if "S2" in cry and cry["S2"]["onset_mW"]["inplane_0.28nm"]:
    on2 = cry["S2"]["onset_mW"]["inplane_0.28nm"]
    for hyp in ["H1", "H2"]:
        m = tr["%s_S2_MoSe2_10_ms" % hyp]
        dTm = float(np.interp(10e-3, m[:, 0], m[:, 2]) - T0)
        rec["graphene_onset"]["by_hypothesis"][hyp]["T_mose2_at_its_onset"] = T0 + dTm * on2 / P_NOM
        print("%s: MoSe2 hole T at its onset (%.1f mW): %.0f K" % (hyp, on2, T0 + dTm * on2 / P_NOM))
# --- same-threshold test: if WSex crystallises at the same T on both substrates, ---
# --- the onset powers imply the MoSe2 / graphene heating ratio directly            ---
if "S2" in cry and onset and cry["S2"]["onset_mW"]["inplane_0.28nm"]:
    on2 = cry["S2"]["onset_mW"]["inplane_0.28nm"]
    implied_ratio = onset / on2
    rec["same_threshold_test"] = {"onset_graphene_mW": onset, "onset_mose2_mW": on2,
                                  "implied_mose2_over_graphene_heating": implied_ratio}
    for hyp in ["H1", "H2"]:
        g = tr["%s_S1_graphene_10_ms" % hyp]
        m = tr["%s_S2_MoSe2_10_ms" % hyp]
        dTg = float(np.interp(10e-3, g[:, 0], g[:, 2]) - T0)
        dTm = float(np.interp(10e-3, m[:, 0], m[:, 2]) - T0)
        tc = T0 + dTg * onset / P_NOM
        tm_implied = T0 + (tc - T0) * P_NOM / on2
        rec["same_threshold_test"][hyp] = {"model_ratio": dTm / dTg, "T_threshold_K": tc,
                                           "T_mose2_9p2_implied_K": tm_implied}
        print("%s: model MoSe2/graphene heating ratio %.2f vs implied by onsets %.2f; "
              "threshold %.0f K -> MoSe2 at 9.2 mW, 10 ms ~ %.0f K"
              % (hyp, dTm / dTg, implied_ratio, tc, tm_implied))
json.dump(rec, open(R + "recommendation.json", "w"), indent=1)

# --- figure: radial profiles at end of pulse ---
fig, axs = plt.subplots(1, 2, figsize=(14, 4.6))
cols = {"S1_graphene_10_ms": "tab:gray", "S2_MoSe2_10_ms": "tab:blue",
        "S2_MoSe2_300_us": "tab:red"}
labs = {"S1_graphene_10_ms": "graphene 10 ms", "S2_MoSe2_10_ms": "MoSe2 10 ms",
        "S2_MoSe2_300_us": "MoSe2 300 us"}
for j, hyp in enumerate(["H1", "H2"]):
    ax = axs[j]
    for key in cols:
        pr = tr["%s_%s_profile" % (hyp, key)]
        ax.semilogx(pr[1:, 0] * 1e6, pr[1:, 1], color=cols[key], lw=2, label=labs[key])
    ax.axvline(A_HOLE_UM, color="k", ls=":", lw=1)
    ax.axvline(W_BEAM_UM, color="k", ls="--", lw=1)
    ax.text(A_HOLE_UM * 1.05, ax.get_ylim()[1] * 0.97, "hole edge", fontsize=8, va="top")
    ax.text(W_BEAM_UM * 1.05, ax.get_ylim()[1] * 0.90, "beam 1/e2", fontsize=8, va="top")
    ax.set_xlim(0.03, 200)
    ax.set_xlabel("distance from beam centre (um)")
    ax.set_ylabel("temperature at end of pulse (K)")
    ax.set_title("%s: radial profile at 9.2 mW" % hyp)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG + "f05_radial_profiles.png", dpi=90)
print("saved f05")
