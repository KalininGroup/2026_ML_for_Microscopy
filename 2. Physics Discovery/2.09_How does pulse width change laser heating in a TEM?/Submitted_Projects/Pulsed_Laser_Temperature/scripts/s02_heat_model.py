import json
import numpy as np
from scipy.linalg import solve_banded
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =====================================================================
# Laser heating of WSex precursor on suspended graphene or MoSe2 (TEM)
# Axisymmetric finite-volume model: suspended film inside a 2.5 um hole,
# film + 200 nm SiNx outside, heat sink at the edge of the 0.5 mm window.
# Change POWER_MW / PULSE_MS below; everything else is physics inputs.
# =====================================================================

# --- user settings ---
POWER_MW = 9.2                  # nominal pulse-on power at the specimen (mW)
CASES = [("S1 graphene, 10 ms", "graphene", 10.0),
         ("S2 MoSe2, 10 ms", "mose2", 10.0),
         ("S2 MoSe2, 300 us", "mose2", 0.3)]
T_START = 298.0                 # K, movie experiments
N_MC = 300                      # Monte Carlo draws for the ranges
SEED = 2
R = "results/"
FIG = "fig/"

# --- fixed geometry (published exposure metadata rows S1-c / S2-c) ---
A_HOLE = 1.25e-6                # hole radius (2.5 um diameter)
SPOT_A, SPOT_B = 5.2e-6, 3.7e-6 # reported spot axes
T_SIN = 200e-9                  # SiNx membrane thickness
SIGMA_SB = 5.67e-8

# --- material ranges (uniform draws) ---
RANGES = {
    "k_graphene": (600.0, 2000.0),      # W/m/K, CVD graphene with residue/precursor
    "k_mose2": (30.0, 100.0),           # W/m/K, monolayer MoSe2
    "k_sin": (2.5, 3.5),                # W/m/K, LPCVD SiNx
    "rc_sin": (2.0e6, 2.4e6),           # J/m^3/K
    "t_prec": (1.0e-9, 3.0e-9),         # equivalent WSex thickness
    "r_out": (200e-6, 300e-6),          # sink radius (window half-width)
    "abs_graphene": (0.023, 0.023),     # metadata: 2.3 %
    "abs_mose2": (0.05, 0.07),          # metadata: 5-7 %
    "abs_prec": (0.04, 0.06),           # metadata: 5 % (+/- 1 % assumed)
    "cw_slope": (11.3, 17.0),           # K/mW, EELS thermometry range (s01)
}
FIXED = {"t_graphene": 0.335e-9, "t_mose2": 0.65e-9, "rc_graphene": 1.6e6,
         "rc_mose2": 2.0e6, "rc_prec": 1.8e6, "k_prec": 0.5,
         "eps_film": 0.05, "eps_sin": 0.10, "abs_sin": 0.0002}
CW_SLOPE_NOMINAL = 15.3          # K/mW, our O'Donnell inversion of Fig. S10
# extra nominal H2 runs with higher MoSe2 conductivity (movie-constrained test, s06)
KAPPA_SCAN = [100.0, 150.0, 250.0, 400.0, 700.0, 1200.0]

# --- radial grid (fine inside the hole and beam, geometric outside) ---
r_fine = np.arange(0.0, 8e-6, 0.025e-6)
nf = len(r_fine)

rng = np.random.default_rng(SEED)
draws = []
# draws 0 and 1 are the nominal runs for the two calibration hypotheses:
#   H1 (cal_all=1): the CW shortfall applies to every absorber (precursor too)
#   H2 (cal_all=0): the shortfall is specific to bare MoSe2 at 77 K; precursor and
#                   graphene absorb their nominal metadata values
for i in range(N_MC + 2):
    d = {}
    for k, (lo, hi) in RANGES.items():
        d[k] = 0.5 * (lo + hi) if i < 2 else rng.uniform(lo, hi)
    # spot axes as 1/e^2 diameters (default) or FWHM diameters (half the draws)
    d["spot_is_fwhm"] = 0 if i < 2 else int(rng.random() < 0.5)
    if i < 2:
        d["cal_all"] = 1 - i
        d["cw_slope"] = CW_SLOPE_NOMINAL
    else:
        d["cal_all"] = int(rng.random() < 0.5)
    d["kind"] = "nominal" if i < 2 else "mc"
    draws.append(d)
for kap in KAPPA_SCAN:
    d = {}
    for k, (lo, hi) in RANGES.items():
        d[k] = 0.5 * (lo + hi)
    d["k_mose2"] = kap
    d["spot_is_fwhm"] = 0
    d["cal_all"] = 0
    d["cw_slope"] = CW_SLOPE_NOMINAL
    d["kind"] = "kscan"
    draws.append(d)

results = []
traces = {}
for i, d in enumerate(draws):
    # --- grid for this draw ---
    r_out = d["r_out"]
    rn = np.concatenate([r_fine, 8e-6 * np.geomspace(1.0, r_out / 8e-6, 160)[1:]])
    n = len(rn)
    rf = np.concatenate([[0.0], 0.5 * (rn[1:] + rn[:-1]), [1.02 * r_out]])
    area = np.pi * (rf[1:] ** 2 - rf[:-1] ** 2)
    hole = rn < A_HOLE
    i_edge = int(np.argmin(np.abs(rn - A_HOLE)))
    # --- beam: equivalent circular Gaussian, 1/e^2 radius w ---
    if d["spot_is_fwhm"]:
        w = np.sqrt(SPOT_A * SPOT_B) / 1.1774      # FWHM diameter -> 1/e^2 radius
    else:
        w = 0.5 * np.sqrt(SPOT_A * SPOT_B)
    beam = 2.0 / (np.pi * w ** 2) * np.exp(-2.0 * rn ** 2 / w ** 2) * area   # W per W

    # --- 1) CW calibration: bare MoSe2, 77 K, steady state, hole-averaged ---
    kt = np.where(hole, d["k_mose2"] * FIXED["t_mose2"],
                  d["k_mose2"] * FIXED["t_mose2"] + d["k_sin"] * T_SIN)
    g = 2 * np.pi * rf[1:-1] * 0.5 * (kt[1:] + kt[:-1]) / np.diff(rn)
    ab = np.zeros((3, n))
    ab[1, :-1] += g
    ab[1, 1:] += g
    ab[0, 1:] = -g
    ab[2, :-1] = -g
    ab[1, -1] += 2 * np.pi * rf[-1] * kt[-1] / (rf[-1] - rn[-1])
    absr = np.where(hole, d["abs_mose2"], d["abs_mose2"] + FIXED["abs_sin"])
    dT_cw = solve_banded((1, 1), ab, absr * beam * 1e-3)
    slope_geom = float(np.sum(dT_cw[hole] * area[hole]) / area[hole].sum())
    eta = d["cw_slope"] / slope_geom          # fraction of nominal absorption that heats

    for name, sub, pulse_ms in CASES:
        # --- layer sums for this substrate ---
        k_sub = d["k_graphene"] if sub == "graphene" else d["k_mose2"]
        t_sub = FIXED["t_graphene"] if sub == "graphene" else FIXED["t_mose2"]
        rc_sub = FIXED["rc_graphene"] if sub == "graphene" else FIXED["rc_mose2"]
        a_sub = d["abs_graphene"] if sub == "graphene" else d["abs_mose2"]
        kt_film = k_sub * t_sub + FIXED["k_prec"] * d["t_prec"]
        c_film = rc_sub * t_sub + FIXED["rc_prec"] * d["t_prec"]
        kt = np.where(hole, kt_film, kt_film + d["k_sin"] * T_SIN)
        cap = np.where(hole, c_film, c_film + d["rc_sin"] * T_SIN) * area
        # absorbed fraction: calibration applies to all absorbers, or to MoSe2 only
        if d["cal_all"]:
            a_eff = eta * (a_sub + d["abs_prec"])
        elif sub == "graphene":
            a_eff = a_sub + d["abs_prec"]
        else:
            a_eff = eta * a_sub + d["abs_prec"]
        absr = np.where(hole, a_eff, a_eff + FIXED["abs_sin"])
        src = absr * beam * POWER_MW * 1e-3      # W per node while the laser is on
        g = 2 * np.pi * rf[1:-1] * 0.5 * (kt[1:] + kt[:-1]) / np.diff(rn)
        g_sink = 2 * np.pi * rf[-1] * kt[-1] / (rf[-1] - rn[-1])
        eps = np.where(hole, 2 * FIXED["eps_film"], 2 * FIXED["eps_sin"])
        # --- time axis: geometric steps after laser on and after laser off ---
        t_on = pulse_ms * 1e-3
        t_cool = max(3 * t_on, 20e-3)
        seg1 = np.concatenate([[0.0], np.geomspace(2e-8, t_on, 450)])
        seg2 = t_on + np.geomspace(2e-8, t_cool, 450)
        tt = np.concatenate([seg1, seg2])
        T = np.full(n, T_START)
        rec_c = [T_START]
        rec_h = [T_START]
        rec_e = [T_START]
        prof_end = None
        for k in range(1, len(tt)):
            dt = tt[k] - tt[k - 1]
            on = tt[k] <= t_on + 1e-15
            # radiation, linearised about the previous step
            hr = eps * SIGMA_SB * area * 4 * T ** 3
            qr = eps * SIGMA_SB * area * (T ** 4 - T_START ** 4) - hr * (T - T_START)
            ab = np.zeros((3, n))
            ab[1] = cap / dt + hr
            ab[1, :-1] += g
            ab[1, 1:] += g
            ab[0, 1:] = -g
            ab[2, :-1] = -g
            ab[1, -1] += g_sink
            rhs = cap / dt * (T - T_START) - qr
            if on:
                rhs = rhs + src
            T = T_START + solve_banded((1, 1), ab, rhs)
            rec_c.append(T[0])
            rec_h.append(np.sum(T[hole] * area[hole]) / area[hole].sum())
            rec_e.append(T[i_edge])
            if abs(tt[k] - t_on) < 1e-15:
                prof_end = T.copy()
        rec_c = np.array(rec_c)
        rec_h = np.array(rec_h)
        rec_e = np.array(rec_e)
        k_end = len(seg1) - 1
        # --- one-temperature fit: dT = dT_ss (1 - exp(-t/tau)) on the hole average ---
        th = tt[1:k_end + 1]
        yh = rec_h[1:k_end + 1] - T_START
        best = (np.inf, 0, 0)
        for tau in np.geomspace(1e-10, 1e-1, 400):
            b = 1 - np.exp(-th / tau)
            wts = np.ones_like(th)                 # log-spaced samples: equal weight per decade
            amp = np.sum(wts * b * yh) / np.sum(wts * b * b)
            sse = np.sum(wts * (yh - amp * b) ** 2)
            if sse < best[0]:
                best = (sse, tau, amp)
        p_abs_hole = float(np.sum(src[hole]))
        G1 = p_abs_hole / best[2] if best[2] > 0 else np.nan
        results.append({"draw": i, "case": name, "T_end_centre": float(rec_c[k_end]),
                        "T_end_hole": float(rec_h[k_end]), "T_end_edge": float(rec_e[k_end]),
                        "centre_minus_edge": float(rec_c[k_end] - rec_e[k_end]),
                        "T_after_cool": float(rec_h[-1]), "eta": float(eta),
                        "slope_geom": slope_geom, "P_abs_hole_uW": p_abs_hole * 1e6,
                        "lumped_tau_s": float(best[1]), "lumped_G_W_per_K": float(G1),
                        "lumped_C_J_per_K": float(G1 * best[1]),
                        "spot_is_fwhm": d["spot_is_fwhm"], "cal_all": d["cal_all"],
                        "kind": d["kind"], "inputs": {k: float(d[k]) for k in RANGES}})
        if i < 2:
            traces["H%d|%s" % (2 - d["cal_all"], name)] = {"t": tt, "centre": rec_c, "hole": rec_h, "edge": rec_e,
                            "tau": best[1], "amp": best[2], "r": rn.copy(),
                            "profile_end": prof_end}
    if i % 50 == 0:
        print("draw", i, "eta %.3f" % eta)

# --- zero-power check (nominal draw, MoSe2, 10 ms) ---
d = draws[0]
rn = np.concatenate([r_fine, 8e-6 * np.geomspace(1.0, d["r_out"] / 8e-6, 160)[1:]])
n = len(rn)
rf = np.concatenate([[0.0], 0.5 * (rn[1:] + rn[:-1]), [1.02 * d["r_out"]]])
area = np.pi * (rf[1:] ** 2 - rf[:-1] ** 2)
hole = rn < A_HOLE
kt_film = d["k_mose2"] * FIXED["t_mose2"] + FIXED["k_prec"] * d["t_prec"]
kt = np.where(hole, kt_film, kt_film + d["k_sin"] * T_SIN)
c_film = FIXED["rc_mose2"] * FIXED["t_mose2"] + FIXED["rc_prec"] * d["t_prec"]
cap = np.where(hole, c_film, c_film + d["rc_sin"] * T_SIN) * area
g = 2 * np.pi * rf[1:-1] * 0.5 * (kt[1:] + kt[:-1]) / np.diff(rn)
Tz = np.full(n, T_START)
for dt in np.geomspace(1e-8, 1e-3, 200):
    ab = np.zeros((3, n))
    ab[1] = cap / dt
    ab[1, :-1] += g
    ab[1, 1:] += g
    ab[0, 1:] = -g
    ab[2, :-1] = -g
    ab[1, -1] += 2 * np.pi * rf[-1] * kt[-1] / (rf[-1] - rn[-1])
    Tz = T_START + solve_banded((1, 1), ab, cap / dt * (Tz - T_START))
zero_dev = float(np.abs(Tz - T_START).max())
print("zero-power check: max |T - 298 K| after 200 steps = %.2e K" % zero_dev)

# --- summarise ranges (5-95 %) ---
summary = {"power_mW": POWER_MW, "zero_power_max_dev_K": zero_dev, "cases": {}}
for name, sub, pulse_ms in CASES:
    rr = [x for x in results if x["case"] == name]
    nom = rr[0]
    nom2 = rr[1]
    mc = [x for x in rr if x["kind"] == "mc"]
    s = {}
    for key in ["T_end_hole", "T_end_centre", "centre_minus_edge", "lumped_tau_s",
                "lumped_G_W_per_K", "lumped_C_J_per_K", "P_abs_hole_uW", "T_after_cool"]:
        v = np.array([x[key] for x in mc])
        s[key] = {"nominal": nom[key], "p05": float(np.percentile(v, 5)),
                  "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}
    s["nominal_H2"] = {"T_end_hole": nom2["T_end_hole"], "T_end_centre": nom2["T_end_centre"],
                       "centre_minus_edge": nom2["centre_minus_edge"]}
    # split by calibration-transfer assumption (the dominant uncertainty)
    for flag in [0, 1]:
        v = np.array([x["T_end_hole"] for x in mc if x["cal_all"] == flag])
        if len(v) > 0:
            s["T_end_hole_cal_all_%d" % flag] = [float(np.percentile(v, 5)),
                                                 float(np.percentile(v, 95))]
    summary["cases"][name] = s
    print("%-18s end-of-pulse hole T: H1 %.0f K [%.0f-%.0f], H2 %.0f K [%.0f-%.0f] | "
          "centre-edge H1 %.0f K, H2 %.0f K"
          % (name, nom["T_end_hole"], *s["T_end_hole_cal_all_1"], nom2["T_end_hole"],
             *s["T_end_hole_cal_all_0"], nom["centre_minus_edge"], nom2["centre_minus_edge"]))
summary["eta"] = {"nominal": results[0]["eta"],
                  "p05": float(np.percentile([x["eta"] for x in results if x["kind"] == "mc"], 5)),
                  "p95": float(np.percentile([x["eta"] for x in results if x["kind"] == "mc"], 95))}
summary["cw_geometry_only_K_per_mW"] = results[0]["slope_geom"]
json.dump(summary, open(R + "heat_summary.json", "w"), indent=1)
json.dump(results, open(R + "heat_mc.json", "w"))
tr_out = {}
for k, v in traces.items():
    key = k.replace(" ", "_").replace(",", "").replace("|", "_")
    tr_out[key] = np.c_[v["t"], v["centre"], v["hole"], v["edge"]]
    tr_out[key + "_profile"] = np.c_[v["r"], v["profile_end"]]
np.savez(R + "heat_traces_nominal.npz", **tr_out)
print("eta nominal %.3f; geometry-only CW slope %.0f K/mW" % (results[0]["eta"],
                                                              results[0]["slope_geom"]))

# --- figure: heating/cooling curves, both hypotheses ---
fig, axs = plt.subplots(1, 3, figsize=(19, 5))
cols = {"S1 graphene, 10 ms": "tab:gray", "S2 MoSe2, 10 ms": "tab:blue",
        "S2 MoSe2, 300 us": "tab:red"}
for hyp, ls in [("H1", "-"), ("H2", "--")]:
    for name, sub, pulse_ms in CASES:
        tr = traces[hyp + "|" + name]
        t_ms = tr["t"] * 1e3
        lab = "%s %s: %.0f K" % (hyp, name, tr["hole"][len(tr["t"]) // 2 - 1 + 1])
        axs[0].plot(t_ms, tr["hole"], color=cols[name], lw=2, ls=ls, label=lab)
        axs[1].semilogx(np.maximum(t_ms, 1e-6), tr["hole"], color=cols[name], lw=2, ls=ls)
        if hyp == "H2":
            t_on = pulse_ms * 1e-3
            x = np.clip(tr["t"] / tr["tau"], 0, 50)
            lump_on = T_START + tr["amp"] * (1 - np.exp(-x))
            lump_end = T_START + tr["amp"] * (1 - np.exp(-min(t_on / tr["tau"], 50)))
            xo = np.clip((tr["t"] - t_on) / tr["tau"], 0, 50)
            lump = np.where(tr["t"] <= t_on, lump_on, T_START + (lump_end - T_START) * np.exp(-xo))
            axs[1].semilogx(np.maximum(t_ms, 1e-6), lump, color=cols[name], lw=1, ls=":")
axs[0].axhline(T_START, color="k", lw=0.6)
axs[0].set_xlabel("time from laser on (ms)")
axs[0].set_ylabel("hole-averaged temperature (K)")
axs[0].set_title("9.2 mW, nominal: H1 solid, H2 dashed")
axs[0].legend(fontsize=7)
axs[0].set_xlim(0, 25)
axs[1].set_xlabel("time from laser on (ms, log)")
axs[1].set_ylabel("hole-averaged temperature (K)")
axs[1].set_title("log time; dotted = one-temperature (C, G) fit to H2")
for name, sub, pulse_ms in CASES:
    for flag, hatch in [(1, None), (0, "//")]:
        v = [x["T_end_hole"] for x in results if x["kind"] == "mc" and x["case"] == name and x["cal_all"] == flag]
        axs[2].hist(v, bins=25, alpha=0.45, color=cols[name], hatch=hatch,
                    label="%s, H%d" % (name, 2 - flag))
axs[2].set_xlabel("end-of-pulse hole temperature (K)")
axs[2].set_ylabel("Monte Carlo draws")
axs[2].set_title("ranges: H1 plain, H2 hatched")
axs[2].legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG + "f02_heating_curves.png", dpi=90)
print("saved f02")
