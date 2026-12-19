import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- settings ---
D = "data/"
R = "results/"
FIG = "fig/f01_cw_thermometry.png"
T0 = 77.0                      # mount temperature (K)
KB = 8.617e-5                  # eV/K
# O'Donnell-Chen bandgap law for the monolayer MoSe2 A exciton (Ross et al., Nat. Commun. 2013)
S_HR = 1.93                    # dimensionless coupling
HW = 0.0159                    # average phonon energy (eV)
# alternative: linear slope often quoted near room temperature (eV/K)
LIN_SLOPES = [-0.30e-3, -0.40e-3]
P_FIT_MAX = 17.0               # fit the low-power part, where heating is closest to linear

# --- load digitized EELS peaks ---
df = pd.read_csv(D + "figure-s10-cw-mose2-eels.csv")
P = df["reported_laser_power_mW"].values
E = df["approx_exciton_A_peak_eV"].values

# --- invert O'Donnell law: E(T) - E(T0) = -S*hw*[coth(hw/2kT) - coth(hw/2kT0)] ---
Tg = np.linspace(20.0, 1200.0, 20000)
shape = -S_HR * HW * (1.0 / np.tanh(HW / (2 * KB * Tg)))
shape0 = -S_HR * HW * (1.0 / np.tanh(HW / (2 * KB * T0)))
dE_grid = shape - shape0                      # monotonic decreasing with T
T_od = np.interp(-(E - E[0]), -dE_grid, Tg)   # temperature for each measured shift
rows = []
for p, e, t in zip(P, E, T_od):
    rows.append({"P_mW": float(p), "E_eV": float(e), "T_odonnell_K": float(t)})

# --- slopes (K per mW) through the origin, low-power points ---
sel = P <= P_FIT_MAX
slope_od = float(np.sum(P[sel] * (T_od[sel] - T0)) / np.sum(P[sel] ** 2))
slopes = {"odonnell": slope_od}
for s in LIN_SLOPES:
    Tl = T0 + (E - E[0]) / s
    slopes["linear_%.2f_meV_per_K" % (-s * 1e3)] = float(np.sum(P[sel] * (Tl[sel] - T0))
                                                           / np.sum(P[sel] ** 2))
for k, v in slopes.items():
    print("CW heating slope (%s): %.1f K/mW" % (k, v))
print("T at 9.2 mW (O'Donnell): %.0f K" % float(np.interp(9.2, P, T_od)))
json.dump({"points": rows, "slopes_K_per_mW": slopes, "published_K_per_mW": 17.0},
          open(R + "cw_thermometry.json", "w"), indent=1)

# --- figure ---
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(P, E, "o-")
ax[0].set_xlabel("CW laser power (mW)")
ax[0].set_ylabel("A exciton peak (eV)")
ax[0].set_title("Fig. S10 EELS, bare MoSe2, 77 K mount")
ax[1].plot(P, T_od - T0, "o", label="O'Donnell inversion")
pp = np.linspace(0, P.max(), 50)
ax[1].plot(pp, slope_od * pp, "-", label="fit %.1f K/mW" % slope_od)
ax[1].plot(pp, 17.0 * pp, "--", label="published ~17 K/mW")
ax[1].set_xlabel("CW laser power (mW)")
ax[1].set_ylabel("temperature rise (K)")
ax[1].legend()
fig.tight_layout()
fig.savefig(FIG, dpi=90)
print("saved", FIG)
