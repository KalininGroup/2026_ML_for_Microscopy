"""2.9 baseline: lumped heat balance  C dDT/dt = P_abs(t) - G DT  (equation from start-here.html).

Every physical value is read from the starter package. Nothing is taken from
literature. Where the package has no value, the script says so and does not
substitute one.

usage: python -I t29_lumped.py <unzipped starter dir> [power_mW] [out_png]
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import dblquad, solve_ivp

D = Path(sys.argv[1])
P_MW = float(sys.argv[2]) if len(sys.argv) > 2 else 9.2
OUT = sys.argv[3] if len(sys.argv) > 3 else None

# ---- values from the package --------------------------------------------
html = (D / "start-here.html").read_text()
text = re.sub(r"<[^>]+>", " ", html)
T0_K = float(re.search(r"starting at (\d+)\s*K", text).group(1))
CW_K_PER_MW = float(re.search(r"about (\d+)\s*K/mW", text).group(1))
meta = {r["record_id"]: r for r in csv.DictReader(open(D / "published-exposure-metadata.csv"))}
s10 = list(csv.DictReader(open(D / "figure-s10-cw-mose2-eels.csv")))
CW_MOUNT_K = float(s10[0]["mount_temperature_K"])


def f(row, k):
    return float(row[k])


print("== parameter values and where each came from")
print(f"T0 = {T0_K} K                      start-here.html ('starting at 298 K')")
print(f"CW reference = {CW_K_PER_MW} K/mW           start-here.html ('about 17 K/mW', bare suspended MoSe2)")
print(f"CW mount temperature = {CW_MOUNT_K} K     figure-s10-cw-mose2-eels.csv")
for rid in ("S1-c", "S2-c"):
    r = meta[rid]
    print(f"{rid} ({r['substrate']}): power {r['reported_laser_power_mW']} mW, pulse {r['pulse_width_ms']} ms, "
          f"spot a/b {r['reported_spot_a_um']}/{r['reported_spot_b_um']} um, hole {r['grid_hole_diameter_um']} um, "
          f"tilt {r['grid_tilt_deg']} deg, A_substrate {r['estimated_substrate_absorptance_at_785nm_pct_low']}-"
          f"{r['estimated_substrate_absorptance_at_785nm_pct_high']} %, A_precursor "
          f"{r['estimated_initial_precursor_absorptance_at_785nm_pct']} %, A_grid "
          f"{r['estimated_grid_absorptance_at_785nm_pct']} %   published-exposure-metadata.csv")
print("pulse widths: 10 ms (metadata + figure-s5-pulse-schedule.csv), 300 us (start-here.html case table)")


# ---- Gaussian beam: fraction of beam power landing on one suspended hole --
def hole_fraction(a_um, b_um, hole_d_um):
    """Elliptical Gaussian exp(-2x^2/a^2 - 2y^2/b^2), a/b treated as 1/e^2 radii, centred on the hole."""
    R = hole_d_um / 2
    num, _ = dblquad(lambda y, x: np.exp(-2 * x * x / a_um**2 - 2 * y * y / b_um**2),
                     -R, R, lambda x: -np.sqrt(R * R - x * x), lambda x: np.sqrt(R * R - x * x))
    return num / (np.pi * a_um * b_um / 2)


r1, r2 = meta["S1-c"], meta["S2-c"]
a, b, hole = f(r2, "reported_spot_a_um"), f(r2, "reported_spot_b_um"), f(r2, "grid_hole_diameter_um")
frac = hole_fraction(a, b, hole)
frac_alt = hole_fraction(a / 2, b / 2, hole)
print("\n== Gaussian beam")
print(f"fraction of beam power inside one {hole} um hole, a/b read as 1/e^2 RADII: {frac:.4f}")
print(f"same, a/b read as 1/e^2 DIAMETERS (convention is not stated in the package): {frac_alt:.4f}")
print("modelled region = film over one hole (choice of region is a modelling assumption)")

# ---- absorbed power ------------------------------------------------------
A_prec = f(r2, "estimated_initial_precursor_absorptance_at_785nm_pct") / 100
A_gr = f(r1, "estimated_substrate_absorptance_at_785nm_pct_low") / 100
A_mo = np.array([f(r2, "estimated_substrate_absorptance_at_785nm_pct_low"),
                 f(r2, "estimated_substrate_absorptance_at_785nm_pct_high")]) / 100
# assumption: thin-film absorptances of precursor and substrate add
A_tot = {"S1 graphene": np.array([A_gr + A_prec, A_gr + A_prec]), "S2 MoSe2": A_mo + A_prec}
print("\n== absorbed power at", P_MW, "mW (absorptance of precursor + substrate added: modelling assumption)")
for k, A in A_tot.items():
    pabs = P_MW * 1e-3 * frac * A
    print(f"{k}: A_total {A[0]*100:.1f}-{A[1]*100:.1f} %  P_abs {pabs[0]*1e6:.2f}-{pabs[1]*1e6:.2f} uW")

# ---- G: fitted to the CW reference (bare MoSe2) --------------------------
# steady state: DT = P_abs / G  ->  G = frac * A_bare / (17 K/mW)
G = frac * A_mo / (CW_K_PER_MW * 1e3)  # W/K per W incident -> W/K
print("\n== G (effective conductance), FITTED to the CW reference, not independent")
print(f"G = {G[0]*1e9:.1f}-{G[1]*1e9:.1f} nW/K for bare-MoSe2 absorptance {A_mo[0]*100:.0f}-{A_mo[1]*100:.0f} %")
print(f"CW check: modelled steady-state rise per mW = {(frac*A_mo/G/1e3)[0]:.1f} K/mW vs published {CW_K_PER_MW} K/mW "
      "(identical by construction because G was fitted to it)")
print(f"caveat: fitted at a {CW_MOUNT_K:.0f} K mount on bare MoSe2, applied at {T0_K:.0f} K to a WSex-coated film")

# ---- steady-state rise = upper bound on end-of-pulse rise -----------------
print("\n== steady-state rise DT_ss = P_abs/G at", P_MW, "mW (ceiling for any pulse width)")
ss = {}
for k, A in A_tot.items():
    # A_substrate and the bare-MoSe2 absorptance used for G move together for S2
    lo = P_MW * 1e-3 * frac * A[1] / G[1]
    hi = P_MW * 1e-3 * frac * A[0] / G[0]
    if k.startswith("S1"):
        lo, hi = P_MW * 1e-3 * frac * A[0] / G[1], P_MW * 1e-3 * frac * A[0] / G[0]
    ss[k] = (min(lo, hi), max(lo, hi))
    note = "  [G borrowed from bare MoSe2: package has no graphene conductance]" if k.startswith("S1") else ""
    print(f"{k}: DT_ss {ss[k][0]:.0f}-{ss[k][1]:.0f} K  (T {T0_K+ss[k][0]:.0f}-{T0_K+ss[k][1]:.0f} K){note}")


# ---- time dependence -----------------------------------------------------
def lumped(p_abs_W, width_s, G_W_per_K, C_J_per_K, t_end_s, n=2000):
    """Heating and cooling curve. Needs C, which the package does not give."""
    tau = C_J_per_K / G_W_per_K
    t = np.linspace(0, t_end_s, n)
    sol = solve_ivp(lambda tt, y: ((p_abs_W if tt <= width_s else 0.0) - G_W_per_K * y) / C_J_per_K,
                    (0, t_end_s), [0.0], t_eval=t, max_step=min(width_s, tau) / 20)
    return t, sol.y[0]


print("\n== zero-power check (ODE integrated in units of tau, so no C needed)")
sol = solve_ivp(lambda s, y: 0.0 - y, (0, 10), [0.0], t_eval=np.linspace(0, 10, 200))
print(f"max |DT| with P = 0: {np.abs(sol.y[0]).max():.3e} K  -> film stays at {T0_K} K")

print("\n== BLOCKED: heating and cooling curves in seconds, and end-of-pulse rise")
print("missing value: C (effective heat capacity of the modelled region), equivalently tau = C/G.")
print("the package has no film thickness, density, specific heat, thermal conductivity or any transient.")
print("end-of-pulse rise = DT_ss * (1 - exp(-width/tau)); without tau only this relation is known:")
print("  x = 10 ms / tau   frac of DT_ss at 10 ms   frac of DT_ss at 300 us   (dimensionless sweep, not a result)")
for x in (0.1, 1, 10, 100, 1000):
    print(f"  {x:>8}          {1-np.exp(-x):.3f}                  {1-np.exp(-x*0.3/10):.3f}")

if OUT:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = np.linspace(0, 6, 600)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for x in (0.03, 0.3, 1, 3):
        y = np.where(s <= x, 1 - np.exp(-s), (1 - np.exp(-x)) * np.exp(-(s - x)))
        ax.plot(s, y, label=f"pulse width = {x} tau")
    ax.set_xlabel("time since laser on, in units of tau = C/G (C not in package)")
    ax.set_ylabel("DT / DT_ss")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT, dpi=120)
    print("\nwrote", OUT)
