"""Benchmarks of the heat solver against published laser-heating experiments on suspended 2D membranes.

B1  Steady state, same material and hole size as the challenge.
    Zhang et al., ACS Appl. Mater. Interfaces 7, 25923 (2015), doi:10.1021/acsami.5b08580.
    Monolayer MoSe2 suspended over a 2.5 um hole in SiO2/Si, 633 nm laser, Gaussian spot exp(-2 r^2/r0^2) with
    r0 = 0.46 and 0.62 um, Raman thermometry weighted by the laser profile. Reported: suspended kappa = 59 W/m K,
    supported kappa_s = 24 W/m K, interfacial conductance g = 0.09 MW/m^2 K; measured power shift rates
    0.1226 cm-1/uW (suspended), 0.0443 and 0.0285 cm-1/uW (supported, r0 = 0.46 and 0.62 um), temperature
    coefficients 0.0141 (suspended) and 0.0111 cm-1/K (supported). Test: with their kappa, kappa_s and g in our
    solver, does the Raman-weighted temperature rise per absorbed uW match the measured shift / coefficient?

B2  Transient, suspended monolayer membranes.
    Dolleman et al., Phys. Rev. Materials 2, 114008 (2018), doi:10.1103/PhysRevMaterials.2.114008.
    Monolayer MoS2 drums, 5 and 8 um diameter, heated by a focused modulated laser, edge held by SiO2/Si.
    Measured thermal time constants 126 ns (5 um) and 253 ns (8 um); with rho = 5060 kg/m^3 and
    c = 373.5 J/kg K they report kappa = 19.8 and 24.7 W/m K. Test: with those inputs, does our transient
    solver give the measured time constants?

B3  Slow support mode (cross-check, not a direct data comparison).
    Snell et al., arXiv:2110.00080: measured thermal response of mm-size SiN membranes follows the frame-limited
    conduction time rho c L^2 / (2 pi^2 k) (radiation added for large membranes). Test: does the holey-SiN web in
    our TEM model settle on the time this formula gives for a 0.5 mm window?
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heatmodel as hm

OUT = Path(__file__).resolve().parent / "outputs"
hm.LAYERS.setdefault("MoS2", dict(t=0.615e-9, rho=5060.0, c=373.5))   # Dolleman et al. values


def raman_weighted(g, dT, r0):
    w = np.exp(-2 * g.rc ** 2 / r0 ** 2) * g.area
    return float(np.sum(dT * w) / np.sum(w))


def b1_zhang():
    t = hm.LAYERS["MoSe2"]["t"]
    meas = {("suspended", 0.46e-6): 0.1226 / 0.0141, ("supported", 0.46e-6): 0.0443 / 0.0111, ("supported", 0.62e-6): 0.0285 / 0.0111}
    rows = []
    for (kind, r0), K_per_uW in meas.items():
        if kind == "suspended":
            c = hm.Case(substrate="MoSe2", k_sub=59.0, A_sub=1.0, precursor=False, hole_d=2.5e-6, window=50e-6 * np.sqrt(np.pi),
                        spot_a=r0, spot_b=r0, K_out_sheet=24.0 * t, C_out_sheet=0.0, g_sink=0.09e6, A_out_sheet=1.0)
        else:
            c = hm.Case(substrate="MoSe2", k_sub=24.0, A_sub=1.0, precursor=False, hole_d=0.02e-6, window=50e-6 * np.sqrt(np.pi),
                        spot_a=r0, spot_b=r0, K_out_sheet=24.0 * t, C_out_sheet=0.0, g_sink=0.09e6, A_out_sheet=1.0)
        g = hm.Grid(c, n_in=80 if kind == "suspended" else 10, n_out=400)
        P_abs = g.q.sum() * 1e-6                       # A_sub = 1: all light counted as absorbed; scale to 1 uW absorbed
        dT = g.steady(1e-6 / g.q.sum())
        rows.append(dict(benchmark="B1 Zhang 2015, 1L MoSe2, steady", case=f"{kind}, r0 = {r0*1e6:.2f} um",
                         measured=K_per_uW, model=raman_weighted(g, dT, r0), unit="K per absorbed uW (Raman-weighted)"))
        if kind == "suspended":   # the other spot, measured rate not separated by spot in the paper
            c2 = replace(c, spot_a=0.62e-6, spot_b=0.62e-6); g2 = hm.Grid(c2, 80, 400); d2 = g2.steady(1e-6 / g2.q.sum())
            rows.append(dict(benchmark="B1 Zhang 2015, 1L MoSe2, steady", case="suspended, r0 = 0.62 um (no separate measurement)",
                             measured=np.nan, model=raman_weighted(g2, d2, 0.62e-6), unit="K per absorbed uW (Raman-weighted)"))
    return rows


def step_tau(g, t_end):
    ts, ob, _ = g.pulse(1e-6, t_end, t_end * 1.0001, n=400, t_first=1e-12)
    m = ts <= t_end
    y = ob.avg.values[m]; t = ts[m]; yinf = y[-1]
    t63 = float(np.interp(1 - np.exp(-1), y / yinf, t))
    # least-squares single exponential on the rising part
    taus = np.geomspace(t63 / 5, t63 * 5, 400)
    err = [np.sum((y / yinf - (1 - np.exp(-t / tau))) ** 2) for tau in taus]
    return t63, float(taus[int(np.argmin(err))])


def b2_dolleman():
    rows = []
    for d_um, k, tau_meas in ((5.0, 19.8, 126e-9), (8.0, 24.7, 253e-9)):
        a = d_um * 1e-6 / 2
        c = hm.Case(substrate="MoS2", k_sub=k, A_sub=1.0, precursor=False, hole_d=2 * a, window=1.5 * a * np.sqrt(np.pi),
                    spot_a=0.5e-6, spot_b=0.5e-6, K_out_sheet=1e3, C_out_sheet=0.0, g_sink=1e15)
        g = hm.Grid(c, n_in=120, n_out=40)
        t63, tfit = step_tau(g, 50 * tau_meas)
        rows.append(dict(benchmark="B2 Dolleman 2018, 1L MoS2 drum, transient", case=f"{d_um:.0f} um drum, step response",
                         measured=tau_meas * 1e9, model=tfit * 1e9, unit="ns (single-exponential fit, membrane average)",
                         note=f"63 % rise at {t63*1e9:.0f} ns"))
    return rows


def b3_support():
    c = hm.Case(substrate="MoSe2")
    phi = c.phi
    k_eff = c.k_sin * (1 - phi) / (1 + phi); rc_eff = (1 - phi) * hm.SIN["rho"] * hm.SIN["c"]
    side = c.window
    tau_formula = rc_eff * side ** 2 / (2 * np.pi ** 2 * k_eff)
    # our model: hole response after the membrane part is over, uniform-ish heating of the web by a wide beam
    cw = replace(c, spot_a=150e-6, spot_b=150e-6, A_sub=0.0, A_sin=1.0, precursor=False)
    g = hm.Grid(cw)
    t63, tfit = step_tau(g, 0.2)
    return [dict(benchmark="B3 support time, holey SiN 0.5 mm window", case="frame-limited conduction (Snell et al. formula) vs model",
                 measured=tau_formula * 1e3, model=tfit * 1e3, unit="ms", note=f"formula, not a measurement; 63 % rise at {t63*1e3:.1f} ms")]


def run():
    rows = b1_zhang() + b2_dolleman() + b3_support()
    d = pd.DataFrame(rows)
    d["model_over_measured"] = d.model / d.measured
    d.to_csv(OUT / "benchmarks.csv", index=False)
    pd.set_option("display.width", 220)
    print(d[["benchmark", "case", "measured", "model", "model_over_measured", "unit"]].round(3).to_string(index=False))
    return d


if __name__ == "__main__":
    run()
