"""Extra physics checks raised in review: support (SiN) heating, film islands on graphene,
Se loss, pulse memory in the power staircase, cooling rate and latent heat of crystallization.
Writes outputs/extra_checks.csv and prints a short summary. Run: python extra_checks.py
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import heatmodel as hm

OUT = Path(__file__).resolve().parent / "outputs"
LATENT_J_PER_KG = (50e3, 200e3)   # our bracket for crystallization enthalpy of amorphous chalcogenide films


def _end(case, P_mW, t_on, t_end=None):
    g = hm.Grid(case)
    ts, ob, _ = g.pulse(P_mW * 1e-3, t_on, t_end or t_on * 1.5)
    return g, ts, ob, int(np.searchsorted(ts, t_on * (1 - 1e-12)))


def plausible():
    d = pd.read_csv(OUT / "scenarios.csv")
    scen = hm.scenarios()
    return [(i, scen[i]) for i in sorted(set(d[d.plausible & (d.substrate == "MoSe2")].scenario))]


def support_share(sc, P=9.2):
    """Share of the hole's rise that comes from light absorbed on the SiN web around it."""
    rows = []
    for i, s in sc:
        for sub, kg in (("MoSe2", 600), ("graphene", 600), ("graphene", 2500)):
            c = hm.case_for(sub, s["case"], kg)
            g = hm.Grid(c)
            n_in = int(np.sum(g.rc < c.R)) if hasattr(g, "rc") else 80
            P_in, P_out = g.q[:n_in].sum(), g.q[n_in:].sum()
            c0 = replace(c, A_prec_web=0.0, A_sin=0.0)
            r = {}
            for t in (10e-3, 300e-6):
                _, _, ob, j = _end(c, P, t)
                _, _, ob0, j0 = _end(c0, P, t)
                r[t] = 1 - ob0.avg[j0] / ob.avg[j]
            rows.append(dict(check="support_share", substrate=sub, k_graphene=kg if sub == "graphene" else np.nan,
                             scenario=i, prec_on_web=s["prec_on_web"], value_a=P_in / (P_in + P_out),
                             value_b=r[10e-3], value_c=r[300e-6],
                             meaning="a: fraction of absorbed power in hole; b, c: share of hole rise from web at 10 ms, 300 us"))
    return pd.DataFrame(rows)


GRAPHENE_STATES = [("as deposited", .05, .05, 0.0), ("crystalline 2 %", .02, .05, 49.0), ("crystalline 10 %", .10, .05, 49.0),
                   ("islands, half coverage, particles 10 %", .05, .05, 0.0), ("W particles, full cover 10 %", .10, .05, 0.0),
                   ("film gone", 0.0, .05, 0.0)]


def graphene_states(sc, P=17.1):
    """Graphene at its damage onset (17.1 mW, 10 ms). Islands enter as coverage x particle absorptance, no conduction."""
    rows = []
    for lab, ah, aw, kf in GRAPHENE_STATES:
        for i, s in sc:
            for kg in hm.K_GRAPHENE:
                c = hm.case_for("graphene", s["case"], kg, A_prec=ah, A_prec_web=aw, k_prec=kf)
                _, _, ob, j = _end(c, P, 10e-3)
                rows.append(dict(check="graphene_state", substrate="graphene", k_graphene=kg, scenario=i, state=lab,
                                 value_a=hm.T0 + ob.avg[j], value_b=ob.centre[j] - ob.rim[j],
                                 meaning="a: end-of-pulse hole-average K; b: centre minus edge K"))
    return pd.DataFrame(rows)


def nominal_mose2():
    import run_all as ra
    return next(x for x in ra.nominal_case("MoSe2") if isinstance(x, hm.Case))


def se_loss(nom, P=9.2, factor=0.56):
    """Se/W 4.2 -> 1.9 removes ~44 % of film atoms: scale the film heat capacity and compare."""
    base = hm.LAYERS["aWSex"].copy()
    rows = []
    try:
        for f in (1.0, factor):
            hm.LAYERS["aWSex"] = dict(base, rho=base["rho"] * f)
            for t in (30e-9, 1e-6, 300e-6, 10e-3):
                _, _, ob, j = _end(nom, P, t)
                rows.append(dict(check="se_loss_heat_capacity", substrate="MoSe2", state=f"C_film x{f}", pulse_s=t,
                                 value_a=hm.T0 + ob.avg[j], meaning="a: end-of-pulse hole-average K"))
    finally:
        hm.LAYERS["aWSex"] = base
    return pd.DataFrame(rows)


def memory_cooling_latent(nom, P=9.2):
    g, ts, ob, j = _end(nom, P, 10e-3, 2.0)
    k1, k2 = np.searchsorted(ts, 10e-3 + 1e-6), np.searchsorted(ts, 10e-3 + 1e-3)
    T_100ns = np.interp(10e-3 + 1e-7, ts, ob.avg.values)   # drop in the first 100 ns, interpolated
    pre = hm.LAYERS["aWSex"]; area = np.pi * nom.R ** 2
    m_hole = pre["rho"] * pre["t"] * area
    n_in = 80
    P_abs = P * 1e-3 * g.q[:n_in].sum()
    C_hole = sum(L["rho"] * L["c"] * L["t"] for L in (hm.LAYERS["MoSe2"], pre)) * area
    rows = [dict(check="pulse_memory", value_a=ob.avg.iloc[-1], value_b=ob.avg[j], meaning="a: rise left 2 s after a 10 ms pulse (K); b: peak rise (K)"),
            dict(check="cooling", value_a=ob.avg[j] - ob.avg[k1], value_b=ob.avg[j] - ob.avg[k2], value_c=ob.avg[j] - T_100ns,
                 meaning="a: drop in first 1 us (K); b: drop in first 1 ms (K); c: drop in first 100 ns (K)")]
    for L in LATENT_J_PER_KG:
        Q = m_hole * L
        rows.append(dict(check="latent_heat", state=f"{L/1e3:.0f} J/g", value_a=Q / (P_abs * 10e-3), value_b=Q / (P_abs * 300e-6),
                         value_c=Q / C_hole, value_d=Q / 1e-6 / P_abs,
                         meaning="a, b: latent heat / energy absorbed in hole per 10 ms, 300 us pulse; c: K spike if released at once; d: extra power fraction if released over 1 us"))
    return pd.DataFrame(rows)


def single_pulse_vs_staircase():
    """Fig. S4: one 300 us pulse at 28 mW gave the same crystalline film as the 10 ms staircase (epitaxy by 13.5 mW,
    dewetting beyond 14 mW). Linear scaling of the plausible end-of-pulse ranges at 9.2 mW."""
    cs = pd.read_csv(OUT / "case_summary.csv").set_index(["case", "scenarios"])
    r300 = cs.loc[("S2 MoSe2, 300 µs", "plausible")]; r10 = cs.loc[("S2 MoSe2, 10 ms", "plausible")]
    s = lambda r, k: (r[k] - hm.T0) / 9.2
    rows = []
    for lab, r, P in (("single 300 us at 28 mW", r300, 28.0), ("10 ms at 13.5 mW (epitaxy)", r10, 13.5), ("10 ms at 14.9 mW (dewetted)", r10, 14.9)):
        rows.append(dict(check="single_pulse_vs_staircase", state=lab, value_a=hm.T0 + s(r, "end_avg_K_min") * P,
                         value_b=hm.T0 + s(r, "end_avg_K_max") * P, meaning="a, b: end-of-pulse hole-average range (K), as-deposited film optics"))
    return pd.DataFrame(rows)


def run():
    sc = plausible(); nom = nominal_mose2()
    parts = [support_share(sc), graphene_states(sc), se_loss(nom), memory_cooling_latent(nom), single_pulse_vs_staircase()]
    out = pd.concat(parts, ignore_index=True); out.to_csv(OUT / "extra_checks.csv", index=False)
    ss = parts[0].groupby(["substrate", "k_graphene", "prec_on_web"], dropna=False)[["value_a", "value_b", "value_c"]].agg(["min", "max"]).round(2)
    print("Support (SiN web) share: a = power absorbed in hole / total; b, c = share of hole rise from the web at 10 ms, 300 µs")
    print(ss.to_string())
    print("\nGraphene at 17.1 mW, 10 ms, by film state (end-of-pulse hole average K; centre minus edge K):")
    print(parts[1].groupby("state", sort=False).agg(T_min=("value_a", "min"), T_max=("value_a", "max"),
                                                       dce_min=("value_b", "min"), dce_max=("value_b", "max")).round(0).to_string())
    print("\nSe loss (film heat capacity x0.56), nominal MoSe2 9.2 mW:")
    print(parts[2].pivot_table(index="pulse_s", columns="state", values="value_a").round(1).to_string())
    print("\nPulse memory, cooling, latent heat (nominal MoSe2, 9.2 mW):")
    print(parts[3].drop(columns=[c for c in ("substrate", "k_graphene", "scenario", "prec_on_web", "pulse_s") if c in parts[3]]).to_string(index=False))
    print("\nSingle pulse vs staircase (MoSe2):")
    print(parts[4][["state", "value_a", "value_b"]].round(0).to_string(index=False))
    return out


if __name__ == "__main__":
    run()
