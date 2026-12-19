"""Composite (heterostructure) optics, kept apart from the main results.

The main runs add the layers' absorptances. Here we replace that with thin-film optics:
  1. measured room-temperature n, k of monolayer WSe2 and MoSe2 (Hsu et al., Adv. Opt. Mater. 7, 1900239 (2019);
     Gu et al., Nanoscale 11, 22762 (2019) as a second WSe2 set; CC0 tables from the refractiveindex.info database),
  2. a transfer matrix for the free-standing stack (WSe2 on MoSe2) at 785 nm,
  3. a rigid shift of each spectrum with temperature: WSe2 by the Varshni fit of Arora et al. (Nanoscale 2015),
     MoSe2 by the CW EELS data of this challenge (-5.8 meV/mW over 17 K/mW),
  4. the amorphous precursor's 5 % (UV-Vis on quartz) converted to a free-standing film and to a film on 200 nm SiN.
The heating model is unchanged. Composite absorptances are fed into it, and for the crystalline film the
end-of-pulse temperature is solved self-consistently with A(T) (absorptance evaluated at the hole-average T).

Assumptions (also in REPORT.md): rigid spectral shift (no extra broadening with T), no interlayer electronic
coupling (each layer keeps its own measured n, k), normal incidence, the MoSe2 calibration (eta or g) kept as fitted.
Writes outputs/composite_*.csv and outputs/fig6_composite.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heatmodel as hm
import stages

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OPT = HERE / "data" / "optics"
LAM = 785e-9
E_LASER = 1239.84 / 785.0
D_WSE2, D_MOSE2 = 0.649e-9, 0.646e-9     # effective monolayer thickness (bulk interlayer spacing)
T_RT = 295.0
DEDT_MOSE2 = -5.8e-3 / 17.0              # eV/K, from the challenge's CW EELS table and the paper's 17 K/mW
N_QUARTZ, N_SIN = 1.45, (2.0, 2.2)


# ------------------------------------------------------------------ optical data
def load_nk(path):
    lam, n, k, on = [], [], [], False
    for line in Path(path).read_text().splitlines():
        if line.strip().startswith("data:"):
            on = True; continue
        if on:
            parts = line.split()
            if len(parts) == 3:
                try:
                    a, b, c = map(float, parts); lam.append(a); n.append(b); k.append(c); continue
                except ValueError:
                    pass
            if parts and not parts[0][0].isdigit():
                on = False
    lam = np.array(lam); E = 1.23984 / lam               # µm -> eV
    o = np.argsort(E)
    return E[o], (np.array(n)[o] + 1j * np.array(k)[o]) ** 2


NK = {"WSe2": load_nk(OPT / "WSe2_Hsu-1L.yml"), "MoSe2": load_nk(OPT / "MoSe2_Hsu-1L.yml"),
      "WSe2_Gu": load_nk(OPT / "WSe2_Gu-1L.yml")}


def eps(material, T=T_RT, E=E_LASER):
    """Dielectric function at photon energy E, spectrum shifted rigidly to temperature T."""
    Es, ep = NK[material]
    if material.startswith("WSe2"):
        dE = stages.varshni_wse2(T) - stages.varshni_wse2(T_RT)
    else:
        dE = DEDT_MOSE2 * (T - T_RT)
    x = E - dE                                            # the RT spectrum, read where the shifted one sits
    return np.interp(x, Es, ep.real) + 1j * np.interp(x, Es, ep.imag)


# ------------------------------------------------------------------ thin-film optics (normal incidence)
# characteristic matrices in the exp(-i w t) convention, so Im(eps) > 0 absorbs
def stack_absorptance(layers, n_sub=1.0, slab=None):
    """layers: [(eps, d)] from the illuminated side; optional slab (n, d) after them; exit medium n_sub.
    Returns total absorptance and the absorptance of each listed layer (by Poynting differences)."""
    k0 = 2 * np.pi / LAM
    mats = [(np.sqrt(e + 0j), d) for e, d in layers] + ([slab] if slab else [])
    M = np.eye(2, dtype=complex); Ms = []
    for nl, d in mats:
        dl = k0 * nl * d
        m = np.array([[np.cos(dl), -1j * np.sin(dl) / nl], [-1j * nl * np.sin(dl), np.cos(dl)]])
        Ms.append(m); M = M @ m
    EH_exit = np.array([1.0, n_sub], dtype=complex)
    EH0 = M @ EH_exit
    Ei = (EH0[0] + EH0[1]) / 2
    S = lambda EH: 0.5 * np.real(EH[0] * np.conj(EH[1])) / (0.5 * abs(Ei) ** 2)
    fields = [EH0]; cur = EH0
    for m in Ms:
        cur = np.linalg.solve(m, cur); fields.append(cur)
    flux = [S(f) for f in fields]
    per = [flux[i] - flux[i + 1] for i in range(len(layers))]
    T = S(EH_exit * (1 / 1))           # transmitted flux
    R = abs((EH0[0] - Ei) / Ei) ** 2
    return 1 - R - T, per


def single(material, T=T_RT):
    d = D_WSE2 if material.startswith("WSe2") else D_MOSE2
    return stack_absorptance([(eps(material, T), d)])[0]


def absorption_vs_T(Ts=np.arange(295, 1301, 5)):
    rows = []
    for T in Ts:
        aw, am, awg = single("WSe2", T), single("MoSe2", T), single("WSe2_Gu", T)
        a_st, per = stack_absorptance([(eps("WSe2", T), D_WSE2), (eps("MoSe2", T), D_MOSE2)])
        rows.append(dict(T_K=T, A_WSe2=aw, A_WSe2_Gu=awg, A_MoSe2=am, A_stack=a_st, A_stack_WSe2_part=per[0],
                         A_stack_MoSe2_part=per[1], A_sum=aw + am))
    return pd.DataFrame(rows)


def precursor_factors():
    """5 % measured by UV-Vis on quartz -> free-standing film, and film on 200 nm SiN (field factor)."""
    fa = 4 / (1 + N_QUARTZ) ** 2           # local-field factor on quartz (true absorption)
    fe = 2 / (1 + N_QUARTZ)                # extinction 1 - T/T0 on quartz
    free = (5.0 / fe / 100, 5.0 / fa / 100)
    sin_fac = []
    for n in N_SIN:
        for top in (True, False):
            y = 0.05                       # weak sheet; factor is independent of its size to first order
            e_film = 1 + 1j * y / (2 * np.pi * 1e-9 / LAM)     # thin sheet with Z0*sigma ~ y, d = 1 nm
            if top:
                a, _ = stack_absorptance([(e_film, 1e-9)], slab=(n, 200e-9))
            else:   # light reaches the film through the SiN: reverse order, slab first
                a = _film_behind_slab(e_film, n)
            a0 = stack_absorptance([(e_film, 1e-9)])[0]
            sin_fac.append(a / a0)
    return dict(free_low=free[0], free_high=free[1], sin_factor_min=min(sin_fac), sin_factor_max=max(sin_fac),
                web_low=free[0] * min(sin_fac), web_high=free[1] * max(sin_fac))


def _film_behind_slab(e_film, n):
    k0 = 2 * np.pi / LAM
    slab = np.array([[np.cos(k0 * n * 200e-9), -1j * np.sin(k0 * n * 200e-9) / n], [-1j * n * np.sin(k0 * n * 200e-9), np.cos(k0 * n * 200e-9)]])
    nf = np.sqrt(e_film); dl = k0 * nf * 1e-9
    film = np.array([[np.cos(dl), -1j * np.sin(dl) / nf], [-1j * nf * np.sin(dl), np.cos(dl)]])
    EH_exit = np.array([1.0, 1.0], dtype=complex)
    EH_mid = film @ EH_exit; EH0 = slab @ EH_mid
    Ei = (EH0[0] + EH0[1]) / 2
    S = lambda EH: np.real(EH[0] * np.conj(EH[1])) / abs(Ei) ** 2
    return S(EH_mid) - S(EH_exit)


# ------------------------------------------------------------------ heating with composite absorptances
def plausible():
    d = pd.read_csv(OUT / "scenarios.csv"); scen = hm.scenarios()
    return [(i, scen[i]) for i in sorted(set(d[d.plausible & (d.substrate == "MoSe2")].scenario))]


def _end_avg(case, P_mW, t_on):
    g = hm.Grid(case); ts, ob, _ = g.pulse(P_mW * 1e-3, t_on, t_on * 1.5)
    j = int(np.searchsorted(ts, t_on * (1 - 1e-12))); return ob.avg[j]


def stack_hole_precursor(A_sub, A_film):
    """Effective film absorptance so that A_sub + A_eff equals the two-sheet stack (no electronic coupling)."""
    def sheet_eps(A):
        lo, hi = 1e-6, 2.0
        for _ in range(60):
            m = (lo + hi) / 2
            a = stack_absorptance([(1 + 1j * m / (2 * np.pi * 1e-9 / LAM), 1e-9)])[0]
            lo, hi = (m, hi) if a < A else (lo, m)
        return 1 + 1j * (lo + hi) / 2 / (2 * np.pi * 1e-9 / LAM)
    a, _ = stack_absorptance([(sheet_eps(A_film), 1e-9), (sheet_eps(A_sub), 1e-9)])
    return a - A_sub


def optics_corrected_amorphous(sc, pf, P=9.2):
    rows = []
    for i, s in sc:
        cal = s["case"]
        for a_free in (pf["free_low"], pf["free_high"]):
            for a_web in (pf["web_low"], pf["web_high"]):
                for sub, kg in (("MoSe2", 600), ("graphene", 600), ("graphene", 2500)):
                    A_sub = cal.A_sub if sub == "MoSe2" else 0.023
                    a_eff = stack_hole_precursor(A_sub, a_free)
                    c = hm.case_for(sub, cal, kg, A_prec=a_eff, A_prec_web=a_web if s["prec_on_web"] else 0.0)
                    pulses = (10e-3, 300e-6) if sub == "MoSe2" else (10e-3,)
                    for t in pulses:
                        rows.append(dict(scenario=i, substrate=sub, k_graphene=kg if sub == "graphene" else np.nan,
                                         prec_on_web=s["prec_on_web"], A_film_free=a_free, A_film_hole_eff=a_eff,
                                         A_film_web=a_web, pulse_s=t, end_avg_K=hm.T0 + _end_avg(c, P, t)))
    d = pd.DataFrame(rows)
    p = d[d.substrate == "MoSe2"].pivot_table(index=["scenario", "A_film_free", "A_film_web"], columns="pulse_s", values="end_avg_K")
    red = ((p[10e-3] - p[300e-6]) / (p[10e-3] - hm.T0)).rename("reduction_300us").reset_index()
    return d, red


def self_consistent(sc, powers=(6.0, 9.2, 12.0, 13.5, 14.1, 16.7), pulses=(10e-3, 300e-6), source="WSe2"):
    """Crystalline 1L WSe2 film (k = 49 W/m K) on MoSe2: end-of-pulse hole-average T solved with A_WSe2(T).
    The model is linear in absorbed power, so T_end = T0 + a + b*A_film; roots of T = T0 + a + b*A(T)."""
    Ts = np.arange(295.0, 3000.0, 1.0)
    A_T = np.array([single(source, T) for T in Ts[::5]]); A_T = np.interp(Ts, Ts[::5], A_T)
    rows = []
    for i, s in sc:
        cal = s["case"]
        for t in pulses:
            base = {}
            for A in (0.0, 0.05):
                c = hm.case_for("MoSe2", cal, 600, A_prec=A, A_prec_web=0.05, k_prec=stages.K_WSE2_1L)
                base[A] = _end_avg(c, 1.0, t)          # per mW
            a1, b1 = base[0.0], (base[0.05] - base[0.0]) / 0.05
            for P in powers:
                f = hm.T0 + P * (a1 + b1 * A_T) - Ts
                roots = Ts[np.where(np.diff(np.sign(f)) != 0)[0]]
                rows.append(dict(scenario=i, knob=s["knob"], prec_on_web=s["prec_on_web"], pulse_s=t, power_mW=P,
                                 n_roots=len(roots), T_low_root=roots[0] if len(roots) else np.nan,
                                 T_high_root=roots[-1] if len(roots) else np.nan,
                                 A_at_root=float(np.interp(roots[0], Ts, A_T)) if len(roots) else np.nan,
                                 T_fixed2=hm.T0 + P * (a1 + b1 * 0.02), T_fixed10=hm.T0 + P * (a1 + b1 * 0.10)))
    return pd.DataFrame(rows)


def fig_composite(av, scd):
    import matplotlib.pyplot as plt
    from run_all import style, panel_letter, COLORS
    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(wspace=0.45))
    a.plot(av.T_K, 100 * av.A_WSe2, color="#009E73", lw=1.4, label="1L WSe$_2$ (Hsu)")
    a.plot(av.T_K, 100 * av.A_WSe2_Gu, color="#009E73", lw=1.0, ls=":", label="1L WSe$_2$ (Gu)")
    a.plot(av.T_K, 100 * av.A_MoSe2, color=COLORS["S2 MoSe2, 10 ms"], lw=1.4, ls="--", label="1L MoSe$_2$ (Hsu)")
    a.plot(av.T_K, 100 * av.A_stack, color="black", lw=1.4, label="WSe$_2$/MoSe$_2$ stack")
    a.plot(av.T_K, 100 * av.A_sum, color="#6B6B6B", lw=0.9, ls="-.", label="sum of the two")
    a.set_xlabel("Layer temperature (K)"); a.set_ylabel("Absorptance at 785 nm (%)")
    a.set_xlim(295, 1300); a.set_ylim(0, None)
    a.set_title("Absorption at 785 nm shifts with temperature")
    a.legend(loc="upper right", fontsize=7)
    panel_letter(a, "a")
    m = scd.groupby(["pulse_s", "power_mW"]).agg(lo=("T_low_root", "min"), hi=("T_low_root", "max"),
                                                  f2lo=("T_fixed2", "min"), f10hi=("T_fixed10", "max")).reset_index()
    for t, col, mk, lab in ((10e-3, COLORS["S2 MoSe2, 10 ms"], "s", "10 ms"), (300e-6, COLORS["S2 MoSe2, 300 µs"], "o", "300 µs")):
        x = m[np.isclose(m.pulse_s, t)]
        b.fill_between(x.power_mW, x.f2lo, x.f10hi, color=col, alpha=0.12, lw=0)
        b.plot(x.power_mW, x.lo, color=col, marker=mk, ms=3, lw=1.2, label=f"{lab}, measured optics (lowest)")
        b.plot(x.power_mW, x.hi, color=col, marker=mk, ms=3, lw=1.2, ls="--", label=f"{lab}, measured optics (highest)")
    b.set_xlabel("Laser power (mW)"); b.set_ylabel("End-of-pulse hole-average T (K)")
    b.set_title("Crystalline WSe$_2$ on MoSe$_2$, self-consistent")
    b.legend(loc="upper left", fontsize=7)
    panel_letter(b, "b")
    return fig


def run():
    av = absorption_vs_T(); av.to_csv(OUT / "composite_absorption.csv", index=False)
    pf = precursor_factors()
    sc = plausible()
    d, red = optics_corrected_amorphous(sc, pf)
    d.to_csv(OUT / "composite_amorphous.csv", index=False); red.to_csv(OUT / "composite_amorphous_reduction.csv", index=False)
    scd = self_consistent(sc); scd.to_csv(OUT / "composite_selfconsistent.csv", index=False)
    fig = fig_composite(av, scd); fig.savefig(OUT / "fig6_composite.png")
    import matplotlib.pyplot as plt; plt.close(fig)
    r = av.set_index("T_K")
    print("Composite optics at 785 nm (free-standing, measured RT n,k, rigid thermal shift):")
    for T in (295, 400, 500, 600, 800, 1000):
        x = r.loc[T]
        print(f"  {T:5.0f} K: WSe2 {100*x.A_WSe2:.1f} % (Gu {100*x.A_WSe2_Gu:.1f} %), MoSe2 {100*x.A_MoSe2:.1f} %, "
              f"stack {100*x.A_stack:.1f} % vs sum {100*x.A_sum:.1f} %")
    print(f"WSe2 absorptance peak {100*av.A_WSe2.max():.1f} % at {av.T_K[av.A_WSe2.idxmax()]:.0f} K")
    print("Amorphous precursor:", {k: round(v, 3) for k, v in pf.items()})
    for sub, t in (("MoSe2", 10e-3), ("MoSe2", 300e-6), ("graphene", 10e-3)):
        x = d[(d.substrate == sub) & np.isclose(d.pulse_s, t)]
        print(f"  {sub} {t*1e3:g} ms, 9.2 mW, optics-corrected amorphous film: {x.end_avg_K.min():.0f}-{x.end_avg_K.max():.0f} K")
    print(f"  300 µs lower by {red.reduction_300us.min():.0%}-{red.reduction_300us.max():.0%}")
    g = scd.groupby(["pulse_s", "power_mW"]).agg(T_lo=("T_low_root", "min"), T_hi=("T_low_root", "max"),
                                                  A_lo=("A_at_root", "min"), A_hi=("A_at_root", "max"),
                                                  multi=("n_roots", lambda v: int((v > 1).sum())), n=("n_roots", "size"),
                                                  f2=("T_fixed2", "min"), f10=("T_fixed10", "max"))
    print("Crystalline WSe2 on MoSe2, self-consistent end-of-pulse hole average (K), A at that T, scenarios with >1 solution:")
    print(g.round(3).to_string())
    pv = scd.pivot_table(index=["scenario", "power_mW"], columns="pulse_s", values=["T_low_root", "T_high_root"])
    for which in ("T_low_root", "T_high_root"):
        rr = (pv[(which, 10e-3)] - pv[(which, 300e-6)]) / (pv[(which, 10e-3)] - hm.T0)
        print(f"Crystalline, self-consistent ({which}): 300 µs lower by {rr.min():.0%}-{rr.max():.0%} across scenarios and powers")
    print(f"Scenario-power cases with more than one solution: {int((scd.n_roots > 1).sum())} of {len(scd)}")
    return av, pf, d, red, scd


if __name__ == "__main__":
    run()
