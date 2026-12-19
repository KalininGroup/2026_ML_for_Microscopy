"""Run the hybrid model's solver and inputs on the published benchmarks.

    python hybrid_benchmark.py      # about 20 s; writes outputs/hybrid_benchmark.csv and outputs/fig10_hybrid_benchmark.png

B1 Zhang et al. 2015 (1L MoSe2, 2.5 um hole, Raman-weighted rise per absorbed uW)
   (a) solver test: Zhang's own kappa = 59, kappa_s = 24 W/m K, g = 0.09 MW/m2 K
   (b) input test: the hybrid's own MoSe2 conductivity (46 W/m K nominal, Monte Carlo range 25-60)
   (c) supported flake with Zhang's kappa_s and g
B2 Dolleman et al. 2018 (1L MoS2 drums 5 and 8 um): time constant from the hybrid's unit step response
   (the same superposition basis hybrid.py uses for its heating and cooling curves).
B3 Snell et al. formula for the frame-limited settling time of a SiN membrane: the hybrid's covered-grid web
   (film on every hole and on the web, precursor conducting) under a wide beam.
B4 Wu et al., Microsc. Microanal. 24, 647 (2018): the published COMSOL simulation of a Waviks laser on 20 nm AgNi
   on 20 nm SiO2, same beam (a simulation, not a measurement; Model B's cross-check). Centre temperature at the end
   of the pulse.
The 2-D geometry factor of hybrid.py is a property of the holey-grid lattice, so it is not applied to these
single-hole or continuous-film geometries.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_banded

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heatmodel as hm  # noqa: E402
import benchmarks as bm  # noqa: E402
import hybrid as hy  # noqa: E402  (sets the hybrid precursor layer)

OUT = Path(__file__).resolve().parent / "outputs"
t_ml = hm.LAYERS["MoSe2"]["t"]


def zhang(k_sus, kind="suspended", r0=0.46e-6, ks=24.0, g=0.09e6):
    hole = 2.5e-6 if kind == "suspended" else 0.02e-6
    c = hm.Case(substrate="MoSe2", k_sub=k_sus if kind == "suspended" else ks, A_sub=1.0, precursor=False, hole_d=hole,
                window=50e-6 * np.sqrt(np.pi), spot_a=r0, spot_b=r0, K_out_sheet=ks * t_ml, C_out_sheet=0.0, g_sink=g,
                A_out_sheet=1.0)
    G = hm.Grid(c, n_in=80 if kind == "suspended" else 10, n_out=400)
    return bm.raman_weighted(G, G.steady(1e-6 / G.q.sum()), r0)


def step_avg(c, t_end, n=420):
    """Unit step response of the hole average (hybrid.step_unit march)."""
    g = hm.Grid(c, n_in=120, n_out=60)
    ts = np.concatenate([[0.0], np.geomspace(1e-12, t_end, n)])
    T = np.zeros(len(g.rc)); y = [0.0]
    for t0, t1 in zip(ts[:-1], ts[1:]):
        dt = t1 - t0
        T = solve_banded((1, 1), g._banded(g.cap / dt), g.cap * T / dt + g.q * 1e-3)
        y.append(g.observe(T)["avg"])
    return ts[1:], np.array(y[1:])


def fit_tau(t, y):
    yinf = y[-1]
    taus = np.geomspace(1e-12, 10, 3000)
    t63 = float(np.interp(1 - np.exp(-1), y / yinf, t))
    taus = np.geomspace(t63 / 5, t63 * 5, 400)
    return float(taus[int(np.argmin([np.sum((y / yinf - (1 - np.exp(-t / tau))) ** 2) for tau in taus]))])


def dolleman():
    hm.LAYERS.setdefault("MoS2", dict(t=0.615e-9, rho=5060.0, c=373.5))
    rows = []
    for d_um, k, tau in ((5.0, 19.8, 126e-9), (8.0, 24.7, 253e-9)):
        a = d_um * 1e-6 / 2
        c = hm.Case(substrate="MoS2", k_sub=k, A_sub=1.0, precursor=False, hole_d=2 * a, window=1.5 * a * np.sqrt(np.pi),
                    spot_a=0.5e-6, spot_b=0.5e-6, K_out_sheet=1e3, C_out_sheet=0.0, g_sink=1e15)
        t, y = step_avg(c, 50 * tau)
        rows.append(dict(benchmark="Dolleman 2018, 1L MoS2 drum", case=f"{d_um:.0f} um drum, time constant", inputs="Dolleman's k, rho, c",
                         measured=tau * 1e9, hybrid=fit_tau(t, y) * 1e9, unit="ns", kind="experiment"))
    return rows


def snell():
    p = hy.draw()
    base = hy._case(p, "MoSe2", True, hy.K_PREC_AM, "web")
    c = replace(base, spot_a=150e-6, spot_b=150e-6)
    phi = c.phi
    k_eff = p["k_SiN"] * (1 - phi) / (1 + phi); rc_eff = (1 - phi) * hm.SIN["rho"] * hm.SIN["c"]
    tau_f = rc_eff * c.window ** 2 / (2 * np.pi ** 2 * k_eff)
    t, y = step_avg(c, 0.2, n=300)
    return [dict(benchmark="Snell et al. formula, SiN membrane", case="frame-limited settling, 0.5 mm window", inputs="hybrid covered grid",
                 measured=tau_f * 1e3, hybrid=fit_tau(t, y) * 1e3, unit="ms", kind="formula")]


def wu2018():
    R, alpha, d = 0.69, 5.52e5, 20e-9
    A = (1 - R) * (1 - np.exp(-alpha * d * 1e2))
    K = 88.0 * d + 1.0 * 20e-9                       # AgNi film + SiO2 membrane sheet conductance
    C = 9700.0 * 340.0 * d + 3440.0 * 710.0 * 20e-9
    T0w = 293.15
    pub = {"22.2 mW, 200 us": (22.2, 200e-6, 890), "12.8 mW, 200 us": (12.8, 200e-6, 520),
           "36.5 mW, 200 us": (36.5, 200e-6, 1445), "36.5 mW, 20 us": (36.5, 20e-6, 1310)}
    c = hm.Case(substrate="MoSe2", k_sub=K / t_ml, A_sub=0.0, precursor=False, hole_d=0.02e-6, window=50e-6,
                spot_a=5.2e-6, spot_b=3.7e-6, K_out_sheet=K, C_out_sheet=C, g_sink=0.0, A_out_sheet=A)
    g = hm.Grid(c, n_in=10, n_out=300)
    rows = []
    for name, (P, tp, Tpub) in pub.items():
        ts, ob, _ = g.pulse(P * 1e-3, tp, tp * 1.001)
        rise = float(ob.centre.values[np.argmin(abs(ts - tp))])
        rows.append(dict(benchmark="Wu 2018, Waviks simulation (AgNi on SiO2)", case=f"centre rise, {name}", inputs="Wu's Table 1",
                         measured=Tpub - (T0w - 273.15), hybrid=rise, unit="K rise (published simulation)", kind="simulation"))
    return rows


def run():
    rows = []
    meas_sus = 0.1226 / 0.0141
    rows.append(dict(benchmark="Zhang 2015, 1L MoSe2", case="suspended, 0.46 um spot", inputs="Zhang's k = 59, k_s = 24, g = 0.09",
                     measured=meas_sus, hybrid=zhang(59.0), unit="K per absorbed uW", kind="experiment"))
    k_nom, (k_lo, k_hi, _) = hy.INPUTS["k_MoSe2"][0], hy.INPUTS["k_MoSe2"][1]
    rows.append(dict(benchmark="Zhang 2015, 1L MoSe2", case="suspended, 0.46 um spot", inputs=f"hybrid k = {k_nom:.0f} (range {k_lo:.0f}-{k_hi:.0f})",
                     measured=meas_sus, hybrid=zhang(k_nom), hybrid_low=zhang(k_hi), hybrid_high=zhang(k_lo), unit="K per absorbed uW", kind="experiment"))
    for r0, m in ((0.46e-6, 0.0443 / 0.0111), (0.62e-6, 0.0285 / 0.0111)):
        rows.append(dict(benchmark="Zhang 2015, 1L MoSe2", case=f"supported, {r0 * 1e6:.2f} um spot", inputs="Zhang's k_s = 24, g = 0.09",
                         measured=m, hybrid=zhang(24.0, "supported", r0), unit="K per absorbed uW", kind="experiment"))
    rows += dolleman() + snell() + wu2018()
    d = pd.DataFrame(rows)
    d["hybrid_over_measured"] = d.hybrid / d.measured
    d.to_csv(OUT / "hybrid_benchmark.csv", index=False)
    figure(d, OUT / "fig10_hybrid_benchmark.png")
    pd.set_option("display.width", 250)
    print(d.round(3).to_string(index=False))
    return d


def figure(d, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    labels = ["Zhang susp.\nZhang's k", "Zhang susp.\nhybrid k", "Zhang supp.\n0.46 µm", "Zhang supp.\n0.62 µm",
              "Dolleman\n5 µm", "Dolleman\n8 µm", "SiN settling\n(formula)", "Wu\n22.2 mW", "Wu\n12.8 mW", "Wu 36.5\nmW, 200 µs", "Wu 36.5\nmW, 20 µs"]
    mk = {"experiment": ("o", "#1b6ca8", "measured experiment"), "formula": ("s", "#6B6B6B", "formula"), "simulation": ("^", "#d9822b", "published simulation")}
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    x = np.arange(len(d))
    for kind, (m, col, lab) in mk.items():
        s = d.kind.values == kind
        ax.plot(x[s], d.hybrid_over_measured.values[s], m, color=col, ms=7, ls="none", label=lab)
    i = 1
    lo, hi = d.hybrid_low.values[i] / d.measured.values[i], d.hybrid_high.values[i] / d.measured.values[i]
    ax.plot([i, i], [lo, hi], color="#1b6ca8", lw=1.2)
    ax.axhline(1, color="#6B6B6B", lw=0.8); ax.axhspan(0.9, 1.1, color="#dddddd", zorder=0)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7); ax.set_ylabel("hybrid / reference")
    ax.legend(loc="upper left", frameon=False, fontsize=8, ncol=3); ax.set_ylim(0.6, 2.0)
    ax.text(0.995, 0.02, "grey band: ±10 %; bar: hybrid k range 25–60 W/m·K", transform=ax.transAxes, ha="right", fontsize=7, color="#6B6B6B")
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


if __name__ == "__main__":
    run()
