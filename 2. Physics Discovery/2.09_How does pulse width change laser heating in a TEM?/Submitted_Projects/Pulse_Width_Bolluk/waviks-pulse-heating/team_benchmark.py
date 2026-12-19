"""Run the team's three heat codes on the same published experiments and on the same TEM inputs.

    python team_benchmark.py --model-b ../earlier_models/model_b --model-c ../earlier_models/model_c/model_c_sim.py

Codes compared
  ours   heatmodel.py: axisymmetric finite-volume model (this repo)
  Model B   fem_membrane.py: axisymmetric P1 finite-element model (the model B folder)
  Model C  one file: 2-D P1 finite-element model in scikit-fem over the whole 0.5 mm window (needs scikit-fem)

Each code is used through its own solver: its own mesh, element formulas, beam function and boundary condition.
Only inputs change, except where a benchmark needs physics a code does not have (marked "Zhang physics": a
supported conductance different from the suspended one, and heat loss to a substrate). There the missing terms are
added with the code's own element formulas.

Tests
  B1 Zhang et al., ACS Appl. Mater. Interfaces 7, 25923 (2015): 1L MoSe2, 2.5 um hole, Raman-weighted rise per uW.
  B2 Dolleman et al., Phys. Rev. Materials 2, 114008 (2018): 1L MoS2 drums 5 and 8 um, thermal time constant.
  H1 Same TEM inputs in all codes: bare MoSe2 CW, every hole covered, film absorbs everywhere, no calibration.
  H2 Same TEM inputs plus precursor: hole-mean rise at 300 us and 10 ms per mW.
  F  Our nominal "every hole covered" case, with and without MoSe2 absorbing where it lies on the SiN web.
Outputs: outputs/team_benchmark.csv, outputs/team_same_inputs.csv, outputs/team_own_results.csv,
         outputs/team_film_on_web.csv, outputs/fig8_team_benchmark.png
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse.linalg as spla

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
sys.path.insert(0, str(HERE))
import heatmodel as hm  # noqa: E402
import benchmarks as bm  # noqa: E402

T_ML = hm.LAYERS["MoSe2"]["t"]                     # 0.65 nm, used in all three codes
K_SUS, K_SUP, G_INT = 59.0, 24.0, 0.09e6            # Zhang 2015 values
MEAS = {"sus046": 0.1226 / 0.0141, "sup046": 0.0443 / 0.0111, "sup062": 0.0285 / 0.0111}
DOLL = [(5.0, 19.8, 126e-9), (8.0, 24.7, 253e-9)]
MOS2 = dict(t=0.615e-9, rho=5060.0, c=373.5)
CLAMP = 1e3                                        # W/K sheet conductance outside = rim held at T0


def fit_tau(t, y):
    yinf = y[-1]
    t63 = float(np.interp(1 - np.exp(-1), y / yinf, t))
    taus = np.geomspace(t63 / 5, t63 * 5, 400)
    err = [np.sum((y / yinf - (1 - np.exp(-t / tau))) ** 2) for tau in taus]
    return float(taus[int(np.argmin(err))])


# ------------------------------------------------------------------ Model B
def load_model_b(path):
    sys.path.insert(0, str(Path(path).resolve()))
    import pulse_heating as dph
    import fem_membrane as dfm
    return dph, dfm


def model_b_sheet(dph, dfm, hole_um, Rout_um, r0_um, kap_in, kap_out=None, g_out=0.0, C=1e-3, A_out=False, h0=0.01, growth=1.02):
    m = replace(dph.Model(), a_um=r0_um, b_um=r0_um, hole_r_um=hole_um)
    mem = dfm.Membrane(k_W_mK=0.0, pitch_um=1e6, R_out_um=Rout_um, A_membrane=0.0)
    s = dfm.Sheet(m, mem, "full" if A_out else "hole", kap_in, C, 1.0, h0_um=h0, growth=growth)
    if kap_out is not None or g_out:                # added terms, same P1 element formulas as fem_membrane.Sheet
        r = s.r; rc, h = 0.5 * (r[1:] + r[:-1]), np.diff(r); n = s.n
        inh = rc < hole_um * 1e-6 * (1 + 1e-9)
        kap = np.where(inh, kap_in, kap_out); gg = np.where(inh, 0.0, g_out)
        r1, r2 = r[:-1], r[1:]; ke = kap * 0.5 * (r1 + r2) / h
        m11, m12, m22 = h * (3 * r1 + r2) / 12, h * (r1 + r2) / 12, h * (r1 + 3 * r2) / 12
        K = np.zeros((3, n))
        K[1, :-1] += ke; K[1, 1:] += ke; K[0, 1:] -= ke; K[2, :-1] -= ke
        K[1, :-1] += gg * m11; K[1, 1:] += gg * m22; K[0, 1:] += gg * m12; K[2, :-1] += gg * m12
        s.K = K
    return s


def model_b_zhang(dph, dfm, kind, r0_um, mode):
    if kind == "sus":
        s = (model_b_sheet(dph, dfm, 1.25, 1.25, r0_um, K_SUS * T_ML) if mode == "as written" else
             model_b_sheet(dph, dfm, 1.25, 50.0, r0_um, K_SUS * T_ML, K_SUP * T_ML, G_INT, A_out=True))
    else:
        s = (model_b_sheet(dph, dfm, 0.02, 50.0, r0_um, K_SUP * T_ML, A_out=True) if mode == "as written" else
             model_b_sheet(dph, dfm, 0.02, 50.0, r0_um, K_SUP * T_ML, K_SUP * T_ML, G_INT, A_out=True))
    T = s.steady(1.0) / (2 * np.pi * s.f.sum() * 1e-3 * 1e6)      # per absorbed uW
    return float((T * s.f).sum() / s.f.sum())                       # laser-weighted (Raman) mean


def model_b_doll(dph, dfm, d_um, k):
    a = d_um / 2; C = MOS2["rho"] * MOS2["c"] * MOS2["t"]
    s = model_b_sheet(dph, dfm, a, a, 0.5, k * MOS2["t"], C=C, h0=0.02, growth=1.0)
    tau_g = C * (a * 1e-6) ** 2 / (k * MOS2["t"] * 2.405 ** 2)
    out = s.transient(1.0, 40 * tau_g, n_steps=400, t_first=1e-12)
    return fit_tau(out["t"][1:], out["mean"][1:])


# ------------------------------------------------------------------ Model C
def load_model_c(path):
    src = Path(path).read_text()
    ns = {"__name__": "model_c_sim"}
    exec(compile(src[:src.index("def launch_interactive_dashboard")], str(path), "exec"), ns)   # no GUI
    return ns


def model_c_solve(M, basis, free, hole_R, r0, G_in, G_out, g_out=0.0, C_in=0.0, C_out=0.0, A_out=1.0, tgrid=None):
    from skfem import BilinearForm, LinearForm, asm
    from skfem.helpers import dot, grad
    inh = lambda x, y: np.hypot(x, y) < hole_R
    I = lambda x, y: (2 / (np.pi * r0 * r0)) * np.exp(-2 * (x ** 2 + y ** 2) / r0 ** 2)

    @BilinearForm
    def stiff(u, v, w):
        x, y = w.x
        return np.where(inh(x, y), G_in, G_out) * dot(grad(u), grad(v)) + np.where(inh(x, y), 0.0, g_out) * u * v

    @BilinearForm
    def mass(u, v, w):
        x, y = w.x
        return np.where(inh(x, y), C_in, C_out) * u * v

    @LinearForm
    def load(v, w):
        x, y = w.x
        return np.where(inh(x, y), 1.0, A_out) * I(x, y) * v

    @LinearForm
    def ind(v, w):
        x, y = w.x
        return inh(x, y).astype(float) * v

    K = asm(stiff, basis).tocsc(); f = asm(load, basis); wh = asm(ind, basis)
    Kf = K[free][:, free]; T = np.zeros(basis.N)
    if tgrid is None:
        T[free] = spla.spsolve(Kf, f[free]); return T, f, wh
    Mf = asm(mass, basis).tocsc()[free][:, free]; mean = [0.0]
    for k in range(1, len(tgrid)):                    # Model C's backward-Euler march
        dt = tgrid[k] - tgrid[k - 1]
        T[free] = spla.spsolve(Mf + dt * Kf, Mf @ T[free] + dt * f[free]); mean.append((wh * T).sum() / wh.sum())
    return np.array(mean), f, wh


def fine_basis(L_half=30e-6, dx=0.025e-6, r_fine=5e-6):
    from skfem import MeshTri, Basis, ElementTriP1
    r_pos = np.unique(np.concatenate([np.arange(0, r_fine + 1e-12, dx), np.geomspace(r_fine, L_half, 40)]))
    g1 = np.unique(np.concatenate([-r_pos[::-1], r_pos]))
    b = Basis(MeshTri.init_tensor(g1, g1), ElementTriP1())
    return b, b.complement_dofs(b.get_dofs())


def model_c_zhang(M, kind, r0, mode, basis, free):
    if kind == "sus":
        a = (1.25e-6, r0, K_SUS * T_ML, CLAMP) if mode == "as written" else (1.25e-6, r0, K_SUS * T_ML, K_SUP * T_ML, G_INT)
    else:
        a = (1e-9, r0, K_SUP * T_ML, K_SUP * T_ML) if mode == "as written" else (1e-9, r0, K_SUP * T_ML, K_SUP * T_ML, G_INT)
    T, f, wh = model_c_solve(M, basis, free, *a)
    T = T / (f.sum() * 1e6)
    return float((T * f).sum() / f.sum())


def model_c_doll(M, d_um, k):
    a = d_um / 2 * 1e-6; C = MOS2["rho"] * MOS2["c"] * MOS2["t"]
    tau_g = C * a * a / (k * MOS2["t"] * 2.405 ** 2)
    tg = np.concatenate([[0.0], np.geomspace(1e-12, 40 * tau_g, 300)])
    mean, f, wh = model_c_solve(M, M["BASIS"], M["FREE_DOFS"], a, 0.5e-6, k * MOS2["t"], CLAMP, 0.0, C, C, tgrid=tg)
    return fit_tau(tg[1:], mean[1:])


def model_c_hole_mean_fn(M):
    from skfem import LinearForm, asm

    @LinearForm
    def ind(v, w):
        x, y = w.x
        return (np.hypot(x, y) < M["HOLE_R"]).astype(float) * v
    wh = asm(ind, M["BASIS"])
    return lambda T: float((wh * T).sum() / wh.sum())


# ------------------------------------------------------------------ ours
def ours_zhang_clamped(r0):
    c = hm.Case(substrate="MoSe2", k_sub=K_SUS, A_sub=1.0, precursor=False, hole_d=2.5e-6, window=1.5 * 1.25e-6 * np.sqrt(np.pi),
                spot_a=r0, spot_b=r0, K_out_sheet=CLAMP, C_out_sheet=0.0, g_sink=1e15)
    g = hm.Grid(c, n_in=80, n_out=40)
    return bm.raman_weighted(g, g.steady(1e-6 / g.q.sum()), r0)


def ours_nominal_covered(fix, k_gr=600.0):
    """Report's nominal scenario with every hole covered. fix=True: MoSe2 (or graphene) also absorbs on the SiN web."""
    base = hm.Case(neighbours_covered=True)
    phi, As, Ap, Asin, Agr = base.phi, base.A_sub, base.A_prec, base.A_sin, 0.023
    if fix:
        g = hm.Grid(replace(base, eta=1.0, precursor=False, A_out_sheet=(1 - phi) * (Asin + As) + phi * As))
        eta = hm.CW_TARGET / g.observe(g.steady(1e-3))["avg"]
        mose = replace(base, eta=eta, precursor=True, A_out_sheet=eta * ((1 - phi) * (Asin + Ap + As) + phi * (As + Ap)))
        gra = replace(mose, substrate="graphene", k_sub=k_gr, A_sub=Agr, A_out_sheet=eta * ((1 - phi) * (Asin + Ap + Agr) + phi * (Agr + Ap)))
    else:
        cal, _ = hm.calibrate(base, "eta"); eta = cal.eta
        mose = hm.case_for("MoSe2", cal, k_gr); gra = hm.case_for("graphene", cal, k_gr)
    out = dict(MoSe2_absorbs_on_web=fix, eta=eta)
    for name, c, tp in (("graphene_10ms_K", gra, 10e-3), ("MoSe2_10ms_K", mose, 10e-3), ("MoSe2_300us_K", mose, 300e-6)):
        g = hm.Grid(c); ts, ob, _ = g.pulse(9.2e-3, tp, tp * 1.001)
        out[name] = hm.T0 + float(ob.avg.values[np.argmin(abs(ts - tp))])
    out["drop_300us_vs_10ms_pct"] = 100 * (1 - (out["MoSe2_300us_K"] - hm.T0) / (out["MoSe2_10ms_K"] - hm.T0))
    return out


# ------------------------------------------------------------------ runs
def benchmarks(dph, dfm, M):
    rows = []
    ob1 = pd.read_csv(OUT / "benchmarks.csv")
    o = lambda case: float(ob1.loc[ob1.case == case, "model"].iloc[0])
    bf, ff = fine_basis()
    for key, kind, r0 in (("sus046", "sus", 0.46e-6), ("sup046", "sup", 0.46e-6), ("sup062", "sup", 0.62e-6)):
        for mode in ("as written", "Zhang physics"):
            if mode == "as written":
                ours = ours_zhang_clamped(r0) if kind == "sus" else np.nan
            else:
                ours = o("suspended, r0 = 0.46 um") if key == "sus046" else o(f"supported, r0 = {r0 * 1e6:.2f} um")
            rows.append(dict(test=f"Zhang 2015, {'suspended' if kind == 'sus' else 'supported'}, r0 {r0 * 1e6:.2f} um", mode=mode,
                             unit="K per absorbed uW", measured=MEAS[key], ours=ours, model_b=model_b_zhang(dph, dfm, kind, r0 * 1e6, mode),
                             model_c=model_c_zhang(M, kind, r0, mode, M["BASIS"], M["FREE_DOFS"]),
                             model_c_fine_mesh=model_c_zhang(M, kind, r0, mode, bf, ff)))
    ours_b2 = ob1[ob1.benchmark.str.startswith("B2")].model.values
    for (d, k, tau), ob in zip(DOLL, ours_b2):
        rows.append(dict(test=f"Dolleman 2018, MoS2 drum {d:.0f} um", mode="as written", unit="ns", measured=tau * 1e9, ours=ob,
                         model_b=model_b_doll(dph, dfm, d, k) * 1e9, model_c=model_c_doll(M, d, k) * 1e9, model_c_fine_mesh=np.nan))
    b = pd.DataFrame(rows)
    for c in ("ours", "model_b", "model_c", "model_c_fine_mesh"):
        b[c + "_over_measured"] = b[c] / b.measured
    return b


def same_inputs(dph, dfm, M):
    ETA, KS, KF, AS, AP, ASIN = M["ETA_OPT"], 2.8, 25.0, 0.06, 0.05, 2e-4
    hmean = model_c_hole_mean_fn(M)
    cw = M["solve_cw_bare_mose2"](KF, AS) / ETA
    md = replace(dph.Model(), A_mose2=AS); mem = dfm.Membrane(k_W_mK=KS)
    sd = dfm.Sheet(md, mem, "full", KF * 0.65e-9, dfm.film_C(md, "MoSe2", False), AS); Td = sd.steady(1.0)
    c0 = hm.Case(k_sub=KF, A_sub=AS, precursor=False, neighbours_covered=True, k_sin=KS, eta=1.0); phi = c0.phi
    g1 = hm.Grid(replace(c0, A_out_sheet=AS + (1 - phi) * ASIN)); o1 = g1.observe(g1.steady(1e-3))
    g0 = hm.Grid(c0); o0 = g0.observe(g0.steady(1e-3))
    c2 = replace(c0, precursor=True, A_prec=AP, prec_on_web=True, A_out_sheet=(AS + AP) + (1 - phi) * ASIN)

    def model_c_p(tp):
        db = M["STEP_DB"]["mose2"]
        return hmean((AS + AP) * M["sample_step_tensor"](db["film"], [tp])[0] / ETA + ASIN * M["sample_step_tensor"](db["grid"], [tp])[0] / ETA)

    def model_b_p(tp):
        s = dfm.Sheet(md, mem, "full", KF * 0.65e-9, dfm.film_C(md, "MoSe2", True), AS + AP, h0_um=0.04, growth=1.05)
        return float(s.transient(1.0, tp, n_steps=200)["mean"][-1])

    def ours_p(tp):
        ts, ob, _ = hm.Grid(c2).pulse(1e-3, tp, tp * 1.001)
        return float(ob.avg.values[np.argmin(abs(ts - tp))])

    rows = [dict(code="Model C", geometry="2-D, every hole drawn, square window", cw_centre=cw[M["CENTER_NODE"]], cw_hole_mean=hmean(cw),
                 rise_300us=model_c_p(300e-6), rise_10ms=model_c_p(10e-3)),
            dict(code="Model B", geometry="axisymmetric, holes as effective medium", cw_centre=Td[0], cw_hole_mean=sd.hole_mean(Td),
                 rise_300us=model_b_p(300e-6), rise_10ms=model_b_p(10e-3)),
            dict(code="ours", geometry="axisymmetric, holes as effective medium", cw_centre=o1["centre"], cw_hole_mean=o1["avg"],
                 rise_300us=ours_p(300e-6), rise_10ms=ours_p(10e-3)),
            dict(code="ours as configured", geometry="MoSe2 on the SiN web does not absorb", cw_centre=o0["centre"], cw_hole_mean=o0["avg"],
                 rise_300us=np.nan, rise_10ms=np.nan)]
    d = pd.DataFrame(rows); d["ratio_300us_10ms"] = d.rise_300us / d.rise_10ms
    return d


def own_results(model_b_dir, M):
    hmean = model_c_hole_mean_fn(M)
    cs = pd.read_csv(OUT / "case_summary.csv"); cs = cs[cs.scenarios == "plausible"].set_index("case")
    fem = json.load(open(Path(model_b_dir) / "outputs" / "fem_results.json"))["mc"]["both"]
    rows = []
    for case, ck, dk, sub, tp in (("S1 graphene, 10 ms", "S1 graphene, 10 ms", "graphene_mean", "graphene", 10e-3),
                                  ("S2 MoSe2, 10 ms", "S2 MoSe2, 10 ms", "mose2_10ms_mean", "mose2", 10e-3),
                                  ("S2 MoSe2, 300 us", "S2 MoSe2, 300 µs", "mose2_300us_mean", "mose2", 300e-6)):
        lo, nom, hi = M["eval_pulse_field_bounds"](sub, [tp], 9.2, tp, "metadata")
        r = cs.loc[ck] if ck in cs.index else cs.loc[[i for i in cs.index if i.startswith(ck[:12])][0]]
        rows.append(dict(case=case, ours_nominal=r.nominal_end_avg_K, ours_low=r.end_avg_K_min, ours_high=r.end_avg_K_max,
                         model_b_median=298 + fem[dk]["p50"], model_b_p05=298 + fem[dk]["p05"], model_b_p95=298 + fem[dk]["p95"],
                         model_c_hole_mean=hmean(nom[0]), model_c_hole_mean_low=hmean(lo[0]), model_c_hole_mean_high=hmean(hi[0]),
                         model_c_centre=nom[0, M["CENTER_NODE"]]))
    return pd.DataFrame(rows)


def figure(b, s, path):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1.7, 1]))
    codes = [("ours", "#1b6ca8", "o"), ("model_b", "#d9822b", "s"), ("model_c", "#5a9e4b", "^")]
    labels = ["Zhang susp.\nas written", "Zhang susp.\n+ substrate", "Zhang supp.\n0.46 µm", "Zhang supp.\n0.62 µm",
              "Dolleman\n5 µm", "Dolleman\n8 µm"]
    sel = [0, 1, 3, 5, 6, 7]
    x = np.arange(len(sel))
    for j, (c, col, mk) in enumerate(codes):
        a1.plot(x + (j - 1) * 0.18, b[c + "_over_measured"].values[sel], mk, color=col, ms=6, ls="none",
                label={"ours": "ours", "model_b": "Model B", "model_c": "Model C"}[c])
    a1.axhline(1, color="#6B6B6B", lw=0.8); a1.axhspan(0.9, 1.1, color="#dddddd", zorder=0)
    a1.set_xticks(x); a1.set_xticklabels(labels, fontsize=7); a1.set_ylabel("model / measured")
    a1.set_ylim(0.4, 2.1); a1.legend(loc="upper left", ncol=3, fontsize=8)
    a1.set_title("Published experiments", loc="left", fontsize=9)
    a1.text(0.99, 0.02, "grey band: ±10 %", transform=a1.transAxes, ha="right", fontsize=7, color="#6B6B6B")
    s3 = s.iloc[:3]
    xx = np.arange(3)
    a2.bar(xx - 0.18, s3.rise_10ms, 0.34, color="#444444", label="10 ms")
    a2.bar(xx + 0.18, s3.rise_300us, 0.34, color="#aaaaaa", label="300 µs")
    for i, r in enumerate(s3.itertuples()):
        a2.text(i, r.rise_10ms + 6, f"ratio {r.ratio_300us_10ms:.2f}", ha="center", fontsize=7)
    a2.set_xticks(xx); a2.set_xticklabels(["Model C", "Model B", "ours"]); a2.set_ylabel("hole-mean rise (K per mW)")
    a2.set_ylim(0, s3.rise_10ms.max() * 1.25); a2.legend(loc="upper right", fontsize=8, ncol=2, bbox_to_anchor=(1.0, 1.02))
    a2.set_title("Same TEM inputs in all codes", loc="left", fontsize=9)
    for ax, l in ((a1, "a"), (a2, "b")):
        ax.text(-0.12, 1.04, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-b", required=True, help="the model B folder (fem_membrane.py, pulse_heating.py, data/)")
    ap.add_argument("--model-c", required=True, help="Model C's simulator file")
    a = ap.parse_args()
    dph, dfm = load_model_b(a.model_b)
    M = load_model_c(a.model_c)
    b = benchmarks(dph, dfm, M); b.to_csv(OUT / "team_benchmark.csv", index=False)
    s = same_inputs(dph, dfm, M); s.to_csv(OUT / "team_same_inputs.csv", index=False)
    o = own_results(a.model_b, M); o.to_csv(OUT / "team_own_results.csv", index=False)
    f = pd.DataFrame([ours_nominal_covered(False), ours_nominal_covered(True)]); f.to_csv(OUT / "team_film_on_web.csv", index=False)
    figure(b, s, OUT / "fig8_team_benchmark.png")
    pd.set_option("display.width", 250)
    for name, d in (("benchmarks", b), ("same inputs", s), ("each code's own hackathon numbers (K)", o), ("our film-on-web check", f)):
        print(f"\n== {name}\n" + d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
