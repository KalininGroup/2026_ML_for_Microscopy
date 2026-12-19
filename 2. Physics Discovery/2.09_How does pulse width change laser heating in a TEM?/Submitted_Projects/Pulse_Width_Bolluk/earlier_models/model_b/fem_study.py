#!/usr/bin/env python3
"""Run the membrane FEM for the three cases, with ranges, and write outputs/fem_results.json + figures.

    python fem_study.py            # about 1 minute
"""
import json
from pathlib import Path
import numpy as np
from dataclasses import replace

from pulse_heating import Model, RANGES, OUT, GEOM, lumped, case_summary, sample_models, ranges_for_case
from fem_membrane import Membrane, Config, calibrate, run_case, selftest, T0

CASES = [("S1 graphene, 10 ms", "graphene", 9.2, 10e-3),
         ("S2 MoSe2, 10 ms", "MoSe2", 9.2, 10e-3),
         ("S2 MoSe2, 300 us", "MoSe2", 9.2, 300e-6)]
CONFIGS = {"hole/eta": Config("hole", "eta"), "full/eta": Config("full", "eta"), "hole/kappa": Config("hole", "kappa")}
MESH = dict(h0_um=0.04, growth=1.05, n_steps=120)       # converged to <0.3 K (see selftest notes)
THR = 575.0 - T0                                         # 575 K: just above 300 C


def time_above(t, T, thr):
    above = T >= thr
    if not above.any():
        return 0.0
    tt = 0.0
    for i in range(len(t) - 1):
        a, b = T[i], T[i + 1]
        if a >= thr and b >= thr:
            tt += t[i + 1] - t[i]
        elif (a >= thr) != (b >= thr):
            f = (thr - a) / (b - a)
            tt += (t[i] + f * (t[i + 1] - t[i]) - t[i]) if a >= thr else (t[i + 1] - (t[i] + f * (t[i + 1] - t[i])))
    return float(tt)


def nominal(cfgname, with_curves=True):
    m, mem, cfg = Model(), Membrane(), CONFIGS[cfgname]
    kf, eta = calibrate(m, mem, cfg)
    out = dict(config=cfgname, kappa_film_uW_per_K=kf * 1e6, k_film_W_mK=kf / 0.65e-9, eta=eta, cases=[])
    for name, sub, P, tp in CASES:
        r = run_case(m, mem, cfg, kf, eta, sub, P, tp, after_s=10e-3, **MESH)
        i_end = int(np.searchsorted(r["t"], tp * (1 + 1e-9)))
        c = dict(name=name, substrate=sub, power_mW=P, pulse_s=tp,
                 end_centre_K=float(r["centre"][i_end]), end_mean_K=float(r["mean"][i_end]), end_edge_K=float(r["edge"][i_end]),
                 steady_centre_K=r["steady_centre"], steady_mean_K=r["steady_mean"], steady_edge_K=r["steady_edge"],
                 fraction_of_steady_mean=float(r["mean"][i_end]) / r["steady_mean"],
                 time_above_575K_mean_ms=1e3 * time_above(r["t"], r["mean"] + T0 - T0, THR),
                 time_above_575K_centre_ms=1e3 * time_above(r["t"], r["centre"], THR))
        if with_curves:
            keep = np.unique(np.round(np.geomspace(1, len(r["t"]) - 1, 260)).astype(int))
            c["curve"] = dict(t=r["t"][keep].tolist(), centre=r["centre"][keep].tolist(),
                              mean=r["mean"][keep].tolist(), edge=r["edge"][keep].tolist())
            sh = r["sheet"]
            # radial profile at the end of the pulse, to 40 um
            run_end = run_case(m, mem, cfg, kf, eta, sub, P, tp, **MESH)
            sel = sh.r * 1e6 <= 40
            c["profile_end"] = dict(r_um=(sh.r[sel] * 1e6).tolist(), dT=run_end["T_final"][sel].tolist())
        out["cases"].append(c)
    return out


def sample(rng):
    m = replace(Model(), A_mose2=rng.uniform(*RANGES["A_mose2"]), A_prec=rng.uniform(*RANGES["A_prec"]),
                slope_K_per_mW=rng.uniform(*RANGES["slope_K_per_mW"]),
                graphene_G_ratio=float(np.exp(rng.uniform(*np.log(RANGES["graphene_G_ratio"])))),
                C_scale=float(np.exp(rng.uniform(*np.log(RANGES["C_scale"])))))
    mem = Membrane(k_W_mK=rng.uniform(1.5, 3.5), ring_um=rng.uniform(0.0, 2.0), R_out_um=rng.uniform(200, 282))
    kfilm = float(np.exp(rng.uniform(np.log(11), np.log(40))))
    return m, mem, kfilm


def monte_carlo(cfgname, n=300, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        m, mem, kfilm = sample(rng)
        cfg = replace(CONFIGS[cfgname], k_film_W_mK=kfilm)
        kf, eta = calibrate(m, mem, cfg, h0_um=MESH["h0_um"], growth=MESH["growth"])
        if not np.isfinite(kf):
            continue
        row = [eta]
        for name, sub, P, tp in CASES:
            r = run_case(m, mem, cfg, kf, eta, sub, P, tp, **MESH)
            row += [r["centre"][-1], r["mean"][-1]]
        rows.append(row)
    return np.array(rows)


def custom(power_mW=9.2, pulse_ms=0.3, substrate="MoSe2", n=300, verbose=True):
    """End-of-pulse temperature for any power / pulse width / substrate: one-temperature model and membrane FEM (Monte Carlo, both absorption pictures)."""
    tp = pulse_ms * 1e-3
    s = case_summary(Model(), substrate, power_mW, tp)
    vals = []
    for cfgname in ("hole/eta", "full/eta"):
        rng = np.random.default_rng(3)
        for _ in range(n):
            m, mem, kfilm = sample(rng)
            cfg = replace(CONFIGS[cfgname], k_film_W_mK=kfilm)
            kf, eta = calibrate(m, mem, cfg, h0_um=MESH["h0_um"], growth=MESH["growth"])
            if np.isfinite(kf):
                vals.append(run_case(m, mem, cfg, kf, eta, substrate, power_mW, tp, **MESH)["mean"][-1] + T0)
    rg = ranges_for_case(substrate, power_mW, tp, sample_models())
    out = dict(power_mW=power_mW, pulse_ms=pulse_ms, substrate=substrate, lumped_K=float(s["T_end_K"]),
               lumped_range_K=[rg["p05"], rg["p95"]], fem_K=pct(np.array(vals)), n=len(vals))
    if verbose:
        f = out["fem_K"]
        print(f"{substrate}, {power_mW} mW, {pulse_ms} ms: one-temperature model {out['lumped_K']:.0f} K ({out['lumped_range_K'][0]:.0f}-{out['lumped_range_K'][1]:.0f}); "
              f"membrane FEM hole mean {f['p50']:.0f} K ({f['p05']:.0f}-{f['p95']:.0f}), {out['n']} draws")
    return out


def pct(x):
    return dict(p05=float(np.percentile(x, 5)), p50=float(np.percentile(x, 50)), p95=float(np.percentile(x, 95)))


def main():
    OUT.mkdir(exist_ok=True)
    selftest()
    res = dict(membrane=Membrane().__dict__, porosity=Membrane().porosity, k_factor=Membrane().k_factor,
               mesh=MESH, nominal={}, mc={})
    for name in CONFIGS:
        res["nominal"][name] = nominal(name)
    lump = []
    m = Model()
    for name, sub, P, tp in CASES:
        s = case_summary(m, sub, P, tp)
        lump.append(dict(name=name, end_rise_K=s["T_end_K"] - T0))
    res["lumped"] = lump
    allrows = []
    for name in ("hole/eta", "full/eta"):
        rows = monte_carlo(name)
        allrows.append(rows)
        res["mc"][name] = dict(n=len(rows), eta=pct(rows[:, 0]),
                               graphene_mean=pct(rows[:, 2]), mose2_10ms_mean=pct(rows[:, 4]), mose2_300us_mean=pct(rows[:, 6]),
                               graphene_centre=pct(rows[:, 1]), mose2_10ms_centre=pct(rows[:, 3]), mose2_300us_centre=pct(rows[:, 5]),
                               ratio_300us_over_10ms_mean=pct(rows[:, 6] / rows[:, 4]),
                               ratio_300us_over_10ms_centre=pct(rows[:, 5] / rows[:, 3]),
                               diff_10ms_minus_300us_mean=pct(rows[:, 4] - rows[:, 6]))
    both = np.vstack(allrows)
    res["mc"]["both"] = dict(n=len(both), eta=pct(both[:, 0]),
                             graphene_mean=pct(both[:, 2]), mose2_10ms_mean=pct(both[:, 4]), mose2_300us_mean=pct(both[:, 6]),
                             graphene_centre=pct(both[:, 1]), mose2_10ms_centre=pct(both[:, 3]), mose2_300us_centre=pct(both[:, 5]),
                             ratio_300us_over_10ms_mean=pct(both[:, 6] / both[:, 4]),
                             ratio_300us_over_10ms_centre=pct(both[:, 5] / both[:, 3]),
                             diff_10ms_minus_300us_mean=pct(both[:, 4] - both[:, 6]))
    # per-draw hole-mean rises (K above 298 K), kept so the paired comparison can be plotted
    res["draws"] = {"graphene": both[:, 2].round(2).tolist(), "mose2_10ms": both[:, 4].round(2).tolist(),
                    "mose2_300us": both[:, 6].round(2).tolist(), "config": [0] * len(allrows[0]) + [1] * len(allrows[1])}
    with open(OUT / "fem_results.json", "w") as fh:
        json.dump(res, fh, indent=1)
    import make_figures_fem
    make_figures_fem.make(res)
    report(res)
    return res


def report(res):
    print(f"\nFEM with SiNx membrane (porosity {res['porosity']:.3f}, k factor {res['k_factor']:.2f})")
    for name, nm in res["nominal"].items():
        print(f"\n[{name}] kappa_film {nm['kappa_film_uW_per_K']:.4f} uW/K (k = {nm['k_film_W_mK']:.0f} W/mK)  eta = {nm['eta']:.3f}")
        for c in nm["cases"]:
            print(f"  {c['name']:<20} end rise: mean {c['end_mean_K']:6.1f} K  centre {c['end_centre_K']:6.1f} K  edge {c['end_edge_K']:6.1f} K"
                  f" | {100*c['fraction_of_steady_mean']:.0f}% of steady | >575 K: mean {c['time_above_575K_mean_ms']:.2f} ms, centre {c['time_above_575K_centre_ms']:.2f} ms")
    for k, v in res["mc"].items():
        print(f"\nMC [{k}] n={v['n']}  eta {v['eta']['p05']:.2f}-{v['eta']['p95']:.2f}")
        for q in ("graphene_mean", "mose2_10ms_mean", "mose2_300us_mean", "ratio_300us_over_10ms_mean", "diff_10ms_minus_300us_mean", "mose2_10ms_centre", "mose2_300us_centre"):
            d = v[q]
            print(f"   {q:<28} {d['p05']:7.2f} / {d['p50']:7.2f} / {d['p95']:7.2f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Membrane FEM study (three cases), or one custom case with --power/--pulse-ms/--substrate")
    ap.add_argument("--power", type=float, help="pulse-on power in mW (custom case)")
    ap.add_argument("--pulse-ms", type=float, help="pulse width in ms (custom case)")
    ap.add_argument("--substrate", default="MoSe2", choices=["MoSe2", "graphene"])
    a = ap.parse_args()
    if a.power is not None or a.pulse_ms is not None:
        custom(a.power or 9.2, a.pulse_ms or 0.3, a.substrate)
    else:
        main()
