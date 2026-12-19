#!/usr/bin/env python3
"""Power ladder and Arrhenius thermal budget on top of the membrane FEM.

    python fem_ladder.py       # about 1 minute; writes outputs/fem_ladder.json, fig7_ladder.png, fig8_thermal_budget.png

Ladder: modelled end-of-pulse temperature at each published staircase power (10 ms), the published outcome at that
power, and the 300 us power that reaches the same end-of-pulse temperature.  The model is linear in power, so each
draw is run once at 9.2 mW and scaled.

Thermal budget: B(Ea) = integral exp(-Ea/kB (1/T(t) - 1/600 K)) dt over the pulse and the cool-down, for
Ea in 1-3 eV.  Ratios of B between pulse schemes need no rate prefactor.
"""
import json
import numpy as np
from dataclasses import replace

from pulse_heating import Model, OUT, T0
from fem_membrane import Config, calibrate, run_case
from fem_study import CONFIGS, sample, pct

KB = 8.617333e-5      # eV/K
TREF = 600.0
EAS = (1.0, 1.5, 2.0, 3.0)
MESH = dict(h0_um=0.04, growth=1.05, n_steps=240)
AFTER = 30e-3

# published outcomes (ACS Nano 15, 8638, Fig. 3 / Fig. 5 and text; 10 ms, 0.5 Hz, five pulses per power)
LADDER = {
    "MoSe2": [(7.1, "first nanocrystals and nanochains"), (9.2, "small polycrystalline 2D domains"),
              (13.5, "epitaxial WSe2/MoSe2"), (14.9, "dewetting"), (16.7, "dewetting")],
    "graphene": [(7.1, "first crystalline nanophases"), (9.2, "vertical structures, highest density"),
                 (13.4, "planar 1-3 layer WSe2"), (17.1, "dewetting"), (20.0, "dewetting")],
}
FIG_S4 = (28.0, "single 300 us pulse: crystalline film, no dewetting reported")


def dose(t, rise, scale, Ea):
    T = T0 + scale * rise
    f = np.exp(-Ea / KB * (1.0 / T - 1.0 / TREF))
    return float(np.trapezoid(f, t))


def draws(cfgname, n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        m, mem, kfilm = sample(rng)
        cfg = replace(CONFIGS[cfgname], k_film_W_mK=kfilm)
        kf, eta = calibrate(m, mem, cfg, h0_um=MESH["h0_um"], growth=MESH["growth"])
        if not np.isfinite(kf):
            continue
        d = dict(cfg=cfgname)
        for key, sub, tp in (("m10", "MoSe2", 10e-3), ("m03", "MoSe2", 300e-6), ("g10", "graphene", 10e-3)):
            r = run_case(m, mem, cfg, kf, eta, sub, 9.2, tp, after_s=AFTER, **MESH)
            i_end = int(np.searchsorted(r["t"], tp * (1 + 1e-9)))
            d[key] = dict(t=r["t"], mean=r["mean"], centre=r["centre"],
                          end_mean=float(r["mean"][i_end]), end_centre=float(r["centre"][i_end]))
        out.append(d)
    return out


def main(n=250):
    OUT.mkdir(exist_ok=True)
    D = draws("hole/eta", n, 11) + draws("full/eta", n, 12)
    res = dict(n=len(D), ladder={}, budget={})
    # ---------------- ladder
    for sub, key in (("MoSe2", "m10"), ("graphene", "g10")):
        rows = []
        for P, label in LADDER[sub]:
            s = P / 9.2
            m_ = np.array([d[key]["end_mean"] * s for d in D]); c_ = np.array([d[key]["end_centre"] * s for d in D])
            row = dict(power_mW=P, outcome=label,
                       T10_mean={k: T0 + v for k, v in pct(m_).items()}, T10_centre={k: T0 + v for k, v in pct(c_).items()})
            if sub == "MoSe2":
                ratio = np.array([d["m03"]["end_mean"] / d["m10"]["end_mean"] for d in D])
                row["P300_equal_mean_T"] = pct(P / ratio)
                ratio_c = np.array([d["m03"]["end_centre"] / d["m10"]["end_centre"] for d in D])
                row["P300_equal_centre_T"] = pct(P / ratio_c)
            rows.append(row)
        res["ladder"][sub] = rows
    s28 = FIG_S4[0] / 9.2
    m28 = np.array([d["m03"]["end_mean"] * s28 for d in D]); c28 = np.array([d["m03"]["end_centre"] * s28 for d in D])
    eq = np.array([FIG_S4[0] * d["m10"]["end_mean"] / d["m03"]["end_mean"] for d in D])
    res["fig_s4"] = dict(power_mW=FIG_S4[0], outcome=FIG_S4[1], T300_mean={k: T0 + v for k, v in pct(m28).items()},
                         T300_centre={k: T0 + v for k, v in pct(c28).items()},
                         equivalent_10ms_power_mW=pct(FIG_S4[0] * np.array([d["m03"]["end_mean"] / d["m10"]["end_mean"] for d in D])))
    # ---------------- thermal budget
    for metric in ("mean", "centre"):
        res["budget"][metric] = {}
        for Ea in EAS:
            Rb, Rc, R28_149, R28_135 = [], [], [], []
            for d in D:
                a, b = d["m10"], d["m03"]
                ratio = b["end_" + metric] / a["end_" + metric]
                Ba = dose(a["t"], a[metric], 1.0, Ea)
                Bb = dose(b["t"], b[metric], 1.0, Ea)
                Bc = dose(b["t"], b[metric], 1.0 / ratio, Ea)                      # 300 us at matched end temperature
                B28 = dose(b["t"], b[metric], 28.0 / 9.2, Ea)
                B149 = dose(a["t"], a[metric], 14.9 / 9.2, Ea)
                B135 = dose(a["t"], a[metric], 13.5 / 9.2, Ea)
                Rb.append(Bb / Ba); Rc.append(Bc / Ba); R28_149.append(B28 / B149); R28_135.append(B28 / B135)
            res["budget"][metric][str(Ea)] = dict(
                dose_300us_over_10ms_same_power=pct(Rb), dose_300us_matched_T_over_10ms=pct(Rc),
                dose_28mW_300us_over_10ms_14p9mW=pct(R28_149), dose_28mW_300us_over_10ms_13p5mW=pct(R28_135),
                frac_28_below_14p9=float(np.mean(np.array(R28_149) < 1)), frac_28_below_13p5=float(np.mean(np.array(R28_135) < 1)))
    with open(OUT / "fem_ladder.json", "w") as fh:
        json.dump(res, fh, indent=1)
    import make_figures_ladder
    make_figures_ladder.make(res)
    report(res)
    return res


def report(res):
    print(f"draws: {res['n']}")
    for sub in ("MoSe2", "graphene"):
        print(f"\n{sub} ladder (10 ms): hole-mean T median [5-95], centre median; 300 us power for equal mean T")
        for r in res["ladder"][sub]:
            line = f"  {r['power_mW']:5.1f} mW  {r['T10_mean']['p50']:4.0f} [{r['T10_mean']['p05']:4.0f}-{r['T10_mean']['p95']:4.0f}] K  centre {r['T10_centre']['p50']:4.0f} K  {r['outcome']}"
            if "P300_equal_mean_T" in r:
                q = r["P300_equal_mean_T"]; line += f"  | 300us: {q['p50']:.1f} [{q['p05']:.1f}-{q['p95']:.1f}] mW"
            print(line)
    f = res["fig_s4"]
    print(f"\nFig S4 point 28 mW/300 us: hole-mean {f['T300_mean']['p50']:.0f} [{f['T300_mean']['p05']:.0f}-{f['T300_mean']['p95']:.0f}] K, centre {f['T300_centre']['p50']:.0f} K; "
          f"equal 10 ms power {f['equivalent_10ms_power_mW']['p50']:.1f} [{f['equivalent_10ms_power_mW']['p05']:.1f}-{f['equivalent_10ms_power_mW']['p95']:.1f}] mW")
    for metric, b in res["budget"].items():
        print(f"\nThermal budget ({metric})")
        for Ea, v in b.items():
            a, c, d1 = v["dose_300us_over_10ms_same_power"], v["dose_300us_matched_T_over_10ms"], v["dose_28mW_300us_over_10ms_14p9mW"]
            print(f"  Ea {Ea} eV: 300us same P / 10ms = {a['p50']:.3f} [{a['p05']:.3f}-{a['p95']:.3f}]; 300us matched-T / 10ms = {c['p50']:.3f} [{c['p05']:.3f}-{c['p95']:.3f}]; "
                  f"28mW@300us / 14.9mW@10ms = {d1['p50']:.2f} [{d1['p05']:.2f}-{d1['p95']:.2f}] (below 1 in {100*v['frac_28_below_14p9']:.0f}%)")


if __name__ == "__main__":
    main()
