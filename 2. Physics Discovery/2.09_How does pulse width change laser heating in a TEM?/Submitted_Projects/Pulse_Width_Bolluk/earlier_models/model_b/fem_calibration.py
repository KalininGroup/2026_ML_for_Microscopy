#!/usr/bin/env python3
"""Which single input would have to be off to reconcile the literature values with the published 17 K/mW?

With literature thermal and optical values and no free parameter, the membrane FEM overshoots the published
bare-MoSe2 slope (17 K/mW, hole mean). Each row below fixes every input at its nominal value except one, solves for the
value of that one input that gives exactly 17 K/mW (absorbed-power scale eta = 1), then reruns the 9.2 mW pulses.
The last columns show whether the pulse-width conclusion depends on which input is blamed.

    python fem_calibration.py        # about 20 s  -> outputs/fem_calibration.json
"""
import json
from dataclasses import replace
import numpy as np
from scipy.optimize import brentq

from pulse_heating import Model, OUT, T0
from fem_membrane import Membrane, Config, calibrate, run_case, Sheet, film_C

MESH = dict(h0_um=0.04, growth=1.05, n_steps=120)
CASES = [("MoSe2", 10e-3), ("MoSe2", 300e-6)]


def end_means(m, mem, cfg, kf, eta):
    out = []
    for sub, tp in CASES:
        r = run_case(m, mem, cfg, kf, eta, sub, 9.2, tp, **MESH)
        out.append(float(r["mean"][-1]) + T0)          # run ends with the pulse
    return out


def row(label, nominal, needed, plausible, m, mem, cfg, kf, eta, note=""):
    t10, t300 = end_means(m, mem, cfg, kf, eta)
    return dict(input=label, nominal=nominal, needed=needed, plausible=plausible, eta=float(eta),
                T_10ms_K=t10, T_300us_K=t300, ratio=(t300 - T0) / (t10 - T0), diff_K=t10 - t300, note=note)


def main():
    m0, mem0 = Model(), Membrane()
    cfg = Config("hole", "eta")
    kf0, eta0 = calibrate(m0, mem0, cfg, **{k: MESH[k] for k in ("h0_um", "growth")})
    slope_model = m0.slope_K_per_mW / eta0            # K/mW the literature values would give
    rows = []
    rows.append(row("Baseline: all literature values, absorbed power scaled by eta", "eta = 1", f"eta = {eta0:.2f}",
                    "this is the fit used in the doc", m0, mem0, cfg, kf0, eta0))

    # 1. monolayer absorptance alone (precursor absorptance held at 5 %)
    A_new = m0.A_mose2 * eta0
    m1 = replace(m0, A_mose2=A_new)
    kf1, e1 = calibrate(m1, mem0, cfg, **{k: MESH[k] for k in ("h0_um", "growth")})
    rows.append(row("MoSe2 absorptance (precursor held at 5 %)", f"{100*m0.A_mose2:.0f} %", f"{100*A_new:.1f} %",
                    "unlikely: the starter table gives 5-7 %", m1, mem0, cfg, kf1, e1,
                    "the 5 % precursor then dominates the absorbed power of the precursor-covered film"))

    # 2. film in-plane conductivity (hole-only light, eta = 1)
    cfgk = Config("hole", "kappa")
    kfk, ek = calibrate(m0, mem0, cfgk, **{k: MESH[k] for k in ("h0_um", "growth")})
    rows.append(row("Film in-plane conductivity", "20 W/mK (11-40)", f"{kfk/0.65e-9:.0f} W/mK",
                    "no: about 10x the usual monolayer value", m0, mem0, cfgk, kfk, ek))

    # 3. beam size (light lands on the hole only); scale both 1/e^2 radii
    def eta_of_scale(s):
        return calibrate(replace(m0, a_um=m0.a_um * s, b_um=m0.b_um * s), mem0, cfg, **{k: MESH[k] for k in ("h0_um", "growth")})[1] - 1.0
    try:
        s = brentq(eta_of_scale, 1.0, 12.0, xtol=1e-4)
        ms = replace(m0, a_um=m0.a_um * s, b_um=m0.b_um * s)
        kfs, es = calibrate(ms, mem0, cfg, **{k: MESH[k] for k in ("h0_um", "growth")})
        rows.append(row("Beam size (both 1/e² radii)", f"{m0.a_um:.1f} x {m0.b_um:.1f} um", f"{s*m0.a_um:.1f} x {s*m0.b_um:.1f} um ({s:.1f}x)",
                        "no: the spot was measured on this system (3.7 x 5.2 um)", ms, mem0, cfg, kfs, es))
    except ValueError:
        rows.append(dict(input="Beam size", nominal=f"{m0.a_um:.1f} x {m0.b_um:.1f} um", needed="none needed (the baseline already matches)", plausible="n/a"))

    # 4. membrane conductivity: how far can the sink alone go?
    def eta_of_k(lk):
        return calibrate(m0, replace(mem0, k_W_mK=float(np.exp(lk))), cfg, **{k: MESH[k] for k in ("h0_um", "growth")})[1] - 1.0
    k_hi = 2.5e4
    e_hi = eta_of_k(np.log(k_hi)) + 1.0
    if eta0 >= 0.98:
        rows.append(dict(input="SiNx membrane conductivity", nominal="2.5 W/mK (1.5-3.5)", needed="none needed (the baseline already matches)", plausible="n/a"))
    elif e_hi < 1.0:
        rows.append(dict(input="SiNx membrane conductivity", nominal="2.5 W/mK (1.5-3.5)", needed=f"not reachable (eta still {e_hi:.2f} at 25,000 W/mK)",
                         plausible="no", note="even a perfect sink at the hole edge cannot absorb the gap"))
    else:
        kk = float(np.exp(brentq(eta_of_k, np.log(2.5), np.log(k_hi), xtol=1e-4)))
        memk = replace(mem0, k_W_mK=kk)
        kfm, em = calibrate(m0, memk, cfg, **{k: MESH[k] for k in ("h0_um", "growth")})
        rows.append(row("SiNx membrane conductivity", "2.5 W/mK (1.5-3.5)", f"{kk:.0f} W/mK", "no", m0, memk, cfg, kfm, em))

    # 5. the thermometer: if the published 17 K/mW were a centre reading rather than a hole mean
    def centre_slope(kf):
        s_ = Sheet(m0, mem0, "hole", kf, film_C(m0, "MoSe2", False), m0.A_mose2, **{k: MESH[k] for k in ("h0_um", "growth")})
        return float(s_.steady(1.0)[0])
    eta_c = m0.slope_K_per_mW / centre_slope(kf0)
    rows.append(dict(input="Which temperature the 17 K/mW is (hole mean assumed)", nominal="hole mean",
                     needed=f"centre reading makes it worse (eta = {eta_c:.2f})", plausible="no help",
                     eta=float(eta_c)))

    # 6. the published slope itself
    rows.append(dict(input="Published slope (thermometry)", nominal="17 K/mW", needed=f"{slope_model:.0f} K/mW ({slope_model/17:.1f}x)",
                     plausible="possible only if EELS exciton thermometry reads low by that factor", eta=float(eta0)))

    out = dict(eta_baseline=float(eta0), literature_slope_K_per_mW=float(slope_model), rows=rows)
    with open(OUT / "fem_calibration.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"literature values predict {slope_model:.0f} K/mW (hole mean) against the published 17 (eta = {eta0:.2f})\n")
    for r in rows:
        extra = f"  10 ms {r['T_10ms_K']:.0f} K, 300 us {r['T_300us_K']:.0f} K, ratio {r['ratio']:.2f}" if "T_10ms_K" in r else ""
        print(f"{r['input'][:55]:<56}{r['needed']:<45}{extra}")
    return out


if __name__ == "__main__":
    main()
