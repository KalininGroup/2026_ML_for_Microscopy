#!/usr/bin/env python3
"""Cross-check the membrane solver against the published simulation of Wu et al., Microsc. Microanal. 24, 647 (2018).

That paper (same Waviks laser system and the same 3.7 x 5.2 um 1/e^2 beam) simulates a continuous 20 nm Ag0.5Ni0.5 film on
a 20 nm SiO2 membrane, 50 x 50 um, anchored to Si (COMSOL, Beer-Lambert absorption, T0 = 293.15 K, no radiation or convection).
Their Table 1 supplies every input used here. Published temperatures (read from the text): 22.2 mW / 200 us -> ~890 C;
12.8 mW (steady) -> ~520 C; 36.5 mW / 200 us -> centre ~1445 C and ~940 C at 8 um; 36.5 mW / 20 us -> ~1310 C.

    python validate_wu2018.py        # about 20 s
Run twice: with their absorbed fraction as stated (Beer-Lambert, 20.7 %), and with that fraction scaled by 0.9.
"""
import json
from dataclasses import replace
import numpy as np
from pulse_heating import Model, OUT
from fem_membrane import Membrane, Sheet

T0W = 293.15
R_REFL, ALPHA_CM, D_NM = 0.69, 5.52e5, 20.0
A_FILM = (1 - R_REFL) * (1 - np.exp(-ALPHA_CM * D_NM * 1e-7))          # absorbed fraction, Beer-Lambert
KAPPA_F = 88.0 * D_NM * 1e-9                                            # film sheet conductance (W/K)
C_F = 9700.0 * 340.0 * D_NM * 1e-9                                      # film heat capacity per area (J/m2K)
PUBLISHED = {"22.2 mW, 200 us": 890, "12.8 mW, 200 us": 520, "36.5 mW, 200 us": 1445, "36.5 mW, 20 us": 1310}
RUNS = {"22.2 mW, 200 us": (22.2, 200e-6), "12.8 mW, 200 us": (12.8, 200e-6),
        "36.5 mW, 200 us": (36.5, 200e-6), "36.5 mW, 20 us": (36.5, 20e-6)}


def build(absorb_scale=1.0):
    m = replace(Model(), a_um=5.2, b_um=3.7, hole_r_um=0.02)
    mem = Membrane(t_nm=20.0, k_W_mK=1.0, rho=3440.0, c=710.0, pitch_um=1e6, ring_um=0.0,
                   R_out_um=50.0 / np.sqrt(np.pi), A_membrane=0.0)
    return Sheet(m, mem, "full", KAPPA_F, C_F, A_FILM * absorb_scale, h0_um=0.02, growth=1.02)


def main():
    out = {"absorbed_fraction": float(A_FILM), "published_C": PUBLISHED, "runs": {}}
    for scale in (1.0, 0.9):
        s = build(scale)
        res = {}
        for name, (P, tp) in RUNS.items():
            r = s.transient(P, tp, after_s=300e-6, n_steps=400)
            i = int(np.searchsorted(r["t"], tp * (1 + 1e-9)))
            c = r["centre"]
            t90 = float(r["t"][np.argmax(c >= 0.9 * c[i])]) * 1e6
            res[name] = dict(centre_end_C=T0W + float(c[i]) - 273.15, t90_us=t90)
            if name == "36.5 mW, 200 us":
                T = s.transient(P, tp, n_steps=400)["T_final"]
                res[name]["r8um_C"] = T0W + float(np.interp(8e-6, s.r, T)) - 273.15
        out["runs"][f"absorption x{scale}"] = res
    with open(OUT / "validation_wu2018.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"Beer-Lambert absorbed fraction {A_FILM:.3f}")
    print(f"{'case':<18}{'published C':>12}" + "".join(f"{k:>22}" for k in out["runs"]))
    for name in RUNS:
        row = f"{name:<18}{PUBLISHED[name]:>12}"
        for k in out["runs"]:
            v = out["runs"][k][name]
            row += f"{v['centre_end_C']:>14.0f} ({100*(v['centre_end_C']-20)/(PUBLISHED[name]-20)-100:+.0f}% rise)"
        print(row)
    for k, v in out["runs"].items():
        print(f"{k}: r = 8 um at 36.5 mW/200 us = {v['36.5 mW, 200 us']['r8um_C']:.0f} C (published ~940); "
              f"centre-to-8um {v['36.5 mW, 200 us']['centre_end_C']-v['36.5 mW, 200 us']['r8um_C']:.0f} K (published ~505); "
              f"time to 90 % {v['22.2 mW, 200 us']['t90_us']:.0f} us (published ~25 us to steady)")
    return out


if __name__ == "__main__":
    main()
