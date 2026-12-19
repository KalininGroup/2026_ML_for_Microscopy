#!/usr/bin/env python3
"""Why the model does not match the Waviks paper: the beam may be wider than the quoted 1/e^2 radii.

Two independent comparisons, scanned over a beam-width scale s (both radii x s):
  (a) Wu et al. 2018 (20 nm AgNi on 20 nm SiO2, COMSOL, quoted beam 3.7 x 5.2 um): with the beam scaled by s, fit absorption A
      (closed form) and film conductivity k (1-D search) to five temperatures read from their text; report the rms relative error.
  (b) The Vesta membrane FEM (bare MoSe2, 17 K/mW): the absorbed-power scale eta that the literature values need, for light
      landing only on the hole ("hole") and for film absorbing across the whole spot ("full"); and the 9.2 mW end temperatures.
eta = 1 means the literature values reproduce 17 K/mW without any fitted scale.

    python diagnose_beam.py        # about 1 minute -> outputs/beam_diagnosis.json, outputs/fig11_beam_width.png
"""
import json
from dataclasses import replace
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

import validate_wu2018 as wu
from pulse_heating import Model, GEOM0, OUT, T0
from fem_membrane import Membrane, Config, Sheet, calibrate, run_case

# five temperature rises (K above 20 C) read from the text of Wu et al.: 22.2, 12.8, 36.5 mW at 200 us (centre); 36.5 mW at 20 us (centre); 36.5 mW 200 us at r = 8 um
TARGET = np.array([870.0, 500.0, 1425.0, 1290.0, 920.0])
SCALES = (1.0, 1.2, 1.41, 1.6, 1.8, 2.0, 2.2, 2.5)
TABLE_SCALES = (1.0, 1.41, 1.8, 2.0)
MESH = dict(h0_um=0.04, growth=1.05, n_steps=120)


def wu_sheet(s, k):
    m = replace(Model(), a_um=5.2 * s, b_um=3.7 * s, hole_r_um=0.02)
    mem = Membrane(t_nm=20.0, k_W_mK=1.0, rho=3440.0, c=710.0, pitch_um=1e6, ring_um=0.0,
                   R_out_um=50.0 / np.sqrt(np.pi), A_membrane=0.0)
    return Sheet(m, mem, "full", wu.KAPPA_F * k, wu.C_F, wu.A_FILM, h0_um=0.03, growth=1.04)


def wu_fit(s):
    """Best (A scale, k scale, rms relative error) at beam scale s. Rise is linear in power and in A, so A is closed-form."""
    def base(k):
        sh = wu_sheet(s, k)
        T200 = sh.transient(1.0, 200e-6, n_steps=120)["T_final"]
        T20 = sh.transient(1.0, 20e-6, n_steps=120)["T_final"]
        r8 = float(np.interp(8e-6, sh.r, T200))
        return np.array([22.2 * T200[0], 12.8 * T200[0], 36.5 * T200[0], 36.5 * T20[0], 36.5 * r8])

    def err(lk):
        b = base(np.exp(lk)) / TARGET
        A = b.sum() / (b ** 2).sum()
        return np.sqrt(np.mean((A * b - 1) ** 2)), A

    r = minimize_scalar(lambda lk: err(lk)[0], bounds=(-1.5, 1.5), method="bounded", options=dict(xatol=0.02))
    e, A = err(r.x)
    return dict(scale=s, A_scale=float(A), k_scale=float(np.exp(r.x)), rms=float(e))


def vesta(s):
    m = replace(Model(), a_um=GEOM0["a_um"] * s, b_um=GEOM0["b_um"] * s)
    mem = Membrane()
    out = {}
    for name in ("hole", "full"):
        cfg = Config(name, "eta")
        kf, eta = calibrate(m, mem, cfg, h0_um=MESH["h0_um"], growth=MESH["growth"])
        row = dict(eta=float(eta))
        if s in TABLE_SCALES:
            for key, sub, tp in (("g10", "graphene", 10e-3), ("m10", "MoSe2", 10e-3), ("m300", "MoSe2", 300e-6)):
                row[key] = float(run_case(m, mem, cfg, kf, eta, sub, 9.2, tp, **MESH)["mean"][-1]) + T0
            row["ratio"] = (row["m300"] - T0) / (row["m10"] - T0)
        out[name] = row
    return out


def main():
    res = dict(scales=list(SCALES), wu=[], vesta=[])
    for s in SCALES:
        res["wu"].append(wu_fit(s))
        res["vesta"].append(dict(scale=s, **vesta(s)))
    with open(OUT / "beam_diagnosis.json", "w") as fh:
        json.dump(res, fh, indent=1)
    make_figure(res)
    print("beam scale | Wu fit: A scale, k scale, rms | Vesta eta hole / full | 9.2 mW MoSe2 10 ms / 300 us (hole; full), rise ratio")
    for w, v in zip(res["wu"], res["vesta"]):
        extra = (f" | {v['hole']['m10']:.0f}/{v['hole']['m300']:.0f} K ({v['hole']['ratio']:.2f}); {v['full']['m10']:.0f}/{v['full']['m300']:.0f} K ({v['full']['ratio']:.2f})"
                 if "m10" in v["hole"] else "")
        print(f"  {w['scale']:.2f} | {w['A_scale']:.2f}, {w['k_scale']:.2f}, {100*w['rms']:.1f} % | {v['hole']['eta']:.2f} / {v['full']['eta']:.2f}{extra}")
    return res


def make_figure(res):
    s = np.array(res["scales"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axs[0]
    ax.plot(s, [100 * w["rms"] for w in res["wu"]], "o-", color="#c0392b")
    ax.set_xlabel("beam radii scale (1 = quoted 3.7 x 5.2 um)"); ax.set_ylabel("rms error of the fit to Wu et al. (%)")
    ax.set_title("Wu et al. 2018: five temperatures, absorption and k free", fontsize=10); ax.grid(alpha=0.25)
    ax.set_ylim(0, None)
    ax = axs[1]
    ax.plot(s, [v["hole"]["eta"] for v in res["vesta"]], "o-", color="#2b7bba", label="light only on the hole")
    ax.plot(s, [v["full"]["eta"] for v in res["vesta"]], "s-", color="#e08a1e", label="film absorbs across the spot")
    ax.axhline(1.0, color="0.4", lw=1, ls="--"); ax.text(1.02, 1.03, "literature values need no fitted scale", fontsize=8, color="0.3")
    ax.set_xlabel("beam radii scale (1 = quoted 5.2 x 3.7 um)"); ax.set_ylabel("absorbed-power scale needed for 17 K/mW")
    ax.set_title("Vesta bare MoSe2: scale needed to match 17 K/mW", fontsize=10); ax.legend(fontsize=8); ax.grid(alpha=0.25)
    ax.set_ylim(0, 1.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig11_beam_width.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
