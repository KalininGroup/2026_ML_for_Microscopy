"""Optics study, figure: traces with landmarks, departures per neighbourhood and the registered test.

    python scripts/optics_figure.py        # needs results/optics/summary.json (optics_run.py) and the two data files

Writes results/optics/optics_landmarks.png. Curves are recomputed from the data files; nothing raw is stored.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optics_common as oc  # noqa: E402

NS = oc.NEIGHBOURHOODS


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hu"); ap.add_argument("--zhang")
    ap.add_argument("--summary", default=str(oc.OUT / "summary.json"))
    ap.add_argument("--out", default=str(oc.OUT / "optics_landmarks.png"))
    args = ap.parse_args()
    s = json.loads(Path(args.summary).read_text())
    hu = oc.load_hu(args.hu); z = oc.load_zhang(args.zhang)
    E, nu, R = hu["E"], hu["nu"], hu["R"]
    e_res = oc.hu_track(E, R, oc.HU_DEFAULT)
    dE, _ = oc.hu_shift(nu, e_res, oc.HU_DEFAULT["span"])
    ti = int(np.argmin(z["T_K"]))
    zl, zc = oc.curve_landmarks(z["nu"], z["mu"][ti], "derivative")
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 7.6))

    a = ax[0, 0]
    for side, col, lab in ((+1, "C0", "electron side"), (-1, "0.6", "hole side (mirrored)")):
        x = side * nu
        k = (x > -0.4) & (x < 4.5)
        a.plot(x[k], dE[k], color=col, lw=1.3, label=lab)
    L = s["landmarks"]["Hu electron"]
    for n in (1, 2, 3, 4):
        m, o = L[str(n)]["M"]["pos"], L[str(n)]["O"]["pos"]
        if m is not None:
            a.plot(m, np.interp(m, nu, dE), "v", color="C3", ms=7)
        if o is not None:
            a.plot(o, np.interp(o, nu, dE), "s", color="k", ms=5, mfc="none")
    for n in range(5):
        a.axvline(n, color="0.8", lw=0.8, zorder=0)
    a.plot([], [], "v", color="C3", label="maximum M"); a.plot([], [], "s", color="k", mfc="none", label="steepest rise O")
    a.set(xlabel="|ν|", ylabel="ΔE (meV)", title="a  Optical proxy: exciton shift, Hu et al. Fig. 1c (1.7 K)")
    a.legend(fontsize=8, loc="lower left", ncol=2)

    a = ax[0, 1]
    k = (zc["x"] > 0.15) & (zc["x"] < 3.85)
    a.plot(zc["x"][k], zc["signal"][k], color="C2", lw=1.3)
    for n in (1, 2, 3):
        m, o = zl[n]["M"]["pos"], zl[n]["O"]["pos"]
        a.plot(m, np.interp(m, zc["x"], zc["signal"]), "v", color="C3", ms=7)
        a.plot(o, np.interp(o, zc["x"], zc["signal"]), "s", color="k", ms=5, mfc="none")
    for n in range(5):
        a.axvline(n, color="0.8", lw=0.8, zorder=0)
    a.axhline(0, color="0.5", lw=0.6)
    a.set(xlabel="ν", ylabel="dμ/dν (meV per filling)", xlim=(-0.1, 4.1),
          title=f"b  Thermodynamic: dμ/dν, Zhang et al. Fig. 2c ({z['T_K'][ti]:.1f} K)")

    a = ax[1, 0]
    t = s["test"]; var = s.get("variants", {})

    def bars(dev, w):
        if not var:
            return None
        return np.array([[var[dev][w][str(n)]["median"] - var[dev][w][str(n)]["q05"],
                          var[dev][w][str(n)]["q95"] - var[dev][w][str(n)]["median"]] for n in NS]).T
    n = np.array(NS, float)
    a.errorbar(n - 0.09, t["delta_M_Hu"], yerr=bars("Hu electron", "M"), fmt="v", color="C0", capsize=3, label="Hu M (optical)")
    a.errorbar(n - 0.03, t["delta_M_Zhang"], yerr=bars("Zhang", "M"), fmt="v", color="C2", capsize=3, label="Zhang M (dμ/dν)")
    a.errorbar(n + 0.03, t["delta_O_Hu"], yerr=bars("Hu electron", "O"), fmt="s", color="C0", mfc="none", capsize=3, label="Hu O")
    a.errorbar(n + 0.09, t["delta_O_Zhang"], yerr=bars("Zhang", "O"), fmt="s", color="C2", mfc="none", capsize=3, label="Zhang O")
    th = s["theory"]
    for w, mk, off in (("M", "v", 0.17), ("O", "s", 0.23)):
        med = np.array([th[w][str(k)]["median"] for k in NS]); lo = np.array([th[w][str(k)]["min"] for k in NS])
        hi = np.array([th[w][str(k)]["max"] for k in NS])
        a.errorbar(n + off, med, yerr=[med - lo, hi - med], fmt=mk, color="0.55", mfc="none" if w == "O" else "0.55",
                   capsize=2, lw=0.8, label=f"IPT library {w} (range of 86)")
    oh = s["tunnelling"]["oh2021/fig1c"]["resets"]
    xo = [k for k in NS if oh[str(k)]["status"] == "valid"]
    a.errorbar(np.array(xo) - 0.17, [oh[str(k)]["pos"] - k for k in xo], yerr=0.05, fmt="D", color="C1", capsize=3,
               label="Oh tunnelling reset (±0.05 grid)")
    a.axhline(0, color="k", lw=0.8)
    a.set(xlabel="integer neighbourhood n (electron side)", ylabel="departure δ = landmark − n", xticks=NS,
          title="c  Departures from integer filling", ylim=(-0.42, 0.42))
    a.legend(fontsize=7, ncol=2, loc="lower left")

    a = ax[1, 1]
    if "errors_default" in t:
        names = list(t["errors_default"]); vals = [t["errors_default"][k] for k in names]
        short = ["P transfer\n(Zhang → Hu)", "C0\ninteger", "C1a constant\n(other device)", "C1b constant\n(target LOO)",
                 "C2 integer-locked\nsawtooth"]
        cols = ["C3", "0.6", "0.6", "0.6", "k"]
        a.bar(range(len(vals)), vals, color=cols, width=0.6)
        ens = s.get("ensemble", {}).get(t["deciding_prior"])
        if ens:
            q = np.array([ens["error_q05_q95"][k] for k in names]); med = np.array([ens["median_error"][k] for k in names])
            a.errorbar(range(len(vals)), med, yerr=[med - q[:, 0], q[:, 1] - med], fmt="o", color="w", mec="k", ecolor="k",
                       capsize=3, ms=4, label=f"ensemble median, 5–95 % ({t['deciding_prior']} calibration prior)")
            a.legend(fontsize=7, loc="upper right")
        a.axhline(0.05, color="C3", ls=":", lw=0.9)
        a.set_xticks(range(len(vals))); a.set_xticklabels(short, fontsize=7.5)
        a.set(ylabel="mean absolute error of δ_M(Hu), n = 1, 2, 3",
              title=f"d  Registered test: {t.get('verdict', '')}")
    fig.tight_layout()
    fig.savefig(args.out, dpi=170)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
