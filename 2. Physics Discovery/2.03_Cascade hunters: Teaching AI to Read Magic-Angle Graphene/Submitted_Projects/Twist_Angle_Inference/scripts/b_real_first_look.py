"""B: run B's features on the real STM cascades, raw and after prepare_real (log B-11).

    python scripts/b_real_first_look.py                 # numbers only
    python scripts/b_real_first_look.py --plot /tmp/ch_plots/real.png

nu comes from each panel's own gate_to_filling calibration (cascade_hunters.io.gate_to_nu),
i.e. the authors' nominal axis, not A's fit.
"""
import argparse
import numpy as np
import cascade_hunters as ch
from cascade_hunters.io import gate_to_nu
from ch_team.features import features, prepare_real, band_energy_per_column

PANELS = [("wong2020", "fig1c_low_res"), ("oh2021", "fig1c"), ("choi2021natphys", "fig4a")]


def load(ds, panel):
    x = ch.load_experiment(ds, panel)
    nu = gate_to_nu(x["gate"], x["panel_meta"])
    o = np.argsort(nu)
    return x["didv"][:, o], np.asarray(x["bias"], float), nu[o]


def summary(f):
    r = np.round([z["nu"] for z in f.parts["resets"]], 2)
    w = [(round(z["start_nu"], 2), round(z["end_nu"], 2)) for z in f.parts["pinned_windows"]]
    return f"resets {list(r)}  windows {w}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    maps = []
    for ds, p in PANELS:
        d, b, nu = load(ds, p)
        print(f"== {ds}/{p}  nu {nu.min():.2f}..{nu.max():.2f}, {len(nu)} cols, bias {b.min():.0f}..{b.max():.0f} mV")
        print("   raw:     ", summary(features(d, b, nu)))
        dp, bp, nup = prepare_real(d, b, nu)
        print("   prepared:", summary(features(dp, bp, nup)))
        maps.append((f"{ds}/{p}", dp, bp, nup))
    if a.plot:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, len(maps), figsize=(6 * len(maps), 5), constrained_layout=True)
        for ax, (t, d, b, nu) in zip(axs, maps):
            lo, hi = np.percentile(d, [2, 99.5])
            ax.pcolormesh(nu, b, d, shading="nearest", cmap="inferno", vmin=lo, vmax=hi)
            ax.plot(nu, band_energy_per_column(d, b), ".", color="cyan", ms=3)
            ax.set_title(f"{t} (prepare_real)"); ax.set_xlabel("ν (authors' calibration)"); ax.set_ylabel("bias (mV)")
        fig.savefig(a.plot, dpi=90); print("wrote", a.plot)


if __name__ == "__main__":
    main()
