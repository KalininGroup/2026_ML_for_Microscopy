"""B: Task 1 figures - cascade features of real STM data next to the whole IPT theory grid (log B-13).

    python scripts/b_task1_figures.py --out figures/b_task1

Theory = all 86 IPT cascades, rendered undistorted (from_theory's render) and put through the
SAME prepare_real step as the experiments, so both sides are measured identically (B-11).
Experiment ν = each panel's own gate_to_filling calibration (authors' nominal axis).

Writes:
  features_vs_theory.png  three rows (resets, pinned windows, branch energies) against ν:
                          grey = every IPT cascade, colour = each experiment
  maps.png                prepared experiment maps with detected resets / windows overlaid
  task1_numbers.txt       the plotted numbers, so the writeup can quote them
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cascade_hunters as ch
from cascade_hunters.forward import make_pseudo, nuisance_off, Grid
from cascade_hunters.io import gate_to_nu
from ch_team.simulate import GRID, MAX_NU_GAP
from ch_team.interfaces import AxisFit
from ch_team.features import features, prepare_real, band_energy_per_column

PANELS = [("wong2020", "fig1c_low_res"), ("oh2021", "fig1c"), ("choi2021natphys", "fig4a")]
COLOURS = ["tab:blue", "tab:orange", "tab:green"]


def experiment(ds, panel):
    x = ch.load_experiment(ds, panel)
    return prepare_real(x["didv"], x["bias"], gate_to_nu(x["gate"], x["panel_meta"]))


def theory(name):
    pe = make_pseudo(ch.load_theory(name), nuisance_off(), Grid.like(GRID),
                     np.random.default_rng(0), max_nu_gap=MAX_NU_GAP, noise=False)
    return prepare_real(pe["didv"], pe["bias"], AxisFit().nu(pe["gate"]))


def collect(f):
    r, w, br = f.parts["resets"], f.parts["pinned_windows"], f.parts["branch_energies"]
    return dict(reset_nu=[z["nu"] for z in r],
                win=[(z["start_nu"], z["end_nu"]) for z in w],
                top=[(z["onset_nu"], z["top_mV"]) for z in r],
                bottom=[(z["fade_nu"], z["bottom_mV"]) for z in r])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/b_task1")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    th = [collect(features(*theory(r["name"]))) for r in ch.theory_index()]
    ex = {f"{ds}/{p}": (experiment(ds, p),) for ds, p in PANELS}
    ex = {k: (v[0], collect(features(*v[0]))) for k, v in ex.items()}

    fig, axs = plt.subplots(3, 1, figsize=(11, 10), sharex=True, constrained_layout=True)
    # row 1: reset positions
    allr = np.concatenate([t["reset_nu"] for t in th])
    axs[0].hist(allr, bins=np.arange(-4, 4.01, 0.1), color="0.75", label=f"IPT, all {len(th)} cascades")
    for (k, (_, e)), c in zip(ex.items(), COLOURS):
        for x in e["reset_nu"]:
            axs[0].axvline(x, color=c, lw=2)
        axs[0].plot([], [], color=c, lw=2, label=k)
    axs[0].set_ylabel("resets\n(IPT count)"); axs[0].legend(fontsize=8, loc="upper left")
    # row 2: pinned windows as horizontal bars
    for i, t in enumerate(th):
        for s, e_ in t["win"]:
            axs[1].plot([s, e_], [i, i], color="0.75", lw=1)
    for j, ((k, (_, e)), c) in enumerate(zip(ex.items(), COLOURS)):
        for s, e_ in e["win"]:
            axs[1].plot([s, e_], [len(th) + 5 + 6 * j] * 2, color=c, lw=4)
    axs[1].set_ylabel("pinned windows\n(grey: one row per\nIPT cascade)"); axs[1].set_yticks([])
    # row 3: branch energies (top = new branch at onset, bottom = old branch at fade)
    for t in th:
        for pts, m in ((t["top"], "^"), (t["bottom"], "v")):
            if pts:
                p = np.array(pts); axs[2].plot(p[:, 0], p[:, 1], m, color="0.75", ms=3)
    for (k, (_, e)), c in zip(ex.items(), COLOURS):
        for pts, m in ((e["top"], "^"), (e["bottom"], "v")):
            if pts:
                p = np.array(pts); axs[2].plot(p[:, 0], p[:, 1], m, color=c, ms=8, mec="k")
    axs[2].axhline(0, color="k", lw=0.5)
    axs[2].set_ylabel("branch energy (mV)\n▲ top  ▼ bottom"); axs[2].set_xlabel("filling ν")
    for ax in axs:
        for n in range(-4, 5):
            ax.axvline(n, color="k", lw=0.3, ls=":")
    fig.suptitle("Task 1: cascade features, real STM (colour) vs IPT theory grid (grey); identical extraction")
    fig.savefig(out / "features_vs_theory.png", dpi=110)

    fig, axs = plt.subplots(1, len(ex), figsize=(6 * len(ex), 5), constrained_layout=True)
    for ax, ((k, ((d, b, nu), e)), c) in zip(axs, zip(ex.items(), COLOURS)):
        lo, hi = np.percentile(d, [2, 99.5])
        ax.pcolormesh(nu, b, d, shading="nearest", cmap="inferno", vmin=lo, vmax=hi)
        ax.plot(nu, band_energy_per_column(d, b), ".", color="cyan", ms=2)
        for s, e_ in e["win"]:
            ax.axvspan(s, e_, color="lime", alpha=0.15)
        for x in e["reset_nu"]:
            ax.axvline(x, color="deepskyblue", lw=1.5)
        ax.set_title(f"{k} (prepare_real)"); ax.set_xlabel("ν"); ax.set_ylabel("bias (mV)")
    fig.savefig(out / "maps.png", dpi=90)

    with open(out / "task1_numbers.txt", "w") as fh:
        fh.write("IPT reset positions (nu): percentiles 5/50/95 per cluster in RESET_CENTRES order\n")
        from ch_team.features import RESET_CENTRES, _RESET_EDGES
        for k in range(len(RESET_CENTRES)):
            v = allr[(allr >= _RESET_EDGES[k]) & (allr < _RESET_EDGES[k + 1])]
            fh.write(f"  cluster {RESET_CENTRES[k]:+.1f}: n={len(v)}  " +
                     (f"{np.percentile(v, 5):+.2f} / {np.percentile(v, 50):+.2f} / {np.percentile(v, 95):+.2f}\n" if len(v) else "-\n"))
        allw = np.array([e_ - s for t in th for s, e_ in t["win"]])
        fh.write(f"IPT pinned-window widths (nu): median {np.median(allw):.2f}, 5-95% {np.percentile(allw, 5):.2f}-{np.percentile(allw, 95):.2f}, n={len(allw)}\n")
        for k, (_, e) in ex.items():
            w = np.array([e_ - s for s, e_ in e["win"]])
            fh.write(f"{k}: resets {np.round(e['reset_nu'], 2).tolist()}; windows {[tuple(np.round(x, 2)) for x in e['win']]}; "
                     f"median width {np.median(w) if len(w) else float('nan'):.2f}\n")
    print("wrote", out / "features_vs_theory.png", out / "maps.png", out / "task1_numbers.txt")


if __name__ == "__main__":
    main()
