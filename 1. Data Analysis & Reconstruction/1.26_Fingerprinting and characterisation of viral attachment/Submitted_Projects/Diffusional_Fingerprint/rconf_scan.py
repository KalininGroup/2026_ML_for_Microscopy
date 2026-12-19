"""The confined-state confinement radius, across windows, days and cell lines.

Post-hoc analysis. `Rconf_med_confined` was NOT part of the 15-descriptor panel
screened in main.py / window_scan.py; it was examined after the fact, once the
experimentalist confirmed the membranes are flat and the imaging apical, which
removes projection geometry as a source of apparent confinement. It is reported
separately for that reason and must not be folded into the 0-of-45 scoreboard.

    python rconf_scan.py

Writes out/rconf_confined_scan.csv, out/rconf_confined_contrast.csv and
out/fig9_confinement_length.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                        # noqa: E402
import pandas as pd                       # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze                            # noqa: E402
import figures                            # noqa: E402

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

F = "Rconf_med_confined"
WINDOWS = [15, 20, 30, 40, 60, 80, 100, 150]
CALU = "Calu-3"


def run():
    rows, contrasts = [], []
    for W in WINDOWS:
        m, tr = analyze.track_table(W)
        w = analyze.well_table(m, tr)
        w["cell"] = np.where(w.well_id.str.startswith("LLC"), "LLC", CALU)
        for (cell, day), g in w.groupby(["cell", "replicate"]):
            rows.append(dict(window=W, cell=cell, day=day, n_wells=len(g),
                             mean_um=g[F].mean(), sd_um=g[F].std(ddof=1),
                             min_um=g[F].min(), max_um=g[F].max()))
        cal = w[w.cell == CALU]
        c = analyze.paired_contrast(cal, [F], f"{CALU} / Omicron BA.1",
                                    f"{CALU} / Wuhan", by=("experiment",))
        if len(c):
            r = c.iloc[0]
            contrasts.append(dict(window=W, mean_diff_um=r.mean_diff,
                                  same_sign=r.same_sign,
                                  well_noise_sd=r.well_noise_sd,
                                  diff_over_noise=r.diff_over_noise,
                                  per_day=r.per_day))
    scan = pd.DataFrame(rows)
    con = pd.DataFrame(contrasts)
    scan.to_csv(OUT / "rconf_confined_scan.csv", index=False)
    con.to_csv(OUT / "rconf_confined_contrast.csv", index=False)
    return scan, con


def day_ratio(scan: pd.DataFrame) -> pd.DataFrame:
    """Calu-3 day-to-day difference measured in within-day well spreads."""
    out = []
    for W, g in scan[scan.cell == CALU].groupby("window"):
        if len(g) == 2:
            diff = abs(g.mean_um.iloc[0] - g.mean_um.iloc[1])
            noise = g.sd_um.mean()
            out.append(dict(window=W, day_diff_um=diff, within_day_sd=noise,
                            ratio=diff / noise))
    return pd.DataFrame(out)


def figure(scan: pd.DataFrame, con: pd.DataFrame, ratio: pd.DataFrame):
    S = figures.SLOT
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.5))

    ax = axes[0]
    for i, (key, g) in enumerate(scan.groupby(["cell", "day"])):
        g = g.sort_values("window")
        lbl = f"{key[0]} {key[1]}"
        ax.plot(g.window, g.mean_um, "-o", ms=3.5, color=S[i], label=lbl)
        ax.fill_between(g.window, g.mean_um - g.sd_um, g.mean_um + g.sd_um,
                        color=S[i], alpha=.13, lw=0)
    ax.set_xscale("log")
    ax.set_xticks(WINDOWS)
    ax.set_xticklabels([str(w) for w in WINDOWS])
    ax.set_xlabel("analysis window W (localisations)")
    ax.set_ylabel("confined-state R$_{conf}$ (µm)")
    ax.set_title("A  One length, three experiments", loc="left", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")

    ax = axes[1]
    ax.plot(ratio.window, ratio.ratio, "-o", ms=4, color=S[0])
    ax.axhline(1, color=figures.INK2, lw=.9, ls="--")
    ax.text(ratio.window.iloc[-1], 1.03, "within-day well spread", ha="right",
            va="bottom", fontsize=7.5, color=figures.INK2)
    ax.set_xscale("log")
    ax.set_xticks(WINDOWS)
    ax.set_xticklabels([str(w) for w in WINDOWS])
    ax.set_ylim(0, 2.1)
    ax.set_xlabel("analysis window W")
    ax.set_ylabel("Calu-3 day effect (well SD)")
    ax.set_title("B  The day effect stays below 1", loc="left", fontsize=10)

    ax = axes[2]
    ax.plot(con.window, con.diff_over_noise, "-o", ms=4, color=S[1])
    ax.axhline(1, color=figures.INK2, lw=.9, ls="--")
    ax.set_xscale("log")
    ax.set_xticks(WINDOWS)
    ax.set_xticklabels([str(w) for w in WINDOWS])
    ax.set_ylim(0, 2.1)
    ax.set_xlabel("analysis window W")
    ax.set_ylabel("|Omicron − Wuhan| (well SD)")
    ax.set_title("C  …and so does the virus difference", loc="left", fontsize=10)

    for a in axes:
        a.grid(axis="y", color=figures.GRID, lw=.6)
        a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig9_confinement_length.png", dpi=200,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    scan, con = run()
    ratio = day_ratio(scan)
    ratio.to_csv(OUT / "rconf_day_ratio.csv", index=False)
    figure(scan, con, ratio)

    print("confined-state R_conf (µm), mean over wells")
    print(scan.pivot_table(index="window", columns=["cell", "day"],
                           values="mean_um").round(3).to_string())
    print("\nCalu-3 day effect in within-day well spreads")
    print(ratio.round(3).to_string(index=False))
    print("\nOmicron vs Wuhan in this descriptor")
    print(con[["window", "mean_diff_um", "same_sign",
               "diff_over_noise"]].round(3).to_string(index=False))
    print(f"\nmax day ratio {ratio.ratio.max():.2f}  "
          f"max virus contrast {con.diff_over_noise.max():.2f} well SD")


if __name__ == "__main__":
    main()
