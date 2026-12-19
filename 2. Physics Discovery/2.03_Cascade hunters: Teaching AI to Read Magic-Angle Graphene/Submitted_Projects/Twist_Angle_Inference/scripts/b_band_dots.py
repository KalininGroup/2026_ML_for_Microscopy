"""B: overlay band_energy_per_column on one pseudo-experiment and print (nu, energy) per column.

    python scripts/b_band_dots.py --level easy --profile noisy-tip --seed 7002 --out /tmp/ch_plots
Overlays each --method (default both). Uses the TRUE axes (it.axes), so this isolates the detector from A's axis-fit error.
"""
import argparse
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ch_team.simulate import draw
from ch_team.features import band_energy_per_column


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cascade", default="th1.00_w0.7_xi10_eps10")
    ap.add_argument("--level", default="easy")
    ap.add_argument("--profile", default="noisy-tip")
    ap.add_argument("--seed", type=int, default=7002)
    ap.add_argument("--method", default="argmax,track", help="comma-separated")
    ap.add_argument("--out", default="/tmp/ch_plots")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    it = draw(1, a.level, a.profile, seed=a.seed, cascades=[a.cascade])[0]
    d, b, nu = it.pe["didv"], it.pe["bias"], it.axes.nu(it.pe["gate"])
    methods = a.method.split(",")

    fig, ax = plt.subplots(figsize=(13, 6), constrained_layout=True)
    lo, hi = np.percentile(d, [2, 99.5])
    ax.pcolormesh(nu, b, d, shading="nearest", cmap="inferno", vmin=lo, vmax=hi)
    styles = {"argmax": dict(marker="o", color="cyan", ms=7, mfc="none"),
              "track": dict(marker="o", color="lime", ms=4)}
    cols = []
    for m in methods:
        e = band_energy_per_column(d, b, method=m); cols.append(e)
        ax.plot(nu, e, ls="none", label=f"band_energy_per_column, method={m}", **styles.get(m, {}))
    ax.axhline(0, color="white", lw=0.6, ls="--"); ax.set_ylim(-40, 40)
    ax.set_xlabel("filling ν (true axes)"); ax.set_ylabel("bias (mV)"); ax.legend(loc="lower left")
    ax.set_title(f"{a.cascade} · {a.level}/{a.profile} · seed {a.seed}")
    name = f"band_dots_{a.level}_{a.profile}_{a.seed}.png"
    fig.savefig(out / name, dpi=110)
    np.set_printoptions(precision=1, suppress=True, linewidth=110)
    print("columns: nu, " + ", ".join(methods)); print(np.c_[[nu] + cols].T)
    print("wrote", out / name)


if __name__ == "__main__":
    main()
