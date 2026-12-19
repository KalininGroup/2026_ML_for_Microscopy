"""B: look at one cascade three ways (clean theory / easy / hard) and a labelled zoom.

    python scripts/b_first_look.py --out /tmp/ch_plots
Labels on the zoom are placed by eye for this cascade only; they are illustration, not detection.
"""
import argparse
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cascade_hunters as ch
from cascade_hunters.forward import make_pseudo, nuisance_off, Grid
from ch_team.simulate import draw, GRID, MAX_NU_GAP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cascade", default="th1.00_w0.7_xi10_eps10")
    ap.add_argument("--seed", type=int, default=7001)
    ap.add_argument("--out", default="/tmp/ch_plots")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    clean = make_pseudo(ch.load_theory(a.cascade), nuisance_off(), Grid.like(GRID),
                        np.random.default_rng(a.seed), max_nu_gap=MAX_NU_GAP, noise=False)
    easy = draw(1, "easy", "noisy-tip", seed=a.seed + 1, cascades=[a.cascade])[0]
    hard = draw(1, "hard", "miscalibrated", seed=a.seed + 2, cascades=[a.cascade])[0]

    panels = [("1. Clean theory (no noise, true axes)", clean, clean["truth"]["nu_true"], "filling ν (true)"),
              ("2. Easy fake experiment", easy.pe, easy.pe["gate"], "gate voltage (V)"),
              ("3. Hard fake experiment (noise + bent axes)", hard.pe, hard.pe["gate"], "gate voltage (V)")]
    fig, axs = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)
    for ax, (title, pe, x, xl) in zip(axs, panels):
        d, b = np.asarray(pe["didv"]), np.asarray(pe["bias"])
        lo, hi = np.percentile(d, [2, 99.5])
        ax.pcolormesh(np.asarray(x), b, d, shading="nearest", cmap="inferno", vmin=lo, vmax=hi)
        ax.axhline(0, color="cyan", lw=0.8, ls="--")
        ax.set_title(title); ax.set_xlabel(xl); ax.set_ylabel("bias (mV)")
    fig.suptitle(f"{a.cascade}, seeds {a.seed}/{a.seed + 1}/{a.seed + 2}")
    fig.savefig(out / "first_look.png", dpi=110)
    print("wrote", out / "first_look.png")


if __name__ == "__main__":
    main()
