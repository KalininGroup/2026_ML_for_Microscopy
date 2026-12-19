"""Four-panel overview figure for the README and the 2-page summary."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmtwin import plotstyle as ps  # noqa: E402

RES = ROOT / "results"; FIG = ROOT / "figures"
ps.apply()


def main():
    val = json.load(open(RES / "02_validation.json"))["validation"]
    cf = json.load(open(RES / "03_correct_forecast.json"))
    fig, axs = plt.subplots(1, 4, figsize=(12, 2.9))

    # (a) held-out drift prediction error
    ax = axs[0]
    progs = list(val)
    w = 0.26
    for a in range(3):
        ax.bar(np.arange(len(progs)) + (a - 1) * w, [val[k]["twin_sensor"]["rmse_nm"][a] for k in progs], w * 0.92,
               color=ps.AXIS_COLORS["xyz"[a]], label="XYZ"[a])
    ax.set_xticks(range(len(progs))); ax.set_xticklabels([f"prog. {k}" for k in progs])
    ax.set_ylabel("RMSE vs true drift (nm)"); ax.legend(ncol=3, fontsize=7)
    ax.set_title("(a) held-out drift prediction\n(drift spans 300–1500 nm)", fontsize=9)

    # (b) within-frame distortion during heating
    ax = axs[1]
    meths = ["none", "classical", "twin"]
    cols = [ps.NEUTRAL, ps.SERIES[1], ps.SERIES[0]]
    for i, m in enumerate(meths):
        ax.bar(np.arange(3) + (i - 1) * w, [cf["correction_by_phase"][k]["heating"][f"{m}_shape_nm"] for k in "BCD"],
               w * 0.92, color=cols[i], label=m)
    ax.set_yscale("log"); ax.set_xticks(range(3)); ax.set_xticklabels(["B 1.5 K/min", "C 4 K/min", "D 10 K/min"], fontsize=7.5)
    ax.set_ylabel("in-frame lateral distortion (nm)"); ax.legend(fontsize=7)
    ax.set_title("(b) image correction during ramps", fontsize=9)

    # (c) absolute position error
    ax = axs[2]
    meths = ["classical", "twin", "twin+KF", "twin+markers"]
    cols = [ps.SERIES[1], ps.SERIES[0], ps.SERIES[2], ps.SERIES[6]]
    w2 = 0.2
    for i, m in enumerate(meths):
        ax.bar(np.arange(3) + (i - 1.5) * w2, [cf["correction_by_phase"][k]["all"][f"{m}_abs_lat_nm"] for k in "BCD"],
               w2 * 0.92, color=cols[i], label=m)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"prog. {k}" for k in "BCD"])
    ax.set_ylabel("absolute lateral error (nm)"); ax.legend(fontsize=6.5)
    ax.set_title("(c) where is the feature? (all frames)", fontsize=9)

    # (d) forecast
    ax = axs[3]
    hs = list(next(iter(cf["forecast"].values())).keys())
    fcol = {"persistence": ps.NEUTRAL, "linear": ps.SERIES[1], "twin-programme": ps.SERIES[3], "twin-hybrid": ps.SERIES[0]}
    for m, c in fcol.items():
        v = [np.mean([np.hypot(*cf["forecast"][k][h][m][:2]) for k in cf["forecast"]]) for h in hs]
        ax.plot(np.array(hs, float) / 60, v, "o-", color=c, label=m)
    ax.set_yscale("log"); ax.set_xlabel("horizon (min)"); ax.set_ylabel("lateral forecast RMSE (nm)")
    ax.legend(fontsize=6.5); ax.set_title("(d) forecasting the drift change", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "fig00_overview.png"); plt.close(fig)


if __name__ == "__main__":
    main()
