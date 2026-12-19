"""Overview figure for the submission (reports/overview/overview.png).

Uses the latest drift+noise pipeline run for the maps, one test column with the
data-only 95 % band, and numbers from the committed report CSVs.
"""
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from active_eval import split, grid
from confidence import robust_band
from drift_study import corrected_rows
from full_reference import build
from layered import targets
from run_experiment import ROOT

OUT = ROOT / "reports" / "overview"


def latest_run(drift=0.01):
    for d in sorted(glob.glob(str(ROOT / "results" / "pipeline-*")))[::-1]:
        cfg = json.load(open(d + "/metrics.json"))["config"]
        if cfg["drift"] == drift and cfg["budget"] == 25.6:
            return d
    raise FileNotFoundError("run pipeline.py --drift 0.01 --noise 0.01 first")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache, native, params = build()
    y, x, z = native
    run = latest_run()
    f = np.load(run + "/fields.npz")
    zz, U, apex, cur = f["z"], f["U"], f["apex"], f["current"]
    rows = f["rows"]

    ids = np.arange(2, 200, 5)
    ij = grid([ids, ids])[split(ids)[2].ravel()]
    pick = ij[[np.argmin(np.hypot(*(ij - [100, 100]).T)), np.argmin(np.hypot(*(ij - [30, 160]).T))]]
    q = np.column_stack([y[pick[:, 0]], x[pick[:, 1]]])
    u, hc, _ = robust_band(rows, q, native, params)
    _, us = targets(cache, native, params, pick)

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(11, 6.2), layout="constrained")
    gs = fig.add_gridspec(2, 4)
    ext = (0, 19.9, 19.9, 0)

    ax = fig.add_subplot(gs[0, 0])
    names = ["classic\n25.6 s", "ours\n12.8 s", "ours\n25.6 s", "ours\n+drift\n+noise"]
    vals = [2.872, 0.849, 0.576, 0.756]
    bars = ax.bar(names, vals, color=["#999999", "#5b9bd5", "#1f5f99", "#c0504d"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center")
    ax.set(ylim=(0, 3.3), ylabel="potential RMSE (meV)", title="(a) accuracy vs time budget")

    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(np.log(np.abs(cur) + 1e-6), extent=ext, cmap="magma")
    ax.set(title="(b) current prescan (0.4 s)", xlabel="x (Å)", ylabel="y (Å)")
    fig.colorbar(im, ax=ax, shrink=.8)

    ax = fig.add_subplot(gs[0, 2])
    im = ax.imshow(U[..., 0], extent=ext, cmap="viridis")
    ax.set(title="(c) U at z = 0 (meV)", xlabel="x (Å)")
    fig.colorbar(im, ax=ax, shrink=.8)

    ax = fig.add_subplot(gs[0, 3])
    a0 = apex[..., 0]
    im = ax.imshow(a0, extent=ext, cmap="RdBu_r", vmin=-abs(a0).max(), vmax=abs(a0).max())
    ax.set(title="(d) tip-apex part (meV)", xlabel="x (Å)")
    fig.colorbar(im, ax=ax, shrink=.8)

    ax = fig.add_subplot(gs[1, :2])
    for i, (c, lab) in enumerate((("#1f5f99", "over molecule centre"), ("#c0504d", "over substrate"))):
        ax.fill_between(z, -hc[i], hc[i], color=c, alpha=.18, lw=0)
        ax.plot(z, u[i] - us[i], color=c, label=f"error vs reference, {lab}")
    ax.fill_between([], [], [], color="gray", alpha=.3, label="data-only 95 % band (no truth used)")
    ax.axhline(0, color="k", lw=.6)
    ax.set(xlim=(0, 30), xlabel="z (Å)", ylabel="U error (meV)",
           title="(e) error inside the data-only 95 % band")
    ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[1, 2])
    lab = ["0.01 Å/s", "0.03 Å/s"]
    xs = np.arange(2)
    ax.bar(xs - .2, [4.790, 13.935], .4, color="#999999", label="uncorrected")
    ax.bar(xs + .2, [0.494, 0.551], .4, color="#1f5f99", label="current gauge")
    ax.axhline(0.515, color="k", ls=":", lw=1, label="no drift")
    ax.set(xticks=xs, xticklabels=lab, ylabel="potential RMSE (meV)", title="(f) Z-drift: current as gauge")
    ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[1, 3])
    lab = ["SJ", "+tail", "+forward\niter."]
    v = [10.82, 4.42, 0.0003]
    ax.bar(lab, v, color=["#999999", "#5b9bd5", "#1f5f99"])
    for i, val in enumerate(v):
        ax.text(i, val + 0.2, f"{val:g}", ha="center", fontsize=8)
    ax.set(ylabel="error vs analytic truth (meV)", title="(g) inversion fix (synthetic)")

    fig.savefig(OUT / "overview.png", dpi=200)
    print("coverage of the two shown curves:",
          [bool(np.all(np.abs(u[i] - us[i]) <= hc[i])) for i in range(2)])


if __name__ == "__main__":
    main()
