"""Figures. Every number comes from a CSV in results/.

Palette: the dataviz reference categorical slots, validated with
scripts/validate_palette.js (6 slots, light surface: no FAIL; tritan CVD 5.6 on
one adjacent pair and a contrast WARN, both answered with distinct markers and
direct labels). Image panels use single-hue sequential ramps.
"""
import os
import sys
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
IMG = os.path.join(ROOT, "data", "Images")

SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARK = ["o", "s", "^", "D", "v", "P"]
TEXT1, TEXT2 = "#191919", "#666666"
METHOD_ORDER = ["kalman_gated3_bih", "kalman", "prev_affine", "gp_rows",
                "biharmonic", "row_interp"]
NICE = {"kalman_gated3_bih": "three-route gated filter (ours)",
        "kalman": "filter, no gate",
        "prev_affine": "previous frame, affine matched",
        "gp_rows": "GP over scan lines (tuned)",
        "biharmonic": "biharmonic inpainting",
        "row_interp": "linear interpolation over rows",
        "kalman_gated": "two-route gate, fast spatial arm",
        "kalman_gated_bih": "two-route gate",
        "spatial_fill": "spatial fill, no time"}
MASK_NICE = {"lines_regular": "skipped lines", "lines_random": "random lines",
             "pixels": "dropped pixels", "holes": "small holes",
             "region": "one large region", "earlystop": "scan stopped early"}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT1,
    "text.color": TEXT1, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
})


def read(name):
    with open(os.path.join(RES, name)) as fh:
        return list(csv.DictReader(fh))


def agg(rows, keyf, valf):
    d = {}
    for r in rows:
        try:
            v = valf(r)
        except (TypeError, ValueError):
            continue
        if v is None or not np.isfinite(v):
            continue
        d.setdefault(keyf(r), []).append(v)
    return d


# -------------------------------------------------------------- figure 1
def fig_panels():
    """Qualitative panel on a held-out frame: truth, mask, reconstruction,
    error, uncertainty."""
    seqs = C.index_sequences(IMG)
    trips = C.triplets(seqs, C.HELD_SESSIONS)
    day, p0, p1, p2 = trips[len(trips) // 2]
    f0, f1, f2 = C.load_frame(p0), C.load_frame(p1), C.load_frame(p2)
    miss = C.make_mask(f2.shape, "lines_regular", 0.75, np.random.default_rng(3))
    rec, info = C.recon_kalman_gated3(f2, miss, f1, prev2=f0,
                                      spatial=C.recon_biharmonic)
    model = json.load(open(os.path.join(RES, "sigma_model.json")))
    sig = C.sigma_predict(C.sigma_features(miss, f1, f0, f2), model["coef"])
    q90 = float(model["conformal_q"]["0.9"])
    err = np.abs(f2 - rec)

    fig, axg = plt.subplots(2, 3, figsize=(8.6, 5.6))
    ax = [axg[0, 0], axg[0, 1], axg[0, 2], axg[1, 0], axg[1, 1]]
    axg[1, 2].axis("off")
    shown = f2.copy()
    shown[miss] = np.nan
    vmax_e = float(np.nanpercentile(
        np.concatenate([err[miss], (q90 * sig)[miss]]), 99))
    panels = [
        (f2, "Greys_r", "truth (held-out frame)"),
        (shown, "Greys_r", "measured: 1 line in 4"),
        (rec, "Greys_r", "reconstruction"),
        (err, "Reds", "error where unmeasured"),
        (q90 * sig, "Reds", "90 % interval half-width"),
    ]
    ims = []
    for a, (dat, cm, title) in zip(ax, panels):
        kw = dict(cmap=cm, interpolation="nearest")
        kw.update(vmin=0, vmax=vmax_e) if cm == "Reds" else kw.update(vmin=0, vmax=1)
        ims.append(a.imshow(dat, **kw))
        a.set_title(title, fontsize=9.5, color=TEXT1, pad=4)
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        for sp in a.spines.values():
            sp.set_edgecolor("#dddddd")
    for a, im, lab in ((ax[2], ims[2], "height, per-frame units"),
                       (ax[4], ims[4], "error and interval, same scale")):
        cb = fig.colorbar(im, ax=a, orientation="horizontal", location="bottom",
                          fraction=0.06, pad=0.05, aspect=26)
        cb.ax.tick_params(labelsize=7, colors=TEXT2)
        cb.outline.set_visible(False)
        cb.set_label(lab, fontsize=7.5, color=TEXT2, labelpad=2)
    ax[1].text(0.5, -0.06, "white = not scanned", transform=ax[1].transAxes,
               ha="center", fontsize=8, color=TEXT2)
    axg[1, 2].text(0.02, 0.86,
                   "Gate chosen on this frame\n"
                   "  %.2f filter\n  %.2f prior\n  %.2f spatial\n\n"
                   "The interval is widest\nwhere the cell is moving.\n\n"
                   "3 lines in 4 were never\nscanned; the error panel\n"
                   "shows only those pixels."
                   % (info["w_kalman"], info["w_prior"], info["w_spatial"]),
                   transform=axg[1, 2].transAxes, ha="left", va="top",
                   fontsize=8.5, color=TEXT2, linespacing=1.45)
    fig.text(0.5, 0.018,
             "Data: Ayar et al., SICM images dataset, Zenodo 24306933, "
             "CC BY-SA 4.0", ha="center", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0.005, 0.045, 0.995, 1), w_pad=0.9, h_pad=1.0)
    fig.savefig(os.path.join(FIG, "fig1_panels.png"), dpi=170)
    plt.close(fig)
    return dict(session=day, w=info["w_kalman"], q90=q90)


# -------------------------------------------------------------- figure 2
def fig_methods():
    rows = [r for r in read("bench_held.csv")]
    masks = C.MASK_TYPES
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.0), sharex=True)
    present = [m for m in METHOD_ORDER
               if any(r["method"] == m for r in rows)]
    for k, (a, mk) in enumerate(zip(axes.ravel(), masks)):
        sub = [r for r in rows if r["mask"] == mk]
        for i, meth in enumerate(present):
            d = agg([r for r in sub if r["method"] == meth],
                    lambda r: float(r["frac"]), lambda r: float(r["nrmse"]))
            if not d:
                continue
            xs = sorted(d)
            ys = [float(np.mean(d[x])) for x in xs]
            a.plot(xs, ys, color=SLOT[i % 6], marker=MARK[i % 6], ms=5,
                   label=NICE[meth], zorder=3 if meth == "kalman_gated" else 2,
                   lw=2.4 if meth == "kalman_gated" else 1.6)
        a.set_title(MASK_NICE[mk], fontsize=9.5)
        a.set_yscale("log")
        if k % 3 == 0:
            a.set_ylabel("error on missing pixels\n(RMSE / frame SD)")
        if k >= 3:
            a.set_xlabel("fraction of pixels not scanned")
        a.set_xticks([0.25, 0.50, 0.75])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.015))
    ntr = len({(r["session"], r["triplet"]) for r in rows})
    nseed = len({r.get("mask_seed", "0") for r in rows})
    fig.suptitle(f"Held-out sessions 2020-06-16 and 06-17: {ntr} frame triplets "
                 f"x {nseed} mask draws; lower is better",
                 fontsize=10, color=TEXT1)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(os.path.join(FIG, "fig2_methods.png"), dpi=170)
    plt.close(fig)


# -------------------------------------------------------------- figure 3
def fig_calibration():
    """Do the intervals hold, and do they hold where the cell moved?"""
    rows = read("calib2_held.csv")
    levels = [50, 80, 90, 95]
    schemes = [("marginal", "one quantile for every pixel"),
               ("motion_conditional", "a quantile per predicted-motion bin")]
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 4.3), sharey=True)
    for j, (a, stratum, lab) in enumerate(
            [(ax[0], "all", "all unscanned pixels"),
             (ax[1], "predicted_high_motion",
              "where motion was predicted high\n(known before measuring)"),
             (ax[2], "moved", "where the cell actually moved\n(known only afterwards)")]):
        a.plot([45, 100], [45, 100], color="#bbbbbb", lw=1.4, ls="--", zorder=1)
        for i, (sc, scname) in enumerate(schemes):
            sub = [r for r in rows if r["stratum"] == stratum and r["scheme"] == sc]
            if not sub:
                continue
            ys = [100 * np.mean([float(r[f"cov{lv}"]) for r in sub]) for lv in levels]
            a.plot(levels, ys, color=SLOT[i], marker=MARK[i], ms=6, lw=2.2,
                   label=scname)
            for lv, y in zip(levels, ys):
                a.annotate(f"{y:.0f}", (lv, y), textcoords="offset points",
                           xytext=(0, 8 if i == 0 else -14), ha="center",
                           fontsize=7.5, color=SLOT[i])
        npx = sum(int(r["n"]) for r in rows
                  if r["stratum"] == stratum and r["scheme"] == "marginal")
        a.set_xlabel("interval asked for (%)")
        a.set_title(f"{lab}\nn = {npx:,} pixels", fontsize=9.0)
        a.set_xticks(levels)
        a.set_xlim(45, 100)
        a.set_ylim(20, 103)
        a.grid(True)
    ax[0].set_ylabel("pixels actually inside the interval (%)")
    ax[0].text(68, 24, "dashed line: perfect", color=TEXT2, fontsize=8)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Conformal intervals: bins and quantiles fixed on development "
                 "sessions, measured on held-out", fontsize=10)
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    fig.savefig(os.path.join(FIG, "fig3_calibration.png"), dpi=170)
    plt.close(fig)


# -------------------------------------------------------------- figure 4
def fig_scanpred():
    rows = read("scanpred_held.csv")
    order = ["regular", "sigma_density_g0.5", "hybrid", "motion_topk", "random",
             "oracle_hybrid"]
    nice = {"regular": "evenly spaced lines",
            "sigma_density_g0.5": "uncertainty-weighted spacing",
            "hybrid": "even skeleton + guided extras",
            "greedy_gap": "greedy coverage, motion weighted",
            "motion_topk": "most-changed lines only", "random": "random lines",
            "oracle_hybrid": "same pattern, oracle guidance"}
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for i, st in enumerate(order):
        d = agg([r for r in rows if r["strategy"] == st],
                lambda r: float(r["budget"]), lambda r: float(r["nrmse"]))
        if not d:
            continue
        xs = sorted(d)
        ys = [float(np.mean(d[x])) for x in xs]
        if st not in nice:
            continue
        ls = "--" if st == "oracle_hybrid" else "-"
        ax[0].plot([100 * x for x in xs], ys, color=SLOT[i % 6], marker=MARK[i % 6],
                   ms=5, ls=ls, label=nice[st],
                   lw=2.4 if st == "regular" else 1.7)
    ax[0].set_xlabel("lines actually scanned (% of 200)")
    ax[0].set_ylabel("error on unscanned pixels\n(RMSE / frame SD)")
    ax[0].set_title("Error against the number of lines scanned", fontsize=9.5)
    ax[0].set_yscale("log")

    # relative to evenly spaced lines, per budget
    base = agg([r for r in rows if r["strategy"] == "regular"],
               lambda r: float(r["budget"]), lambda r: float(r["nrmse"]))
    budgets = sorted(base)
    width = 0.13
    for i, st in enumerate(order):
        if st == "regular":
            continue
        d = agg([r for r in rows if r["strategy"] == st],
                lambda r: float(r["budget"]), lambda r: float(r["nrmse"]))
        vals = [100 * (np.mean(d[b]) / np.mean(base[b]) - 1) for b in budgets]
        xs = np.arange(len(budgets)) + (i - 2.5) * width
        ax[1].bar(xs, vals, width=width * 0.9, color=SLOT[i % 6], label=nice[st],
                  edgecolor="white", linewidth=0.8)
    ax[1].axhline(0, color=TEXT2, lw=1.2)
    ax[1].set_xticks(np.arange(len(budgets)))
    ax[1].set_xticklabels([f"{int(100 * b)} %" for b in budgets])
    ax[1].set_xlabel("lines scanned")
    ax[1].set_ylabel("error vs evenly spaced lines (%)\nnegative is better")
    ax[1].set_title("Where the line pattern lands vs even spacing", fontsize=9.5)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    ntr = len({(r["session"], r["triplet"]) for r in rows})
    fig.suptitle("Lines for frame t chosen from frames t-1 and t-2 only, except "
                 f"the oracle, which sees frame t; held-out, {ntr} triplets",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.14, 1, 0.95))
    fig.savefig(os.path.join(FIG, "fig4_scanpred.png"), dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    which = sys.argv[1:] or ["1", "2", "3", "4"]
    if "1" in which:
        print("fig1", fig_panels())
    if "2" in which:
        fig_methods(); print("fig2 ok")
    if "3" in which:
        fig_calibration(); print("fig3 ok")
    if "4" in which:
        fig_scanpred(); print("fig4 ok")
