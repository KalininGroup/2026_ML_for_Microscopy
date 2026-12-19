"""Review figures (static PNG).  Image panels: grey for heights, one blue ramp shared by the
90 % half-width (1.645 std) and the absolute error, so the two can be compared by eye."""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"uniform": "#257de0", "interleaved": "#f47230", "random": "#00b894", "adaptive": "#6a4ce2",
          "uniform_ends": "#f2a600", "oracle": "#8c8c8c", "oracle_lag1": "#b5b5b5"}
MISSING = "#f47230"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 150})


def _img(ax, a, vmin, vmax, title=None, mask=None):
    cm = plt.get_cmap("gray").copy()
    cm.set_bad(MISSING)
    ax.imshow(np.ma.masked_array(a, mask) if mask is not None else a, cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8, loc="left", pad=3)


def example_panel(truth, mask, results, scores, suptitle, out, drange=None):
    """results: {method: (recon, std)}; scores: {method: organizer metric dict}."""
    names = list(results)
    vmin, vmax = float(truth.min()), float(truth.max())
    drange = drange or (vmax - vmin) or 1.0
    errs = {n: np.where(mask, np.abs(truth - results[n][0]), 0.0) / drange for n in names}
    emax = max(float(np.quantile(e[mask], 0.99)) for e in errs.values()) or 1.0
    rowh = 13.5 / 5 * 0.92 * truth.shape[0] / truth.shape[1] + 0.75          # image height at this width + two title lines
    fig, axs = plt.subplots(len(names), 5, figsize=(13.5, rowh * len(names) + 1.3), squeeze=False)
    for i, n in enumerate(names):
        rec, std = results[n]
        s = scores[n]
        _img(axs[i, 0], truth, vmin, vmax, "original" if i == 0 else None)
        _img(axs[i, 1], truth, vmin, vmax, f"observed (orange = missing, {mask.mean():.1%})" if i == 0 else None, mask)
        if i > 0:
            axs[i, 0].set_visible(False); axs[i, 1].set_visible(False)
        _img(axs[i, 2], rec, vmin, vmax, f"{n}: reconstruction\nPSNR {s['PSNR']:.2f} dB  SSIM {s['SSIM']:.3f}")
        im = axs[i, 3].imshow(np.where(mask, 1.645 * std, 0.0) / drange, cmap=SEQ, vmin=0, vmax=emax, interpolation="nearest")
        axs[i, 3].set_title(f"{n}: 90% half-width (1.645 std)\ncoverage {s['coverage_90']:.2f}  width {s['width_90']:.3f} of range", fontsize=8, loc="left", pad=3)
        axs[i, 4].imshow(errs[n], cmap=SEQ, vmin=0, vmax=emax, interpolation="nearest")
        axs[i, 4].set_title(f"{n}: |error|\nuncertainty-vs-error r {s['uncertainty_vs_error_Pearson']:.2f}", fontsize=8, loc="left", pad=3)
        for ax in (axs[i, 3], axs[i, 4]):
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(GRID)
    import textwrap
    fig.suptitle("\n".join(textwrap.wrap(suptitle, 150)), fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.93), h_pad=1.6)
    cax = fig.add_axes([0.62, 0.045, 0.36, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("half-width and |error|, shared scale, fraction of the frame's data range", fontsize=8)
    cb.outline.set_visible(False)
    fig.savefig(out)
    plt.close(fig)


def sequence_panel(frames, names, runs, scores, suptitle, out):
    """runs: {policy: list per frame of (rows, recon, std)}; scores: {policy: [metric dict per frame]}.
    Rows chosen for each frame are drawn as ticks in both margins of the original."""
    pols = list(runs)
    T = len(frames)
    emax = 0.0
    for p in pols:
        for t in range(T):
            rows, rec, _ = runs[p][t]
            dr = float(frames[t].max() - frames[t].min()) or 1.0
            m = np.ones(frames[t].shape[0], bool); m[rows] = False
            emax = max(emax, float(np.quantile(np.abs(frames[t] - rec)[m] / dr, 0.995)))
    fig, axs = plt.subplots(3 * len(pols), T, figsize=(2.75 * T, 2.0 * 3 * len(pols) + 0.8), squeeze=False)
    for pi, p in enumerate(pols):
        for t in range(T):
            X = frames[t]
            H, W = X.shape
            rows, rec, std = runs[p][t]
            dr = float(X.max() - X.min()) or 1.0
            a0, a1, a2 = axs[3 * pi, t], axs[3 * pi + 1, t], axs[3 * pi + 2, t]
            _img(a0, X, X.min(), X.max(), f"{names[t][:26]}\n{p}: {len(rows)}/{H} rows scanned")
            pad = W * 0.06
            a0.set_xlim(-pad, W - 1 + pad)
            col = SERIES.get(p, INK)
            for r in rows:
                a0.plot([-pad, -1], [r, r], color=col, lw=0.8, solid_capstyle="butt")
                a0.plot([W, W - 1 + pad], [r, r], color=col, lw=0.8, solid_capstyle="butt")
            _img(a1, rec, X.min(), X.max(), f"reconstruction  PSNR {scores[p][t]['PSNR']:.2f} dB")
            m = np.ones((H, W), bool); m[rows] = False
            im = a2.imshow(np.where(m, np.abs(X - rec), 0) / dr, cmap=SEQ, vmin=0, vmax=emax, interpolation="nearest")
            a2.set_title("|error| on unscanned rows", fontsize=8, loc="left", pad=3)
            a2.set_xticks([]); a2.set_yticks([])
            for sp in a2.spines.values():
                sp.set_color(GRID)
    fig.suptitle(suptitle, fontsize=9.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.965))
    cax = fig.add_axes([0.62, 0.02, 0.36, 0.008])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("|error|, shared scale, fraction of each frame's data range", fontsize=8)
    cb.outline.set_visible(False)
    fig.savefig(out)
    plt.close(fig)


RECON_ORDER = ("linear", "structured", "unet", "fusion", "prev")
RECON_LABEL = {"linear": "linear (fixed baseline)", "structured": "structured (edge-following)", "unet": "U-Net",
               "fusion": "fusion (linear + previous detail)", "prev": "previous-frame method"}
STYLE = {"adaptive_hedged": dict(color="#6a4ce2", ls=(0, (1, 1.5)), marker="o", mfc="white", mec="#6a4ce2", mew=1.4),
         "oracle": dict(color="#8c8c8c", ls=(0, (4, 3)), marker=None),
         "oracle_lag1": dict(color="#b5b5b5", ls=(0, (4, 3)), marker=None)}
LABEL = {"oracle": "oracle rows (not causal, ceiling)", "oracle_lag1": "oracle rows of the true previous frame",
         "adaptive_hedged": "adaptive, hedged"}


def _grid(n, ncols=3, w=4.3, h=3.7, sharey=True):
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows + 0.5), sharey=sharey, squeeze=False)
    for ax in axs.ravel()[n:]:
        ax.set_visible(False)
    return fig, axs.ravel()[:n], nrows


def cost_curves(df, out, title, policies=("uniform", "interleaved", "random", "adaptive", "adaptive_hedged"), ceiling=("oracle",),
                value="PSNR", ylabel="PSNR on unscanned pixels (dB)"):
    """Quality versus fraction of lines measured, one panel per reconstructor, shared y axis.
    df columns: recon, policy, fraction, <value> (already aggregated)."""
    recs = [r for r in RECON_ORDER if r in set(df.recon)]
    fig, axs, nrows = _grid(len(recs))
    fr = sorted(set(df.fraction))
    for k, (ax, r) in enumerate(zip(axs, recs)):
        d = df[df.recon == r]
        for p in list(ceiling) + list(policies):
            q = d[d.policy == p].sort_values("fraction")
            if q.empty:
                continue
            st = STYLE[p] if p in STYLE else dict(color=SERIES[p], ls="-", marker="o", mec="white", mew=1.0)
            ax.plot(q.fraction, q[value], lw=1.4 if p in ceiling else 2.0, ms=5.5, label=LABEL.get(p, p), zorder=2 if p in ceiling else 3, **st)
        ax.set_title(f"reconstructor: {RECON_LABEL.get(r, r)}", loc="left", fontsize=9.5)
        ax.set_xlabel("fraction of lines measured (all scans counted)")
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_xticks(fr)
        ax.set_xticklabels(["" if abs(f - 0.125) < 1e-9 else f"{f:g}" for f in fr], fontsize=7.5)
        ax.tick_params(labelleft=True)
        if k % 3 == 0:
            ax.set_ylabel(ylabel)
    hl = {}
    for ax in axs:
        for h, l in zip(*ax.get_legend_handles_labels()):
            hl.setdefault(l, h)
    fig.legend(hl.values(), hl.keys(), loc="lower center", ncol=min(len(hl), 4), frameon=False, fontsize=8.5)
    import textwrap
    fig.suptitle("\n".join(textwrap.wrap(title, 42 * min(3, len(recs)))), fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.11 / nrows + 0.02, 1, 0.95), h_pad=2.0)
    fig.savefig(out)
    plt.close(fig)


SEQ_COLS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]


def delta_by_sequence(df, out, title, ref_policies=("uniform", "uniform_ends", "interleaved", "random"), policy="adaptive"):
    """`policy` minus best fixed schedule (dB) per sequence and budget; one panel per reconstructor.
    df: per (sequence, recon, policy, fraction) mean PSNR."""
    recs = [r for r in RECON_ORDER if r in set(df.recon)]
    seqs = sorted(set(df.sequence))
    fig, axs, nrows = _grid(len(recs), h=3.5)
    for k, (ax, r) in enumerate(zip(axs, recs)):
        d = df[df.recon == r]
        piv = d.pivot_table(index=["sequence", "fraction"], columns="policy", values="PSNR")
        best = piv[[p for p in ref_policies if p in piv]].max(axis=1)
        delta = (piv[policy] - best).reset_index(name="delta")
        ax.axhline(0, color=INK2, lw=1.0)
        for i, s in enumerate(seqs):
            q = delta[delta.sequence == s].sort_values("fraction")
            ax.plot(q.fraction, q.delta, color=SEQ_COLS[i % len(SEQ_COLS)], lw=2.0, marker="o", ms=5.5, mec="white", mew=1.0, label=s)
        ax.set_title(f"reconstructor: {RECON_LABEL.get(r, r)}", loc="left", fontsize=9.5)
        ax.set_xlabel("fraction of lines measured")
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.tick_params(labelleft=True)
        if k % 3 == 0:
            ax.set_ylabel(f"{LABEL.get(policy, policy)} minus best fixed (dB)\nabove 0: adaptive wins")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(len(l), 5), frameon=False, fontsize=8.5)
    import textwrap
    fig.suptitle("\n".join(textwrap.wrap(title, 42 * min(3, len(recs)))), fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.09 / nrows + 0.02, 1, 0.95))
    fig.savefig(out)
    plt.close(fig)


METHOD_COLS = {"linear": "#8c8c8c", "bridge2d": "#f47230", "structured": "#00b894", "unet": "#257de0"}


def static_by_mask(df, out, title, methods=("linear", "bridge2d", "structured", "unet"), value="PSNR",
                   xlabel="PSNR on missing pixels (dB), mean over images"):
    """Dot plot: one row per organizer mask (grouped by family), one dot per method.
    df: per (mask_family, mask, method) mean of `value`."""
    order = list(dict.fromkeys(zip(df.mask_family, df["mask"])))
    fig, ax = plt.subplots(figsize=(7.6, 0.33 * len(order) + 1.6))
    y = {m: i for i, (_, m) in enumerate(order)}
    piv = df.pivot_table(index="mask", columns="method", values=value)
    for m in y:
        v = piv.loc[m, [k for k in methods if k in piv]]
        ax.plot([v.min(), v.max()], [y[m], y[m]], color=GRID, lw=2.0, zorder=1)
    present = [k for k in methods if k in piv]
    off = {k: (i - (len(present) - 1) / 2) * 0.17 for i, k in enumerate(present)}      # dodge: equal values stay visible
    for k in present:
        if k in piv:
            ax.scatter([piv.loc[m, k] for m in y], [v + off[k] for v in y.values()], s=40, color=METHOD_COLS[k], edgecolor="white", linewidth=1.0,
                       label=RECON_LABEL.get(k, k), zorder=3 if k != "linear" else 2)
    ax.set_yticks(list(y.values()))
    ax.set_yticklabels([f"{m}  ({f})" for f, m in order], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(True, axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out)
    plt.close(fig)


def risk_scatter(df, out, title, xlabel, ylabel):
    """Per-frame scatter; df columns: x, delta, sequence."""
    seqs = sorted(set(df.sequence))
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    ax.axhline(0, color=INK2, lw=1.0)
    for i, s in enumerate(seqs):
        q = df[df.sequence == s]
        ax.scatter(q.x, q.delta, s=26, color=SEQ_COLS[i % len(SEQ_COLS)], edgecolor="white", linewidth=0.6, label=f"{s} ({len(q)} frames)", alpha=0.9)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8.5)
    import textwrap
    fig.suptitle("\n".join(textwrap.wrap(title, 78)), fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out)
    plt.close(fig)
