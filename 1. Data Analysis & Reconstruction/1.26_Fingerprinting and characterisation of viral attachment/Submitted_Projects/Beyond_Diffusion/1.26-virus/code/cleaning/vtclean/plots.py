"""QC plots: per-well retention and before/after distributions."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .summaries import BEFORE_AFTER_VARS  # noqa: E402

LOG_VARS = {"n_spots", "duration_s", "n_segments_all"}


def _savefig(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_retention_by_well(well_tbl: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths = []
    for pct_col, tag, title in (
        ("Retained_pct_qc", "qc", "Retention per well (% of QC-passed tracks)"),
        ("Retained_pct_original", "original", "Retention per well (% of original tracks)"),
    ):
        d = well_tbl.sort_values(pct_col)
        colors = {"Calu-3": "#1f77b4", "LLC": "#ff7f0e"}
        fig, ax = plt.subplots(figsize=(10, 7))
        y = np.arange(len(d))
        ax.barh(y, d[pct_col], color=[colors.get(c, "grey") for c in d["cell_line"]])
        labels = [f"{w}  ({v}{'' if s == 'na' else '/' + s})"
                  for w, v, s in zip(d["well_id"], d["variant"], d["virus_state"])]
        ax.set_yticks(y, labels, fontsize=8)
        ax.set_xlabel("retained tracks (% of QC-passed)" if tag == "qc"
                      else "retained tracks (% of original)")
        ax.set_title(title)
        ax.axvline(d[pct_col].median(), color="k", ls="--", lw=1,
                   label=f"median = {d[pct_col].median():.1f}%")
        for yi, (v, n) in enumerate(zip(d[pct_col], d["N_retained"])):
            ax.text(v + 0.6, yi, f"{v:.1f}%  (n={n:,})", va="center", fontsize=7)
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
        ax.legend(handles + [ax.lines[0]], list(colors) + [f"median = {d[pct_col].median():.1f}%"],
                  fontsize=8, loc="lower right")
        ax.set_xlim(0, min(110, d[pct_col].max() * 1.25))
        ax.grid(axis="x", alpha=.3)
        p = out_dir / f"retention_by_well_{tag}.png"
        _savefig(fig, p)
        paths.append(p)
    return paths


def plot_retention_by_condition(cond_tbl: pd.DataFrame, out_dir: Path) -> Path:
    d = cond_tbl.copy()
    d["label"] = [f"{a}\n{b}" + ("" if c == "na" else f" ({c})")
                  for a, b, c in zip(d.cell_line, d.variant, d.virus_state)]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(d))
    ax.bar(x - .2, d["Retained_pct_original"], .4, label="% of original")
    ax.bar(x + .2, d["Retained_pct_qc"], .4, label="% of QC-passed")
    ax.set_xticks(x, d["label"], fontsize=8)
    ax.set_ylabel("retained (%)")
    ax.set_title("Retention by experimental condition")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.3)
    p = out_dir / "retention_by_condition.png"
    _savefig(fig, p)
    return p


def plot_before_after(qc: pd.DataFrame, out_dir: Path) -> Path:
    before = qc[qc["pass_qc"]]
    after = qc[qc["retained"]]
    cols = [(c, l) for c, l in BEFORE_AFTER_VARS if c in qc.columns]
    n = len(cols) + 1
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.3 * nrow))
    axes = np.atleast_1d(axes).ravel()

    for ax, (col, label) in zip(axes, cols):
        b = pd.to_numeric(before[col], errors="coerce").dropna()
        a = pd.to_numeric(after[col], errors="coerce").dropna()
        if col in LOG_VARS:
            lo = max(min(b.min(), a.min()), 1e-3)
            bins = np.logspace(np.log10(lo), np.log10(max(b.max(), a.max())), 60)
            ax.set_xscale("log")
        else:
            bins = np.linspace(min(b.min(), a.min()), max(b.max(), a.max()), 60)
        ax.hist(b, bins=bins, density=True, alpha=.55, label=f"before (n={len(b):,})")
        ax.hist(a, bins=bins, density=True, alpha=.55, label=f"after (n={len(a):,})")
        ax.set_title(label, fontsize=9)
        ax.set_xlabel(label, fontsize=8)
        ax.set_ylabel("density", fontsize=8)
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=8)

    ax = axes[len(cols)]
    bl = before["in_land_analysis"].astype(bool)
    al = after["in_land_analysis"].astype(bool)
    ax.bar([0, 1], [100 * (~bl).mean(), 100 * bl.mean()], .35, label="before")
    ax.bar([.38, 1.38], [100 * (~al).mean(), 100 * al.mean()], .35, label="after")
    ax.set_xticks([.19, 1.19], ["non-landing", "landing"], fontsize=8)
    ax.set_ylabel("% of population", fontsize=8)
    ax.set_title("landing status", fontsize=9)
    ax.legend(fontsize=7)

    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Trajectory descriptors before vs after cleaning", fontsize=12)
    fig.tight_layout()
    p = out_dir / "before_after_distributions.png"
    _savefig(fig, p)
    return p


def plot_criterion_impact(impact: pd.DataFrame, out_dir: Path) -> Path:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5))
    d = impact
    y = np.arange(len(d))
    a1.barh(y, d["Pct_failing_independently"], color="#d62728")
    a1.set_yticks(y, d["criterion"], fontsize=8)
    a1.invert_yaxis()
    a1.set_xlabel("% of ALL original trajectories failing this criterion (independently)")
    a1.set_title("Independent impact of each criterion")
    for yi, v in zip(y, d["Pct_failing_independently"]):
        a1.text(v + .3, yi, f"{v:.2f}%", va="center", fontsize=7)
    a1.grid(axis="x", alpha=.3)

    a2.plot(y, d["Cumulative_retention_pct_of_original"], "o-", label="% of original")
    a2.plot(y, d["Cumulative_retention_pct_of_qc_passed"], "s-", label="% of QC-passed")
    a2.set_xticks(y, d["criterion"], rotation=35, ha="right", fontsize=8)
    a2.set_ylabel("cumulative retention (%)")
    a2.set_title("Sequential filtering funnel (documented order)")
    for xi, v in zip(y, d["N_remaining_after_sequential"]):
        a2.annotate(f"{v:,}", (xi, d['Cumulative_retention_pct_of_original'].iloc[xi]),
                    textcoords="offset points", xytext=(0, 7), fontsize=7, ha="center")
    a2.legend(fontsize=8)
    a2.grid(alpha=.3)
    fig.tight_layout()
    p = out_dir / "criterion_impact.png"
    _savefig(fig, p)
    return p


def plot_gap_diagnostics(qc: pd.DataFrame, out_dir: Path) -> Path:
    b = qc[qc["pass_qc"]]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax = axes[0]
    ax.hist(b["gap_fraction"].dropna(), bins=60, color="#1f77b4")
    ax.axvline(0.20, color="r", ls="--", label="MAX_GAP_FRAC")
    ax.set_xlabel("global gap fraction"); ax.set_ylabel("tracks"); ax.set_yscale("log")
    ax.legend(fontsize=8); ax.set_title("Global gap fraction (QC-passed)", fontsize=10)

    ax = axes[1]
    e = b[b["local_gap_status"] == "evaluated"]
    ax.hist(e["bad_window_fraction"].dropna(), bins=60, color="#2ca02c")
    ax.axvline(0.10, color="r", ls="--", label="MAX_BAD_WINDOW_FRAC")
    ax.set_xlabel("bad-window fraction"); ax.set_yscale("log")
    ax.legend(fontsize=8); ax.set_title("Bad-window fraction (evaluated tracks)", fontsize=10)

    ax = axes[2]
    s = b["local_gap_status"].value_counts()
    ax.bar(range(len(s)), s.values, color="#9467bd")
    ax.set_xticks(range(len(s)), s.index, rotation=20, ha="right", fontsize=8)
    ax.set_yscale("log"); ax.set_ylabel("tracks")
    for i, v in enumerate(s.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=7)
    ax.set_title("Local-gap evaluability (QC-passed)", fontsize=10)
    fig.tight_layout()
    p = out_dir / "gap_diagnostics.png"
    _savefig(fig, p)
    return p


def plot_segment_gap_qc(seg_qc: pd.DataFrame, out_dir: Path) -> Path:
    a = seg_qc[seg_qc["analysis"] == "All"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].hist(a["seg_gap_fraction"].dropna(), bins=60, color="#1f77b4")
    axes[0].set_yscale("log"); axes[0].set_xlabel("segment gap fraction")
    axes[0].set_ylabel("segments")
    axes[0].set_title("Segment gap fraction (All)", fontsize=10)

    if "class_final" in a.columns:
        order = ["immobile", "confined", "free", "directed", "unclassified"]
        data = [a.loc[a["class_final"] == c, "seg_gap_fraction"].dropna() for c in order]
        data = [d for d in data if len(d)]
        labs = [c for c, d in zip(order, [a.loc[a["class_final"] == c, "seg_gap_fraction"].dropna()
                                          for c in order]) if len(d)]
        axes[1].boxplot(data, labels=labs, showfliers=False)
        axes[1].set_ylabel("segment gap fraction")
        axes[1].tick_params(axis="x", rotation=20, labelsize=8)
        axes[1].set_title("Segment gap fraction by final state", fontsize=10)

    axes[2].hist(a["seg_max_consec_missing"].dropna(), bins=60, color="#ff7f0e")
    axes[2].set_yscale("log"); axes[2].set_xlabel("max consecutive missing frames in segment")
    axes[2].set_title("Max consecutive missing frames (All)", fontsize=10)
    fig.tight_layout()
    p = out_dir / "segment_gap_qc.png"
    _savefig(fig, p)
    return p
