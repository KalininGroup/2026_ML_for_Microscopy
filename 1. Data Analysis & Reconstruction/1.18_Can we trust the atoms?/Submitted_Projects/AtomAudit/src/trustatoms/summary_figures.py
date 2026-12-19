"""Figures for the two-page summary and the slides, drawn from the frozen outputs.

    python -m trustatoms.summary_figures [--report outputs/report]

Writes <report>/figures/key_*.png. The Wei ranking curve needs the full-run
wei_images_scored.parquet; its plotted values are also saved as
key_wei_ranking_curve.csv so the figure can be checked without the parquet.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

INK, MUTED, GRID = "#15171a", "#5a6068", "#e3e5e8"
COL = {"starter": "#9aa0a6", "trust_only": "#7fa7d6", "est_f1": "#1f5fae", "oracle": INK}
ACCENT = "#c2185b"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def overlay_crop(rep, out):
    im = Image.open(rep / "figures/fig5_failure_overlay.png")
    w, h = im.size
    im.crop((0, 0, int(w * 0.623), int(h * 0.492))).save(out)


def wei_curve(rep, out_png, out_csv, method="gauss2"):
    p = rep / "wei_images_scored.parquet"
    if p.exists():
        im = pd.read_parquet(p)
        e = im[im.method == method].copy()
        e["trust_only"] = np.where(e.n_pred + e.e_tp > 0, 2 * e.e_tp / (e.n_pred + e.e_tp).where(e.n_pred + e.e_tp > 0, 1), 0.0)
        n = len(e)
        rows = []
        for conf in ("starter_conf", "trust_only", "est_f1", "f1"):
            s = e.sort_values([conf, "image_id"], ascending=[False, True])
            fails = np.cumsum((s.f1.values < 0.8).astype(int))
            for k in range(1, n + 1):
                rows.append(dict(ranking=conf, accepted=k, coverage=k / n, failures_accepted=int(fails[k - 1])))
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    d = pd.read_csv(out_csv)
    fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=200)
    lab = {"starter_conf": ("starter confidence", COL["starter"], "-"), "trust_only": ("trust only (no audit)", COL["trust_only"], "-"),
           "est_f1": ("AtomAudit estimated F1", COL["est_f1"], "-"), "f1": ("oracle (true F1)", COL["oracle"], ":")}
    for conf, (name, c, ls) in lab.items():
        g = d[d.ranking == conf]
        ax.step(g.accepted, g.failures_accepted, where="post", color=c, ls=ls, lw=2.4 if conf == "est_f1" else 1.6, label=name)
    n = int(d.accepted.max())
    for f in (0.25, 0.5):
        k = int(np.ceil(n * f))
        ax.axvline(k, color=GRID, lw=1, zorder=0)
        ax.text(k + 0.6, 0.6, f"{int(f*100)}% accepted", color=MUTED, fontsize=7.5, va="bottom")
    ax.set_xlabel(f"images accepted (of {n}, most trusted first)")
    ax.set_ylabel("failed images accepted (F1 < 0.8)")
    ax.set_title("Wei benchmark, Gaussian σ=2: which images can be trusted?", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_xlim(0, n)
    ax.set_ylim(0, 37)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def audit_bars(rep, out):
    rows = []
    e = pd.read_csv(rep / "experimental_audit.csv").set_index("method")
    w = pd.read_csv(rep / "wei_audit.csv").set_index("method")
    ws = pd.read_csv(rep / "wei_by_scale.csv").set_index(["stratum", "method"])
    s = pd.read_csv(rep / "synthetic_test_audit.csv").set_index("method")
    rows.append(("ParticleLocSeg\nσ=1", e.loc["gauss1", "proximity_precision"], e.loc["gauss1", "unique_recovery"]))
    rows.append(("ParticleLocSeg\nσ=2", e.loc["gauss2", "proximity_precision"], e.loc["gauss2", "unique_recovery"]))
    r = ws.loc[("<=14px", "gauss2")]
    rows.append(("Wei ≤14 px\nσ=2", r.audit_flags_near_missed / r.audit_flags, r.distinct_missed_recovered / r.n_missed))
    rows.append(("Wei all\nσ=2", w.loc["gauss2", "proximity_precision"], w.loc["gauss2", "unique_recovery"]))
    r = ws.loc[(">14px", "gauss2")]
    rows.append(("Wei >14 px\nσ=2", r.audit_flags_near_missed / r.audit_flags, r.distinct_missed_recovered / r.n_missed))
    rows.append(("synthetic\nσ=1", s.loc["gauss1", "proximity_precision"], s.loc["gauss1", "unique_recovery"]))
    lab, prec, rec = zip(*rows)
    x = np.arange(len(lab))
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=200)
    ax.bar(x - 0.19, prec, 0.36, color="#1f5fae", label="precision: flags next to a lost column")
    ax.bar(x + 0.19, rec, 0.36, color="#f0a35e", label="recovery: lost columns found (one-to-one)")
    for i, (p, r_) in enumerate(zip(prec, rec)):
        ax.text(i - 0.19, p + 0.02, f"{p:.0%}", ha="center", fontsize=7.5, color=INK)
        ax.text(i + 0.19, r_ + 0.02, f"{r_:.0%}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x, lab, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.5, 1.0], ["0", "50%", "100%"])
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=1)
    ax.set_title("Missed-column audit, frozen model, never tuned on these sets", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main(report="outputs/report"):
    rep = Path(report)
    out = rep / "figures"
    out.mkdir(parents=True, exist_ok=True)
    overlay_crop(rep, out / "key_overlay_experimental.png")
    wei_curve(rep, out / "key_wei_ranking.png", rep / "key_wei_ranking_curve.csv")
    audit_bars(rep, out / "key_audit.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report", default="outputs/report")
    main(p.parse_args().report)
