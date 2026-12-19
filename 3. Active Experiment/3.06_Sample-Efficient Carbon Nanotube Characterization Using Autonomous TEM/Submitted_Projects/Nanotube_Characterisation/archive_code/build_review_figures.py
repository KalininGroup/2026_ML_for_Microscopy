"""Generate the review-response figures from the new live data.

Reads the JSON/CSV produced by the digital-twin run, detector_calibration.py
and multiseed_eval.py, and writes PNGs into output/visualisations/ with a
``rec_`` prefix.  Figures whose source data is missing are skipped (with a
note), so this can be run incrementally.

    python3 archive_code/build_review_figures.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "output" / "results_data"
VIS = ROOT / "output" / "visualisations"
VIS.mkdir(parents=True, exist_ok=True)

S1, S2 = "#257de0", "#f47230"
GOOD, BAD = "#257de0", "#ec4647"
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.axisbelow": True})


def _load_json(name):
    p = DATA / name
    return json.loads(p.read_text()) if p.exists() else None


def _load_csv(name):
    p = DATA / name
    return list(csv.DictReader(p.open())) if p.exists() else None


def fig_prior_comparison():
    """mixture vs legacy prior/active, per specimen."""
    rows = _load_csv("digital_twin_mixture_per_specimen.csv")
    summ = _load_json("digital_twin_mixture_summary.json")
    if not rows or not summ:
        print("skip prior_comparison (no digital-twin data)"); return
    specs = [r["specimen"] for r in rows]
    prior = [float(r["prior_w1_nm"]) for r in rows]
    active = [float(r["active_w1_nm"]) for r in rows]
    x = np.arange(len(specs))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - 0.2, prior, 0.4, label="mixture prior", color=S1)
    ax.bar(x + 0.2, active, 0.4, label="mixture + imaging", color=S2)
    legacy = summ["comparison_legacy_published"]["legacy_prior_mean_w1_nm"]
    ax.axhline(legacy, ls="--", color=BAD,
               label=f"legacy prior mean ({legacy:.2f} nm)")
    ax.axhline(summ["prior"]["mean_w1_nm"], ls="-", color=S1, alpha=0.5,
               label=f"mixture prior mean ({summ['prior']['mean_w1_nm']:.2f} nm)")
    ax.set_xticks(x); ax.set_xticklabels(specs, rotation=90, fontsize=7)
    ax.set_ylabel("Final W1 (nm)")
    ax.set_title("Mixture prior vs legacy prior (live digital twin, 25 eval specimens)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(VIS / "rec_01_prior_comparison.png"); plt.close(fig)
    print("wrote rec_01_prior_comparison.png")


def fig_detector_recall():
    """recall by diameter bin."""
    d = _load_json("detector_calibration.json")
    if not d:
        print("skip detector_recall (no calibration data)"); return
    bins = list(d["recall_by_diameter"].keys())
    recall = [d["recall_by_diameter"][b]["recall"] or 0 for b in bins]
    n = [d["recall_by_diameter"][b]["true_in_field"] for b in bins]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bars = ax.bar(bins, [r * 100 for r in recall], color=S1)
    for bar, c in zip(bars, n):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"n={c}", ha="center", fontsize=8)
    ax.axhline(d["overall_recall"] * 100, ls="--", color=BAD,
               label=f"overall {d['overall_recall']*100:.1f}%")
    ax.set_ylabel("Detector recall (%)")
    ax.set_xlabel("True outer diameter")
    ax.set_title("Detector recall by diameter (33 training specimens)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(VIS / "rec_04_detector_recall.png"); plt.close(fig)
    print("wrote rec_04_detector_recall.png")


def fig_width_bias():
    """width bias by diameter + fitted correction."""
    d = _load_json("detector_calibration.json")
    if not d:
        print("skip width_bias (no calibration data)"); return
    bins = list(d["width_bias_by_diameter"].keys())
    bias = [d["width_bias_by_diameter"][b]["median_bias_nm"] or 0 for b in bins]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(bins, bias, color=S2, label="median measured - true (nm)")
    knots = d["fitted_width_correction_knots"]
    if knots:
        xs = [k[0] for k in knots]
        ys = [-k[1] for k in knots]  # correction cancels the (negative) bias
        ax.plot(range(len(bins)), np.interp(range(len(bins)),
                np.linspace(0, len(bins) - 1, len(xs)), ys),
                "o-", color=GOOD, label="fitted correction (sign-flipped)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("Width bias (nm)")
    ax.set_xlabel("True outer diameter")
    ax.set_title("Width bias grows with diameter (33 training specimens)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(VIS / "rec_04_width_bias.png"); plt.close(fig)
    print("wrote rec_04_width_bias.png")


def fig_multiseed():
    """mean W1 per config with bootstrap CIs, and W1-vs-time."""
    r = _load_json("multiseed_eval.json")
    if not r:
        print("skip multiseed (no multiseed data yet)"); return
    agg = r["aggregates"]
    order = ["prior", "active_cdf", "active_posterior", "fixed"]
    order = [c for c in order if c in agg]
    means = [agg[c]["mean_w1_nm"] for c in order]
    los = [agg[c]["mean_w1_nm"] - agg[c]["ci95_nm"][0] for c in order]
    his = [agg[c]["ci95_nm"][1] - agg[c]["mean_w1_nm"] for c in order]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.3))
    names = {"prior": "prior only", "active_cdf": "imaging +\nblended update",
             "active_posterior": "imaging +\nBayesian update", "fixed": "fixed grid"}
    ax1.bar([names[c] for c in order], means, yerr=[los, his], capsize=5, color=S1)
    ax1.set_ylabel("Mean W1 (nm)")
    ax1.set_title(f"Mean W1 with 95% bootstrap CI ({r['n_seeds'] if 'n_seeds' in r else len(r['seeds'])} seeds)")
    ax1.axhline(agg["prior"]["mean_w1_nm"], color="grey", ls="--", lw=1)
    for c in ("active_cdf", "active_posterior", "fixed"):
        pts = r["w1_vs_time"].get(c, [])
        if pts:
            ax2.plot([p["t_lo"] for p in pts], [p["mean_w1_nm"] for p in pts],
                     "o-", label=names[c].replace("\n", " "))
    ax2.set_xlabel("Instrument time (s)"); ax2.set_ylabel("Mean W1 (nm)")
    ax2.set_title("Mean W1 vs instrument time"); ax2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(VIS / "rec_06_multiseed.png"); plt.close(fig)
    print("wrote rec_06_multiseed.png")


def fig_length():
    """visible length distribution with censoring (if present)."""
    p = DATA / "survey_lengths.json"
    if not p.exists():
        print("skip length (no survey-length data)"); return
    d = json.loads(p.read_text())
    lengths = d["visible_lengths_nm"]; cens = d["censored_flags"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    vis = [l for l, c in zip(lengths, cens) if not c]
    cen = [l for l, c in zip(lengths, cens) if c]
    ax.hist([vis, cen], bins=20, stacked=True, color=[S1, S2],
            label=["visible (complete)", "censored (lower bound)"])
    ax.set_xlabel("Projected length from survey frames (nm)")
    ax.set_ylabel("Count")
    ax.set_title("Tube lengths traced from survey frames")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(VIS / "rec_05_length.png"); plt.close(fig)
    print("wrote rec_05_length.png")


def main():
    fig_prior_comparison()
    fig_detector_recall()
    fig_width_bias()
    fig_length()
    fig_multiseed()


if __name__ == "__main__":
    main()
