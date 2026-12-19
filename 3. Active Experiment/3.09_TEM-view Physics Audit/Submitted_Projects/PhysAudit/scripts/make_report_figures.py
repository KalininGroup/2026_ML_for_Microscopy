"""Figures for the 2-page report (docs/report.tex), in the Team One brand style.

Run from the repo root:  .venv/bin/python scripts/make_report_figures.py
Writes docs/figures/report_fig1_results.png and docs/figures/report_fig2_evidence.png
and prints every number drawn, so the captions can be checked against them.
"""

from __future__ import annotations

import glob
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

OUT = Path("docs/figures")
OUT.mkdir(parents=True, exist_ok=True)

PAPER, INK, MUTED, RULE = "#F4F2EC", "#0E110F", "#565C58", "#D6D2C7"
GREEN, OCHRE, SLATE = "#1F5A3D", "#9A5B12", "#35557A"

for f in list(Path.home().glob(".local/share/fonts/geist/*.otf")) + list(
        Path.home().glob(".local/share/fonts/newsreader/Newsreader16pt-*.ttf")):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({
    "font.family": "Geist", "font.size": 7.5,
    "axes.labelsize": 7.5, "axes.titlesize": 7.5, "axes.titleweight": "medium",
    "axes.labelcolor": MUTED, "axes.edgecolor": RULE, "axes.linewidth": 0.6,
    "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 4,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "figure.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "legend.frameon": False, "legend.fontsize": 6.5,
})


def label(ax, text):
    ax.text(-0.02, 1.14, text, transform=ax.transAxes, fontsize=8, fontweight="medium", color=INK)


# ------------------------------------------------------------------ figure 1: results
def fig1():
    ev = json.load(open("results/eval_summary.json"))["arms"]
    sc = json.load(open("results/unhobbled/scorecard.json"))
    si = json.load(open("findings/07-silicon-double-diffraction/data.json"))

    fig, axs = plt.subplots(1, 3, figsize=(7.3, 1.75), gridspec_kw=dict(width_ratios=[0.8, 1.3, 1.0], wspace=0.5))

    # (a) distinct bugs by harness generation (union), per-model counts as dots
    ax = axs[0]
    gens = ["v1", "v2", "v3"]
    union = [2, 5, sc["distinct_bugs_count"]]
    per_model = {"Sonnet": [1, 2, sc["models"]["sonnet"]["accepted"]],
                 "Opus": [1, 2, sc["models"]["opus"]["accepted"]],
                 "Fable": [1, 3, sc["models"]["fable"]["accepted"]]}
    ax.bar(gens, union, color=[RULE, RULE, GREEN], width=0.55)
    for i, u in enumerate(union):
        ax.text(i, u + 0.3, str(u), ha="center", color=INK, fontsize=7.5)
    for (name, v), c, dx in zip(per_model.items(), [OCHRE, SLATE, INK], [-0.17, 0, 0.17]):
        ax.plot(np.arange(3) + dx, v, "o", ms=2.8, color=c, label=name)
    ax.set_ylabel("distinct defects accepted")
    ax.set_ylim(0, 13)
    ax.legend(loc="upper left", handletextpad=0.2, borderaxespad=0)
    ax.set_title("Harness generation")
    label(ax, "a")
    print("fig1a union", union, "per model", per_model)

    # (b) synthetic ablation: detection and false-positive rate
    ax = axs[1]
    arms = [("grounded", "grounded\n+ controls"), ("grounded_no_controls", "grounded,\nno controls"),
            ("blind", "blind"), ("blind_selfcal", "blind +\nself-calibration")]
    det = [100 * ev[k]["detection_rate"]["mean"] for k, _ in arms]
    fp = [100 * ev[k]["false_positive_rate"]["mean"] for k, _ in arms]
    x = np.arange(len(arms))
    ax.bar(x - 0.19, det, 0.36, color=GREEN, label="detection")
    ax.bar(x + 0.19, fp, 0.36, color=OCHRE, label="false positive")
    for xi, d, f in zip(x, det, fp):
        ax.text(xi - 0.19, d + 2, f"{d:.0f}" if d == 100 else f"{d:.1f}", ha="center", fontsize=5.6, color=INK)
        ax.text(xi + 0.19, f + 2, f"{f:.0f}" if f in (0, 100) else f"{f:.1f}", ha="center", fontsize=5.6, color=INK)
    ax.set_xticks(x, [n for _, n in arms], fontsize=6)
    ax.set_ylabel("rate (%)")
    ax.set_ylim(0, 122)
    ax.legend(loc="upper left", ncol=2, borderaxespad=0, handlelength=1)
    ax.set_title("Synthetic twins (12 seeds, 8 twins)")
    label(ax, "b")
    print("fig1b detection", [round(v, 1) for v in det], "false positive", [round(v, 1) for v in fp])

    # (c) silicon 002/111 ratio at 20 nm
    ax = axs[2]
    at20 = [e for e in si if e["nm"] == 20]
    ratios = [i["ratio"] for e in at20 for i in e["integrals"]]
    base = float(np.median([i["ratio"] for e in at20 if e["camera_mm"] == 1000 for i in e["integrals"]]))
    ref = si[0]["reference"]
    vals = [base, 0.209, ref["coarse"]]
    names = ["TEM-view\n(median)", "Bloch\nwaves", "abTEM\nmultislice"]
    ax.bar(names, vals, color=[OCHRE, SLATE, GREEN], width=0.55)
    ax.vlines(0.0, min(ratios), max(ratios), color=INK, lw=0.8)
    ax.set_yscale("log")
    ax.set_ylim(5e-5, 1.5)
    for i, v in enumerate(vals):
        top = max(ratios) if i == 0 else v
        ax.text(i, top * 1.4, f"{v:.1e}" if v < 0.01 else f"{v:.3f}", ha="center", fontsize=6.5, color=INK)
    ax.set_ylabel("002 / 111 intensity ratio")
    ax.tick_params(axis="x", labelsize=6)
    ax.set_title("Si [110], 20 nm")
    label(ax, "c")
    print(f"fig1c n={len(ratios)} 1000mm median={base:.2e} ratio range={ref['coarse']/max(ratios):.0f}-{ref['coarse']/min(ratios):.0f}; base={base:.2e} range={min(ratios):.1e}-{max(ratios):.1e} bloch=0.209 abtem={ref['coarse']:.3f} ratio={ref['coarse'] / base:.0f}")
    fig.savefig(OUT / "report_fig1_results.png")
    plt.close(fig)


# ------------------------------------------------------------------ figure 2: evidence and Valency
def fig2():
    dw = json.load(open("findings/09-debye-waller/data.json"))
    fig, axs = plt.subplots(1, 3, figsize=(7.3, 1.75), gridspec_kw=dict(width_ratios=[0.9, 0.8, 1.2], wspace=1.15))

    # (a) Debye-Waller: measured Au(200) against sealed prediction
    ax = axs[0]
    T = [d["T_K"] for d in dw]
    y = [d["ln_I200_ratio"] for d in dw]
    ax.axhline(0, color=RULE, lw=0.6)
    ax.plot(T, y, "o-", color=OCHRE, ms=3, lw=1, label="TEM-view")
    ax.errorbar([900], [-0.18], yerr=[0.1], fmt="s", color=GREEN, ms=3.5, capsize=2, lw=1, label="sealed prediction")
    ax.set_xlabel("specimen temperature (K)")
    ax.set_ylabel("ln [I$_{200}$(T) / I$_{200}$(10 K)]")
    ax.set_title("Au (200) spot")
    ax.legend(loc="lower left", borderaxespad=0, handletextpad=0.3, fontsize=5.8)
    label(ax, "a")
    print("fig2a ln ratios", [round(v, 3) for v in y], "900 K relative", round(dw[-1]["I200_rel"], 3))

    # (b) Valency searches per model and harness generation (counted from the traces)
    ax = axs[1]
    models = ["sonnet", "opus", "fable"]
    counts = {}
    for gen, folder in [("v2", "native"), ("v3", "unhobbled")]:
        counts[gen] = []
        for m in models:
            d = json.load(open(f"results/{folder}/{m}.json"))
            counts[gen].append(json.dumps(d).count('"action": "valency_search"'))
    x = np.arange(3)
    ax.bar(x - 0.19, counts["v2"], 0.36, color=RULE, label="v2")
    ax.bar(x + 0.19, counts["v3"], 0.36, color=GREEN, label="v3")
    for xi, a, b in zip(x, counts["v2"], counts["v3"]):
        ax.text(xi - 0.19, a + 0.3, str(a), ha="center", fontsize=6.5, color=INK)
        ax.text(xi + 0.19, b + 0.3, str(b), ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x, [m.capitalize() for m in models])
    ax.set_ylabel("Valency searches per run")
    ax.set_ylim(0, 16)
    ax.legend(loc="upper left", borderaxespad=0, handlelength=1)
    ax.set_title("Retrieval effort")
    label(ax, "b")
    print("fig2b searches", counts)

    # (c) accepted v3 findings per cited Valency record
    ax = axs[2]
    cnt = Counter()
    for f in glob.glob("results/unhobbled/locks/*/lock.json"):
        cnt[str(json.load(open(f))["registration"]["citation_id"])] += 1
    names = {"35704972": "Spatial resolution in TEM", "10927302": "Debye-Waller vs temperature",
             "10816267": "CCD noise transfer", "21939617": "Optimum ADF-STEM probe",
             "33524638": "Thon-ring fading", "490637": "Extending the resolution limit",
             "26023829": "Optimal exposure, cryo-EM", "11110471": "Aberration-corrected HRTEM",
             "19497671": "Electron detector efficiency", "3246607": "EELS log-ratio thickness"}
    items = sorted(cnt.items(), key=lambda kv: (kv[1], kv[0]))
    ax.barh([names.get(k, k) for k, _ in items], [v for _, v in items],
            color=[OCHRE if v > 1 else GREEN for _, v in items], height=0.6)
    ax.tick_params(axis="y", labelsize=5.6)
    ax.set_xlabel("accepted findings")
    ax.set_xticks(range(0, 6))
    ax.set_title("Cited record, 15 findings")
    label(ax, "c")
    print("fig2c findings per record", dict(cnt), "total", sum(cnt.values()))
    fig.savefig(OUT / "report_fig2_evidence.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
