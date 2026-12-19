"""Error-cost-coverage plot of the challenge, on the 12 held-out fields: the agreement rule (E12,
tau swept from 1.0 to 4.0 points) against the four controls the challenge names (training mean,
always fast, always slow, random slow scans at the same beam).

Reads only saved files; nothing new is predicted:
  results/e12_seed_agreement_rule/main_fields_rows.csv   per field and tau: the three trainings'
      fast and fused fractions, decision, final error, beam charged
  results/e1/table1.md (training mean, 14.26 points, charged one fast scan by the starter)
Controls use the mean of the same three trainings as the rule. Random slow scans: every way to
give each specimen as many slow scans as the rule took (as scripts/report_tables.py; at
tau = 2.5 it must give 24 ways, mean 2.44, 1.81 to 2.85, wrong 0 to 2, as in
results/report_tables/tables.md, or the script stops). Error: |estimate - label| in points,
mean over the fields of a specimen, then over specimens (the starter's summarize); a field with
no answer is scored at its last estimate. Beam: dwell x pixels over that of the fast scans.

Writes results/figures/error_cost_coverage.png and error_cost_coverage_numbers.csv.
Run: python scripts/fig_error_cost_coverage.py

Print version (python scripts/fig_error_cost_coverage.py --print): the same points with larger type and
few words; coverage gets its own strip under the error axis; wrong accepts and the other details go in
the caption. Writes only results/figures/error_cost_coverage_print.png; the default output is unchanged.
"""
import itertools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ROWS = ROOT / "results" / "e12_seed_agreement_rule" / "main_fields_rows.csv"
OUT = ROOT / "results" / "figures"
TOL = 5.0
TRAINING_MEAN = 14.26  # results/e1/table1.md, starter training_mean, both modes

TEXT, TEXT2, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, GREY, LIGHT = "#257de0", "#6b6b6b", "#a9a9a9"


def macro(df, col):
    return float(df.groupby("specimen")[col].mean().mean())


def load(tau):
    d = pd.read_csv(ROWS)
    d = d[d.tau_pp == tau].copy()
    d["fast_err"] = (d.fast_estimate - d.reference_fraction).abs() * 100
    fused = d[[f"fused_fraction_seed{k}" for k in (0, 1, 2)]].mean(axis=1)
    d["fused_err"] = (fused - d.reference_fraction).abs() * 100
    return d


def random_same_beam(d):
    per = []
    for _, g in d.groupby("specimen"):
        n = int(g.slow_scan.sum())
        fe, se = dict(zip(g.roi, g.fast_err)), dict(zip(g.roi, g.fused_err))
        per.append([[se[r] if r in pick else fe[r] for r in g.roi] for pick in itertools.combinations(list(g.roi), n)])
    errs, wrong = [], []
    for combo in itertools.product(*per):
        errs.append(float(np.mean([np.mean(c) for c in combo])))
        wrong.append(int(sum(e > TOL for c in combo for e in c)))
    return np.array(errs), np.array(wrong)


def draw_print(points, rule, rand, slow_beam):
    """results/figures/error_cost_coverage_print.png from the numbers main() computed."""
    fs = 9.0
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT})
    fig = plt.figure(figsize=(5.6, 3.55), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[5.2, 1], height_ratios=[3.1, 1], wspace=0.06, hspace=0.12,
                          left=0.115, right=0.985, top=0.975, bottom=0.135)
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax)
    cv = fig.add_subplot(gs[1, 0], sharex=ax)
    cv2 = fig.add_subplot(gs[1, 1], sharex=ax2, sharey=cv)
    rng = np.random.default_rng(0)
    b25, e25, a25, _ = rule[2.5]
    b10, e10, a10, _ = rule[1.0]
    b20, _, a20, _ = rule[2.0]
    for tau in (1.0, 2.5):  # random slow scans at the rule's beam: every way, and their mean
        errs, _ = rand[tau]
        x = rule[tau][0] + rng.uniform(-0.22, 0.22, len(errs))
        ax.scatter(x, errs, s=16, c=LIGHT, edgecolors="none", zorder=2)
        ax.plot([rule[tau][0] - 0.4, rule[tau][0] + 0.4], [errs.mean()] * 2, color=GREY, lw=1.8, zorder=3)
        cv.plot([rule[tau][0] - 0.4, rule[tau][0] + 0.4], [12, 12], color=GREY, lw=1.8, zorder=3)  # all answer 12
    sq = dict(s=70, marker="s", c=GREY, edgecolors="white", linewidths=0.8, zorder=4)
    ax.scatter([1.0], [points[1][2]], **sq)
    ax2.scatter([slow_beam], [points[2][2]], **sq)
    cv.scatter([1.0], [12], **sq)
    cv2.scatter([slow_beam], [12], **sq)
    dot = dict(s=90, c=BLUE, edgecolors="white", linewidths=1.0, zorder=5)
    ax.scatter([b25, b10], [e25, e10], **dot)
    cv.scatter([b25, b20, b10], [a25, a20, a10], **dot)

    ax.annotate("", xy=(1.0, 4.25), xytext=(1.0, 3.55), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.3))
    ax.text(1.35, 3.95, f"training mean: {TRAINING_MEAN:.1f} (off the scale)", fontsize=fs, color=TEXT, va="center")
    ax.text(1.35, points[1][2] - 0.02, "always fast", fontsize=fs, color=TEXT, va="center")
    ax2.text(slow_beam, points[2][2] - 0.22, "always\nslow", fontsize=fs, color=TEXT, va="top", ha="center")
    ax.text(b25 - 0.6, rand[2.5][0].max() + 0.12, "random slow scans,\nsame beam", fontsize=fs, color=TEXT2,
            va="bottom", ha="center")
    ax.text(b25 - 0.5, e25 - 0.05, "our rule,\nlimit 2.5 to 4", fontsize=fs, color=BLUE, va="top", ha="right",
            fontweight="bold")
    ax.text(b10 + 0.5, e10 - 0.05, "our rule,\nlimit 1 to 1.5", fontsize=fs, color=BLUE, va="top", ha="left",
            fontweight="bold")
    cv.text(b20 - 0.5, a20, "limit 2", fontsize=fs - 0.5, color=BLUE, va="center", ha="right")

    ax.set_xlim(0, 13.2)
    ax2.set_xlim(24.4, 27.6)
    ax.set_ylim(0, 4.35)
    ax.set_yticks([0, 1, 2, 3, 4])
    cv.set_ylim(8, 13)
    cv.set_yticks([9, 12])
    ax.set_xticks([0, 1, 2, 4, 6, 8, 10, 12])
    ax2.set_xticks([26])
    ax.set_ylabel("error (points)", fontsize=fs, color=TEXT)
    cv.set_ylabel("answered\n(of 12)", fontsize=fs, color=TEXT)
    fig.text(0.55, 0.015, "beam used (dwell × pixels), in fast scans; axis broken between 13 and 24", fontsize=fs,
             color=TEXT, ha="center", va="bottom")
    for a in (ax, ax2, cv, cv2):
        a.grid(True, color=GRID, lw=0.6, zorder=0)
        a.spines["top"].set_visible(False)
        a.tick_params(colors=TEXT2, labelsize=fs, length=3)
        for sp in ("left", "bottom", "right"):
            a.spines[sp].set_color("#9c9c9c")
    for a in (ax, cv):
        a.spines["right"].set_visible(False)
    for a in (ax2, cv2):
        a.spines["left"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.tick_params(axis="y", length=0, labelleft=False)
    plt.setp(ax.get_xticklabels() + ax2.get_xticklabels(), visible=False)
    kw = dict(color="#9c9c9c", clip_on=False, lw=1)
    for a, x, w in ((cv, 1.0, 0.012), (cv2, 0.0, 0.06)):
        a.plot([x - w, x + w], [-0.08, 0.08], transform=a.transAxes, **kw)
    fig.savefig(OUT / "error_cost_coverage_print.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "error_cost_coverage_print.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print_only = "--print" in sys.argv[1:]
    d25 = load(2.5)
    beam = lambda d: float(d.cost_charged.sum() / d.cost_fast.sum())
    slow_beam = float((d25.cost_fast + d25.cost_slow).sum() / d25.cost_fast.sum())
    points = []  # label, beam, error, answered, wrong
    points.append(("training mean", 1.0, TRAINING_MEAN, 12, 12))
    points.append(("always fast", 1.0, macro(d25, "fast_err"), 12, int((d25.fast_err > TOL).sum())))
    points.append(("always slow", slow_beam, macro(d25, "fused_err"), 12, int((d25.fused_err > TOL).sum())))
    rule = {}
    for tau in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        d = load(tau)
        rule[tau] = (beam(d), macro(d, "error_pp"), int(d.accepted.sum()), int((d.accepted & (d.error_pp > TOL)).sum()))
        points.append((f"rule, limit {tau:g}", *rule[tau]))
    rand = {}
    for tau in (1.0, 2.5):
        errs, wrong = random_same_beam(load(tau))
        rand[tau] = (errs, wrong)
        points.append((f"random, same beam as limit {tau:g} ({len(errs)} ways): mean", rule[tau][0], float(errs.mean()), 12,
                       float(wrong.mean())))
        points.append((f"random, same beam as limit {tau:g}: best", rule[tau][0], float(errs.min()), 12, int(wrong.min())))
        points.append((f"random, same beam as limit {tau:g}: worst", rule[tau][0], float(errs.max()), 12, int(wrong.max())))
    e, w = rand[2.5]
    if not (len(e) == 24 and round(e.mean(), 2) == 2.44 and round(e.min(), 2) == 1.81 and round(e.max(), 2) == 2.85
            and w.min() == 0 and w.max() == 2 and abs(w.mean() - 1.25) < 1e-9):
        raise SystemExit("random control at 2.5 does not reproduce results/report_tables/tables.md")
    if print_only:
        draw_print(points, rule, rand, slow_beam)
        return
    pd.DataFrame(points, columns=["point", "beam_x_fast", "error_points", "answered_of_12", "wrong_accepts"]).round(3).to_csv(
        OUT / "error_cost_coverage_numbers.csv", index=False, lineterminator="\n")

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT})
    fig, (ax, ax2) = plt.subplots(1, 2, sharey=True, figsize=(7.6, 5.0), dpi=200,
                                  gridspec_kw={"width_ratios": [5.2, 1], "wspace": 0.06})
    fig.subplots_adjust(left=0.085, right=0.985, top=0.79, bottom=0.11)
    rng = np.random.default_rng(0)
    for tau in (1.0, 2.5):
        errs, _ = rand[tau]
        x = rule[tau][0] + rng.uniform(-0.22, 0.22, len(errs))
        ax.scatter(x, errs, s=14, c=LIGHT, edgecolors="none", zorder=2)
        ax.plot([rule[tau][0] - 0.38, rule[tau][0] + 0.38], [errs.mean()] * 2, color=GREY, lw=1.6, zorder=3)
    ax.scatter([1.0], [points[1][2]], s=60, marker="s", c=GREY, edgecolors="white", linewidths=0.8, zorder=4)
    ax2.scatter([slow_beam], [points[2][2]], s=60, marker="s", c=GREY, edgecolors="white", linewidths=0.8, zorder=4)
    b25, e25, a25, w25 = rule[2.5]
    b10, e10, a10, w10 = rule[1.0]
    ax.scatter([b25, b10], [e25, e10], s=80, c=BLUE, edgecolors="white", linewidths=1.0, zorder=5)

    ax.annotate("", xy=(1.0, 4.2), xytext=(1.0, 3.6), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.2))
    ax.text(1.35, 3.92, f"training mean (reads no image): {TRAINING_MEAN:.2f} points, off the scale;\n"
            "12 of 12 answered, all 12 wrong", fontsize=8.5, color=TEXT, va="center")
    ax.text(1.35, points[1][2] + 0.1, f"always fast: {points[1][2]:.2f} points,\n12 of 12 answered, {points[1][4]} wrong",
            fontsize=8.5, color=TEXT, va="center")
    e, w = rand[2.5]
    ax.text(b25 - 0.55, e.mean() - 0.1, f"random slow scans at\nthe same beam: {len(e)} ways,\n12 of 12 answered,\n{e.min():.2f} to {e.max():.2f} "
            f"points,\n{w.min()} to {w.max()} wrong (mean {w.mean():.2f})", fontsize=8.5, color=TEXT2, va="center",
            ha="right")
    e1, w1 = rand[1.0]
    ax.text(b10 + 0.55, e1.mean() + 0.05, f"random, same beam:\n{len(e1)} ways, 12 of 12\nanswered, {e1.min():.2f} to\n{e1.max():.2f} points, "
            f"{w1.min()} to {w1.max()}\nwrong (mean {w1.mean():.2f})", fontsize=8.5, color=TEXT2, va="center", ha="left")
    ax.text(b25 + 0.1, e25 - 0.2, f"our rule, limit 2.5 to 4.0:\n{e25:.2f} points, 12 of 12\nanswered, 0 wrong\n"
            f"(limit 2.0: 11 of 12)", fontsize=8.5, color=BLUE, va="top", ha="right", fontweight="bold")
    ax.text(b10 + 0.55, e10 - 0.08, f"our rule, limit\n1.0 to 1.5: {e10:.2f} points,\n{a10} of 12 answered,\n{w10} wrong",
            fontsize=8.5, color=BLUE, va="top", ha="left", fontweight="bold")
    ax2.text(slow_beam, points[2][2] - 0.15, f"always slow:\n{points[2][2]:.2f} points,\n12 of 12\nanswered,\n"
             f"{points[2][4]} wrong", fontsize=8.5, color=TEXT, va="top", ha="center")

    ax.set_xlim(0, 13.2)
    ax2.set_xlim(24.4, 27.6)
    ax.set_ylim(0, 4.3)
    ax.set_xticks([0, 1, 2, 4, 6, 8, 10, 12])
    ax2.set_xticks([25, 26, 27])
    fig.text(0.5, 0.025, "beam used on the 12 fields (dwell × pixels), in fast scans; the axis is broken between 13 and 24",
             fontsize=9, color=TEXT, ha="center")
    ax.set_ylabel("error over all 12 fields (points)", fontsize=9, color=TEXT)
    for a in (ax, ax2):
        a.grid(True, color=GRID, lw=0.6, zorder=0)
        a.spines["top"].set_visible(False)
        a.tick_params(colors=TEXT2, labelsize=8.5, length=3)
        for sp in ("left", "bottom", "right"):
            a.spines[sp].set_color("#9c9c9c")
    ax.spines["right"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", length=0)
    kw = dict(color="#9c9c9c", clip_on=False, lw=1)
    for a, x in ((ax, 1.0), (ax2, 0.0)):
        a.plot([x - 0.012 * (5 if a is ax2 else 1), x + 0.012 * (5 if a is ax2 else 1)], [-0.02, 0.02],
               transform=a.transAxes, **kw)
    fig.suptitle("Error, beam and coverage on the 12 held-out fields: our rule against the four controls",
                 fontsize=10.5, fontweight="bold", x=0.012, ha="left", y=0.975)
    fig.text(0.012, 0.925, "Wrong = answered and more than 5 points off. A field without an answer is scored at its last "
             "estimate.\nThe controls use the mean of the same three models. The limit was named after these errors "
             "had been seen,\nso the whole sweep from 1 to 4 points is shown.", fontsize=8.5, color=TEXT2, va="top")
    fig.savefig(OUT / "error_cost_coverage.png", dpi=200, facecolor="white")
    print("wrote", OUT / "error_cost_coverage.png")
    print(pd.read_csv(OUT / "error_cost_coverage_numbers.csv").to_string())


if __name__ == "__main__":
    main()
