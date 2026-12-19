"""Headline figure v2: does the agreement rule sort good fast scans from bad ones?

Reads only saved E12 rows at tau = 2.5 points (nothing new is computed from images or models):
  results/e12_seed_agreement_rule/main_fields_rows.csv        (12 held-out fields)
  results/e12_seed_agreement_rule/other_sem_fast_bse_rows.csv (35 fast BSE images, 3 other SEMs)

Top: for every fast scan, the spread of the three trainings (max - min, x) against the error of
their mean (y), with the 2.5-point limit and the 5-point tolerance. Marker = what the rule did.
Bottom: beam (dwell x pixels, in units of the fast scans) for always fast, the rule and always
slow (fused fast + slow, the E12 control), with the wrong accepts of each.

Writes results/figures/headline_v2.png and headline_v2_numbers.csv (set totals only; no
per-image numbers). Run: python scripts/fig_headline_v2.py

Print version (python scripts/fig_headline_v2.py --print): the two scatter panels only, larger type,
fewer words, no beam bars (the summary's table has those numbers). Writes only
results/figures/headline_print.png; the default output above is unchanged. The fast scans that got no
answer are drawn in a strip above each panel at their spread, without their error: those errors stay
unshown until the blind dot check (E22) is marked.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parents[1]
E12 = ROOT / "results" / "e12_seed_agreement_rule"
OUT = ROOT / "results" / "figures"
TAU, TOL = 2.5, 5.0

TEXT, TEXT2, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#555555"  # categorical slots 1 and 2; neutral for "no answer"
BAR_OTHER, ZONE = "#b9b9b9", "#fbe4e4"
OUTCOMES = (  # decision, legend text, colour, marker, size
    ("accept_fast", "accepted from the fast scan", BLUE, "o", 46),
    ("accept_slow", "slow scan taken, then accepted", ORANGE, "^", 58),
    ("abstain", "slow scan taken, still no agreement: no answer", GREY, "X", 62),
)


def load(name):
    d = pd.read_csv(E12 / name)
    d = d[d.tau_pp == TAU].copy()
    d["fast_err"] = (d.fast_estimate - d.reference_fraction).abs() * 100
    d["fused_err"] = (d.fused_estimate - d.reference_fraction).abs() * 100
    return d


def totals(d, label):
    bad = d.fast_err > TOL
    return {
        "set": label,
        "fast_scans": len(d),
        "fast_more_than_5_off": int(bad.sum()),
        "bad_accepted_from_fast": int((bad & (d.decision == "accept_fast")).sum()),
        "bad_then_no_answer": int((bad & (d.decision == "abstain")).sum()),
        "bad_accepted_after_slow": int((bad & (d.decision == "accept_slow")).sum()),
        "accepted_fast": int((d.decision == "accept_fast").sum()),
        "accepted_after_slow": int((d.decision == "accept_slow").sum()),
        "no_answer": int((d.decision == "abstain").sum()),
        "wrong_accepts_rule": int((d.accepted & (d.error_pp > TOL)).sum()),
        "largest_accepted_error": round(float(d[d.accepted].error_pp.max()), 2),
        "beam_rule": round(float(d.cost_charged.sum() / d.cost_fast.sum()), 2),
        "beam_always_slow": round(float((d.cost_fast + d.cost_slow).sum() / d.cost_fast.sum()), 2),
        "wrong_always_fast": int(bad.sum()),
        "wrong_always_slow": int((d.fused_err > TOL).sum()),
    }


def scatter(ax, d, title, note):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.02, 50)
    ax.set_ylim(0.1, 100)
    ax.fill_between([0.02, TAU], TOL, 100, color=ZONE, lw=0, zorder=0)
    ax.text(0.025, 75, "accepted from the fast\nscan and > 5 points off:\nnone", fontsize=8.5, color="#9b2c2c",
            va="top", ha="left", zorder=1)
    ax.axvline(TAU, color=TEXT, lw=1.1, ls=(0, (4, 2)), zorder=2)
    ax.axhline(TOL, color=TEXT, lw=1.1, ls=(0, (4, 2)), zorder=2)
    ax.text(TAU * 1.12, 0.115, "2.5-point limit", fontsize=8.5, color=TEXT, rotation=90, va="bottom", ha="left")
    ax.text(0.023, TOL * 0.93, "5 points off", fontsize=8.5, color=TEXT, va="top", ha="left")
    for dec, _, colour, marker, size in OUTCOMES:
        s = d[d.decision == dec]
        ax.scatter(s.fast_range_pp, s.fast_err, s=size, c=colour, marker=marker, edgecolors="white",
                   linewidths=0.8, zorder=3)
    ticks = [0.03, 0.1, 0.3, 1, 3, 10, 30]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    yt = [0.1, 0.3, 1, 3, 10, 30, 100]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{t:g}" for t in yt])
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left", pad=31)
    ax.text(0.0, 1.015, note, transform=ax.transAxes, fontsize=8.5, color=TEXT2, va="bottom", ha="left")
    ax.set_xlabel("spread of the three models on the fast scan (points)", fontsize=9, color=TEXT)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#9c9c9c")
    ax.tick_params(colors=TEXT2, labelsize=8.5, length=3)


def scatter_print(ax, top, d, title, fs):
    """The print panel: answered fast scans by spread and error; no-answer scans in the strip `top`."""
    for a in (ax, top):
        a.set_xscale("log")
        a.set_xlim(0.02, 50)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 100)
    ax.fill_between([0.02, TAU], TOL, 100, color=ZONE, lw=0, zorder=0)
    ax.text(0.026, 80, "accepted from the\nfast scan and > 5\npoints off: none", fontsize=fs, color="#9b2c2c",
            va="top", ha="left", zorder=1)
    for a in (ax, top):
        a.axvline(TAU, color=TEXT, lw=1.1, ls=(0, (4, 2)), zorder=2)
    ax.axhline(TOL, color=TEXT, lw=1.1, ls=(0, (4, 2)), zorder=2)
    ax.text(TAU / 1.1, TOL * 1.15, "2.5-point limit", fontsize=fs, color=TEXT, rotation=90, va="bottom", ha="right")
    ax.text(0.026, TOL * 1.12, "5 points off", fontsize=fs, color=TEXT, va="bottom", ha="left")
    for dec, _, colour, marker, size in OUTCOMES:
        s = d[d.decision == dec]
        if dec == "abstain":
            top.scatter(s.fast_range_pp, [0.5] * len(s), s=size, c=colour, marker=marker, edgecolors="white",
                        linewidths=0.8, zorder=3)
        else:
            ax.scatter(s.fast_range_pp, s.fast_err, s=size, c=colour, marker=marker, edgecolors="white",
                       linewidths=0.8, zorder=3)
    n_abstain = int((d.decision == "abstain").sum())
    top.text(0.026, 0.5, f"no answer: {n_abstain}" if n_abstain else "no answer: none", fontsize=fs, color=TEXT,
             va="center", ha="left")
    top.set_ylim(0, 1)
    top.set_yticks([])
    top.set_xticks([])
    top.xaxis.set_minor_locator(NullLocator())
    top.set_facecolor("#f4f4f4")
    for sp in top.spines.values():
        sp.set_visible(False)
    ticks = [0.03, 0.1, 0.3, 1, 3, 10, 30]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    yt = [0.1, 0.3, 1, 3, 10, 30, 100]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{t:g}" for t in yt])
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    top.set_title(title, fontsize=fs + 0.5, color=TEXT, loc="left", pad=3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#9c9c9c")
    ax.tick_params(colors=TEXT2, labelsize=fs, length=3)


def main_print():
    """results/figures/headline_print.png: the two scatter panels for print. Writes nothing else."""
    main_rows, other = load("main_fields_rows.csv"), load("other_sem_fast_bse_rows.csv")
    fs = 8.5
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT})
    fig = plt.figure(figsize=(6.8, 3.1), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.11, 1], hspace=0.04, wspace=0.06, left=0.08, right=0.99,
                          top=0.83, bottom=0.135)
    top_a, top_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_a = fig.add_subplot(gs[1, 0])
    ax_b = fig.add_subplot(gs[1, 1], sharey=ax_a)
    scatter_print(ax_a, top_a, main_rows, "(a) 12 held-out fields", fs)
    scatter_print(ax_b, top_b, other, "(b) Same fields, 3 other microscopes", fs)
    ax_a.set_ylabel("error of the fast reading (points)", fontsize=fs, color=TEXT)
    fig.text(0.535, 0.015, "spread of the three models on the fast scan (points)", fontsize=fs, color=TEXT,
             ha="center", va="bottom")
    plt.setp(ax_b.get_yticklabels(), visible=False)
    handles = [plt.Line2D([], [], ls="", marker=m, ms=7.5 if m != "o" else 7, mfc=c, mec="white", mew=0.8)
               for _, _, c, m, _ in OUTCOMES]
    labels = ["accepted from the fast scan", "slow scan taken, then accepted", "no answer"]
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=fs,
               handletextpad=0.2, columnspacing=1.0)
    fig.savefig(OUT / "headline_print.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "headline_print.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if "--print" in sys.argv[1:]:
        main_print()
        return
    main_rows, other = load("main_fields_rows.csv"), load("other_sem_fast_bse_rows.csv")
    ta, tb = totals(main_rows, "12 held-out fields"), totals(other, "35 fast scans, 3 other microscopes")
    pd.DataFrame([ta, tb]).to_csv(OUT / "headline_v2_numbers.csv", index=False, lineterminator="\n")

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT})
    fig = plt.figure(figsize=(7.6, 7.0), dpi=200)
    gs = fig.add_gridspec(1, 2, wspace=0.1, left=0.085, right=0.985, top=0.80, bottom=0.40)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharey=ax_a)
    note_a = (f"{ta['fast_more_than_5_off']} fast scans more than 5 points off: both\n"
              f"sent to the slow scan, then accepted within 1.7")
    note_b = (f"{tb['fast_more_than_5_off']} fast scans more than 5 points off: "
              f"{tb['bad_then_no_answer']} no answer,\n{tb['bad_accepted_after_slow']} accepted after the slow scan within 5")
    scatter(ax_a, main_rows, "(a) 12 fields of held-out specimens", note_a)
    scatter(ax_b, other, "(b) Same fields, 3 other microscopes", note_b)
    ax_a.set_ylabel("error of the fast reading (points)", fontsize=9, color=TEXT)
    plt.setp(ax_b.get_yticklabels(), visible=False)

    fig.suptitle("The spread of three models on the fast scan flags the bad readings",
                 fontsize=10.5, color=TEXT, x=0.012, ha="left", y=0.985, fontweight="bold")
    handles = [plt.Line2D([], [], ls="", marker=m, ms=7.5 if m != "o" else 7, mfc=c, mec="white", mew=0.8)
               for _, _, c, m, _ in OUTCOMES]
    fig.legend(handles, [t for _, t, *_ in OUTCOMES], loc="upper left", bbox_to_anchor=(0.002, 0.955),
               ncol=3, frameon=False, fontsize=8.5, handletextpad=0.2, columnspacing=0.9)

    ax_c = fig.add_axes([0.215, 0.075, 0.77, 0.205])
    rows = [
        ("(a)  always fast", 1.0, f"1 ×   {ta['wrong_always_fast']} of 12 wrong", BAR_OTHER),
        ("(a)  our rule", ta["beam_rule"], f"{ta['beam_rule']:g} ×   0 of 12 wrong, 12 of 12 answered", BLUE),
        ("(a)  always slow", ta["beam_always_slow"], f"{ta['beam_always_slow']:.0f} ×   0 of 12 wrong", BAR_OTHER),
        ("(b)  always fast", 1.0, f"1 ×   {tb['wrong_always_fast']} of 35 wrong", BAR_OTHER),
        ("(b)  our rule", tb["beam_rule"],
         f"{tb['beam_rule']:.1f} ×   0 of {tb['accepted_fast'] + tb['accepted_after_slow']} answers wrong, "
         f"{tb['no_answer']} no answer", BLUE),
        ("(b)  always slow", tb["beam_always_slow"], f"{tb['beam_always_slow']:.0f} ×   {tb['wrong_always_slow']} of 35 wrong",
         BAR_OTHER),
    ]
    ys = [5.4, 4.4, 3.4, 2.0, 1.0, 0.0]
    for y, (label, val, txt, colour) in zip(ys, rows):
        ax_c.barh(y, val, height=0.72, color=colour, zorder=2)
        ax_c.text(val + 0.4, y, txt, va="center", ha="left", fontsize=8.5, color=TEXT)
    ax_c.set_yticks(ys)
    ax_c.set_yticklabels([r[0] for r in rows], fontsize=8.5, color=TEXT)
    ax_c.set_xlim(0, 40)
    ax_c.set_xticks([0, 5, 10, 15, 20, 25])
    ax_c.set_ylim(-0.6, 6.0)
    ax_c.grid(True, axis="x", color=GRID, lw=0.6, zorder=0)
    ax_c.set_xlabel("beam used (dwell × pixels), in units of that set's fast scans",
                    fontsize=9, color=TEXT, loc="left")
    for sp in ("top", "right", "left"):
        ax_c.spines[sp].set_visible(False)
    ax_c.spines["bottom"].set_color("#9c9c9c")
    ax_c.tick_params(axis="x", colors=TEXT2, labelsize=8.5, length=3)
    ax_c.tick_params(axis="y", length=0)
    ax_c.set_title("Beam used, and answers more than 5 points off", fontsize=10, color=TEXT, loc="left", pad=4)

    fig.savefig(OUT / "headline_v2.png", dpi=200, facecolor="white")
    print("wrote", OUT / "headline_v2.png", "and", OUT / "headline_v2_numbers.csv")
    for t in (ta, tb):
        print(t)


if __name__ == "__main__":
    main()
