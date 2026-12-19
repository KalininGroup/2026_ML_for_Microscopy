"""Figures. Every number comes from a file in results/.

    python3 -P src/figures.py --results results/ --synth data/planted \
        --figdir figures/
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# dataviz reference palette, light mode, categorical slots in fixed order
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, GRID = "#191919", "#666666", "#d8d8d8"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "font.family": "DejaVu Sans",
})


def tidy(ax):
    ax.tick_params(length=0)
    ax.grid(axis="x", visible=False)


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def load(p):
    return list(csv.DictReader(open(p)))


def fig_monotone(res, synth, out):
    s = {r["image_id"]: r for r in load(os.path.join(res, "planted_mono_scores.csv"))}
    t = load(os.path.join(synth, "truth_mono.csv"))
    rep = json.load(open(os.path.join(res, "planted_battery.json")))
    fams = sorted({r["family"] for r in t})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 6.0 / 1.6 * 1.6 / 1.6 * 3.0))
    fig.set_size_inches(9.6, 6.0)
    for i, fam in enumerate(fams):
        lv = sorted({int(r["level"]) for r in t if r["family"] == fam})
        mu = [np.mean([f(s[r["image_id"]]["Q"]) for r in t
                       if r["family"] == fam and int(r["level"]) == L]) for L in lv]
        rho = rep["P1_monotone"][fam]["rho"]
        ax.plot(lv, mu, "-o", color=C[i], lw=2, ms=6)
        ax.annotate(f"{fam}  rho={rho:+.2f}", (lv[-1], mu[-1]), xytext=(6, 0),
                    textcoords="offset points", color=C[i], fontsize=8,
                    va="center")
        dd = [np.mean([f(r["dice_to_truth"]) for r in t
                       if r["family"] == fam and int(r["level"]) == L]) for L in lv]
        ax2.plot(dd, mu, "o", color=C[i], ms=6, label=fam)
    ax.set_xlabel("degradation level (0 = undegraded truth)")
    ax.set_ylabel("quality score Q (no ground truth used)")
    ax.set_title("Q against planted degradation, simulated images\n"
                 "mean over 3 base images per level, n = 15 per family",
                 fontsize=10, loc="left")
    ax.set_xticks(range(5))
    ax.set_xlim(-0.15, 5.6)
    tidy(ax)
    ax2.set_xlabel("Dice to planted truth (hidden from the method)")
    ax2.set_ylabel("quality score Q")
    ax2.set_title("Q against Dice to planted truth\n"
                  "simulated, n = 90 degraded masks", fontsize=10, loc="left")
    ax2.legend(fontsize=8, loc="upper left")
    tidy(ax2)
    fig.tight_layout()
    p = os.path.join(out, "fig1_monotonicity.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def fig_recovery(res, synth, out):
    rep = json.load(open(os.path.join(res, "planted_battery.json")))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.6))
    # left: Q by role, easy and hard tier
    for k, (tag, label) in enumerate([("recov", "easy tier\nlevels 2-4"),
                                      ("recovhard", "hard tier\nlevels 1-2")]):
        rows = load(os.path.join(res, f"planted_{tag}_scores.csv"))
        tr = {(r["image_id"], r["slot"]): r["role"]
              for r in load(os.path.join(synth, f"truth_{tag}.csv"))}
        pf = [f(r["Q"]) for r in rows if tr[(r["image_id"], r["slot"])] == "proofread"]
        md = [f(r["Q"]) for r in rows if tr[(r["image_id"], r["slot"])] != "proofread"]
        for j, (vals, name, col) in enumerate([(pf, "proofread", C[0]),
                                               (md, "model", C[1])]):
            x = k * 2.4 + j * 0.9
            ax.scatter(np.full(len(vals), x) + np.random.default_rng(j).normal(0, 0.07, len(vals)),
                       vals, s=10, color=col, alpha=0.6, lw=0,
                       label=name if k == 0 else None)
            ax.plot([x - 0.3, x + 0.3], [np.median(vals)] * 2, color=col, lw=2.5)
        ax.text(k * 2.4 + 0.45, 0.04, label, ha="center", fontsize=8, color=INK2)
    ax.set_xticks([])
    ax.set_xlim(-0.6, 4.0)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("quality score Q")
    ax.set_title("Q by candidate role, simulated data\n"
                 "n = 40 images per tier, 4 candidates each",
                 fontsize=10, loc="left")
    ax.legend(fontsize=8, loc="lower right", ncol=2,
              bbox_to_anchor=(1.0, -0.02))
    tidy(ax)
    # right: top-1 bars
    names, vals = [], []
    for tag, lab in [("P2_recovery", "planted easy"), ("P2b_recovery_hard", "planted hard")]:
        if tag in rep:
            names.append(f"{lab}\nn={rep[tag]['n_images']}")
            vals.append(rep[tag]["top1"])
    ev = os.path.join(res, "real_eval.json")
    if os.path.exists(ev):
        r = json.load(open(ev))
        names.append(f"real FIB-SEM\nn={r['method_Q']['n_images']}")
        vals.append(r["method_Q"]["top1"])
    y = np.arange(len(names))[::-1]
    ax2.barh(y, vals, height=0.42, color=C[0])
    ax2.axvline(0.25, color=C[5], lw=2)
    ax2.text(0.265, max(y) + 0.42, "chance 0.25", color=C[5], fontsize=8)
    for yy, v in zip(y, vals):
        ax2.text(v + 0.015, yy, f"{v:.3f}", va="center", fontsize=9, color=INK)
    ax2.set_yticks(y, names, fontsize=8)
    ax2.set_ylim(min(y) - 0.6, max(y) + 0.9)
    ax2.set_xlim(0, 1.12)
    ax2.set_xlabel("top-1 accuracy at naming the proofread mask")
    ax2.set_title("Identifying the proofread candidate",
                  fontsize=10, loc="left")
    ax2.tick_params(length=0)
    ax2.grid(axis="y", visible=False)
    fig.tight_layout()
    p = os.path.join(out, "fig2_recovery.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def fig_maps(res, synth, out, maps, root=None, real=False):
    """Image, a good and a bad candidate, and the suspicion map of the bad one."""
    import tifffile
    if real:
        rows = load(os.path.join(res, "real_maps_scores.csv"))
        tr = {(r["image_id"], r["slot"]): r["role"]
              for r in load(os.path.join(res, "real_roles.csv"))}
        synth = root
        tag = "real FIB-SEM"
    else:
        rows = load(os.path.join(res, "planted_recovhard_scores.csv"))
        tr = {(r["image_id"], r["slot"]): r["role"]
              for r in load(os.path.join(synth, "truth_recovhard.csv"))}
        tag = "simulated"
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(r["image_id"], []).append(r)
    iid = next((k for k in sorted(by)
                if tr[(k, max({r["slot"]: f(r["Q"]) for r in by[k]},
                              key=lambda s: f(
                                  [x for x in by[k] if x["slot"] == s][0]["Q"]
                              )))] == "proofread"), sorted(by)[0])
    rs = by[iid]
    qs = {r["slot"]: f(r["Q"]) for r in rs}
    best = max(qs, key=lambda s: qs[s])
    worst = min(qs, key=lambda s: qs[s])
    rec = {r["slot"]: r for r in rs}
    img = tifffile.imread(os.path.join(synth, rec[best]["image"]))
    mb = tifffile.imread(os.path.join(synth, rec[best]["label"]))
    mw = tifffile.imread(os.path.join(synth, rec[worst]["label"]))
    sus = np.load(os.path.join(maps, f"{iid}_{worst}.npy"))
    fig, axs = plt.subplots(2, 2, figsize=(8.0, 5.0))
    panels = [
        (img, "gray", f"SEM image ({tag})\n{iid}"),
        (mb, "viridis", f"best-ranked, slot {best}\nQ={qs[best]:.3f} "
                        f"({tr[(iid, best)]})"),
        (mw, "viridis", f"worst-ranked, slot {worst}\nQ={qs[worst]:.3f} "
                        f"({tr[(iid, worst)]})"),
        (sus, "magma", "suspicion map of the worst\nhigh = image does not support it"),
    ]
    for ax, (a, cm, ti) in zip(axs.ravel(), panels):
        im = ax.imshow(a, cmap=cm, interpolation="nearest")
        ax.set_title(ti, fontsize=8.5, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axs.ravel()[3], fraction=0.046, pad=0.03)
    fig.tight_layout()
    p = os.path.join(out, "fig3_suspicion_map.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def fig_components(res, out):
    """What each component contributes, and the baselines, on whatever
    evaluation files exist."""
    ev = os.path.join(res, "real_eval.json")
    sh = os.path.join(res, "selftesthard_eval.json")
    src = next((p for p in (ev, sh) if os.path.exists(p)), None)
    if src is None:
        print("no eval json, skipping fig4")
        return
    r = json.load(open(src))
    which = ("real FIB-SEM data" if src == ev
             else "planted hard tier, simulated data")
    order = ["bge", "cnr", "rca", "shp", "cons", "key_derived_always_best_slot"]
    nice = {"bge": "boundary gradient evidence",
            "cnr": "class contrast",
            "rca": "reverse classification",
            "shp": "shape and topology",
            "cons": "consensus agreement (secondary)",
            "key_derived_always_best_slot": "always the commonest slot"}
    items = [("Q (all four, equal weight)", r["method_Q"], C[0])]
    for k in order:
        b = r["baselines"].get(k)
        if b and b.get("top1") == b.get("top1"):
            items.append((nice[k], b, C[2] if k == "cons" else C[1]))
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.4, 5.6))
    y = np.arange(len(items))[::-1]
    ax.barh(y, [i[1]["top1"] for i in items], height=0.6,
            color=[i[2] for i in items])
    ax.axvline(0.25, color=C[5], lw=2)
    ax.text(0.265, max(y) + 0.55, "chance 0.25", color=C[5], fontsize=8)
    for yy, i in zip(y, items):
        ax.text(i[1]["top1"] + 0.012, yy, f"{i[1]['top1']:.3f}",
                va="center", fontsize=9)
    ax.set_yticks(y, [i[0] for i in items], fontsize=8.5)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(min(y) - 0.6, max(y) + 1.0)
    n = r["method_Q"]["n_images"]
    ax.set_xlabel("top-1 accuracy at naming the proofread mask")
    ax.set_title(f"Top-1 accuracy by score\n{which}, n = {n} images",
                 fontsize=10, loc="left")
    ax.tick_params(length=0)
    ax.grid(axis="y", visible=False)

    key = "spearman_Q_vs_dice_to_proofread"
    for yy, i in zip(y, items):          # same rows as the left panel
        if key not in i[1]:
            ax2.text(0.02, yy, "not defined for this score", va="center",
                     fontsize=8, color=INK2)
            continue
        v = i[1][key]
        ax2.barh([yy], [v], height=0.6, color=i[2])
        ax2.text(v + (0.012 if v >= 0 else -0.012), yy, f"{v:+.3f}",
                 va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax2.set_yticks(y, [i[0] for i in items], fontsize=8.5)
    vals2 = [i[1][key] for i in items if key in i[1]]
    ax2.set_xlim(min(0, min(vals2) - 0.18) if vals2 else 0, 1.05)
    ax2.axvline(0, color=INK2, lw=0.8)
    ax2.set_ylim(min(y) - 0.6, max(y) + 1.0)
    npairs = r["method_Q"].get("n_dice_pairs", 0)
    ax2.set_xlabel("Spearman rho of score against Dice to proofread\n"
                   "consensus is inflated here: it averages Dice to three "
                   "others, one of which is the proofread mask")
    ax2.set_title(f"Grading quality by score\n"
                  f"model candidates only, n = {npairs} pairs",
                  fontsize=10, loc="left")
    ax2.tick_params(length=0)
    ax2.grid(axis="y", visible=False)
    fig.tight_layout()
    p = os.path.join(out, "fig4_components.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--synth", required=True)
    ap.add_argument("--figdir", required=True)
    ap.add_argument("--maps", default="")
    ap.add_argument("--real-maps", default="")
    ap.add_argument("--real-root", default="")
    a = ap.parse_args()
    os.makedirs(a.figdir, exist_ok=True)
    fig_monotone(a.results, a.synth, a.figdir)
    fig_recovery(a.results, a.synth, a.figdir)
    if (a.real_maps and os.path.isdir(a.real_maps)
            and os.path.exists(os.path.join(a.results, "real_roles.csv"))):
        fig_maps(a.results, a.synth, a.figdir, a.real_maps,
                 root=a.real_root, real=True)
    elif a.maps and os.path.isdir(a.maps):
        fig_maps(a.results, a.synth, a.figdir, a.maps)
    fig_components(a.results, a.figdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
