"""Build the figures from results/. Every number plotted comes from a results file."""
from __future__ import annotations

import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import micro_reg as mr  # noqa: E402

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")

# brand-neutral, colour-blind-safe categorical palette; grey = reference
INK = "#1f2430"
GREY = "#9aa0ab"
BLUE = "#3b6ea5"
ORANGE = "#d1744f"
GREEN = "#4f8a5b"
PURPLE = "#7a5c9e"
RED = "#b4454a"

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 150,
    "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
})


def load_rows():
    p = os.path.join(RES, "plants.csv")
    if not os.path.exists(p):
        return []
    with open(p) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("corner_rmse_px", "psr", "margin", "quad_rms_px", "snr",
                  "theta_err_deg", "scale_rel_err", "seconds", "crop_bp_std"):
            if k in r:
                try:
                    r[k] = float(r[k])
                except (ValueError, TypeError):
                    r[k] = float("nan")
    return rows


def jload(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def fig1_data():
    """The modality gap: three views of the same slab at three pixel sizes."""
    import run_real as rr
    slab = "15"
    mos, mosm, _ = rr.load_mosaic(slab)
    et, etm, _ = rr.load_et(slab)
    tp, tpm, _, vox = rr.load_tomo_proj(slab)
    # The mosaic pixel size is deliberately NOT annotated here: the only estimate
    # of it comes from a registration this entry reports as unreliable.
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.4))
    for a, im, t in zip(
        ax, [mos, tp, et],
        [f"cryoSXT mosaic (large field)\n{mos.shape[1]}x{mos.shape[0]} working px, "
         f"pixel size not recorded",
         f"cryoSXT tomogram, central third\n{tp.shape[1]}x{tp.shape[0]} px, "
         f"{vox / 10:.0f} nm voxel (header)",
         f"cryoET SearchMap (small field)\n{et.shape[1]}x{et.shape[0]} working px"],
    ):
        v = im[np.isfinite(im)]
        lo, hi = np.percentile(v, [1, 99])
        a.imshow(im, cmap="gray", vmin=lo, vmax=hi)
        a.set_title(t, fontsize=8)
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
    fig.suptitle("Slab 15: the same specimen in two modalities and at three scales",
                 fontsize=10, y=1.02)
    fig.savefig(os.path.join(FIG, "fig1_data.png"))
    plt.close(fig)


def load_trans():
    p = os.path.join(RES, "translation.csv")
    if not os.path.exists(p):
        return []
    with open(p) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("corner_rmse_px", "psr", "quad_rms_px", "score", "snr", "dtheta"):
            r[k] = float(r[k])
    return rows


def fig2_translation(tr):
    """The main result: localisation accuracy once the pose is approximately known."""
    fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.1),
                           gridspec_kw={"width_ratios": [1.75, 1]})
    order = [("P0_none", "no contrast\nchange", BLUE),
             ("P0_gamma", "gamma 2.5", BLUE),
             ("P0_invert", "contrast\ninverted", BLUE),
             ("P0_nonmonotonic", "non-monotonic\n(hardest)", BLUE),
             ("P0_partial_fov", "45% field\nof view", GREEN),
             ("P0_snr", "SNR 8 to 0.4", GREEN),
             ("P0_ablation_gradmag", "ablation:\ngradient mag.", ORANGE),
             ("P0_ablation_intensity", "ablation:\nraw intensity", ORANGE),
             ("C1_scrambled", "scrambled", RED),
             ("C2_pure_noise", "pure noise", RED),
             ("C3_wrong_pair", "wrong slab", RED)]
    pos, labs = [], []
    for i, (k, lab, c) in enumerate(order):
        v = [r["corner_rmse_px"] for r in tr if r["kind"] == k]
        if not v:
            continue
        x = len(pos)
        rng = np.random.default_rng(i)
        ax[0].scatter(x + (rng.random(len(v)) - 0.5) * 0.34, np.maximum(v, 0.05),
                      s=13, color=c, alpha=0.75, edgecolors="none")
        ax[0].plot([x - 0.3, x + 0.3], [np.median(v)] * 2, color=INK, lw=1.8)
        pos.append(x)
        labs.append(f"{lab} (n={len(v)})")
    ax[0].set_yscale("log")
    ax[0].axhline(2.0, color=GREY, ls="--", lw=1)
    ax[0].text(0.02, 2.4, "2 px", fontsize=7, color=GREY)
    ax[0].set_xticks(pos)
    ax[0].set_xticklabels([l.replace("\n", " ") for l in labs], fontsize=6.5,
                          rotation=38, ha="right", rotation_mode="anchor")
    ax[0].set_ylabel("corner RMS error (fixed px, log)")
    ax[0].set_title("Cross-modal localisation with the pose known\n"
                    "blue = method, orange = ablation, red = corruption control",
                    fontsize=8.5)

    # how good must the handed-in pose be?
    xs, ys, es = [], [], []
    for k, d in [("P0_nonmonotonic", 0.0), ("P0_pose_err_2deg", 2.0),
                 ("P0_pose_err_5deg", 5.0), ("P0_pose_err_10deg", 10.0)]:
        v = [r["corner_rmse_px"] for r in tr if r["kind"] == k]
        if v:
            xs.append(d)
            ys.append(np.median(v))
            es.append((np.percentile(v, 25), np.percentile(v, 75)))
    if xs:
        ax[1].plot(xs, ys, "o-", color=BLUE, ms=5, lw=1.4)
        ax[1].fill_between(xs, [e[0] for e in es], [e[1] for e in es],
                           color=BLUE, alpha=0.18, lw=0)
        ax[1].set_yscale("log")
        ax[1].axhline(2.0, color=GREY, ls="--", lw=1)
        n_ = len([r for r in tr if r["kind"] == "P0_pose_err_2deg"])
        ax[1].set_xlabel("error in the rotation handed to the method (deg)")
        ax[1].set_ylabel("corner RMS error (px, log)")
        ax[1].set_title(f"How good the pose prior must be\n"
                        f"(median and inter-quartile range, n = {n_} per point)",
                        fontsize=8.5)
    fig.savefig(os.path.join(FIG, "fig2_translation.png"))
    plt.close(fig)


def fig3_reliability(tr):
    """Confidence: which statistic predicts whether a registration is correct."""
    rel = jload("reliability.json")
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.6),
                           gridspec_kw={"width_ratios": [1.45, 1]})
    use = [r for r in tr if r["descriptor"] == "mind" and r["dtheta"] == 0.0]
    good = [r for r in use if r["corner_rmse_px"] <= 2.0]
    bad = [r for r in use if r["corner_rmse_px"] > 2.0]
    ax[0].scatter([r["score"] for r in bad], [r["psr"] for r in bad], s=14,
                  color=RED, alpha=0.7, edgecolors="none",
                  label=f"wrong, error > 2 px (n={len(bad)})")
    ax[0].scatter([r["score"] for r in good], [r["psr"] for r in good], s=14,
                  color=BLUE, alpha=0.7, edgecolors="none",
                  label=f"correct, error <= 2 px (n={len(good)})")
    ax[0].axhline(mr.PSR_MIN, color=INK, ls="--", lw=1.2)
    n_ok = sum(1 for r in use if r["psr"] >= mr.PSR_MIN)
    n_ok_good = sum(1 for r in good if r["psr"] >= mr.PSR_MIN)
    ax[0].text(ax[0].get_xlim()[0], mr.PSR_MIN + 0.12,
               f" frozen PSR floor {mr.PSR_MIN}: {n_ok}/{len(use)} reach it, "
               f"{n_ok_good} of them correct", fontsize=6.5, color=INK)
    ax[0].set_xlabel("masked NCC peak value")
    ax[0].set_ylabel("peak-to-sidelobe ratio")
    ax[0].set_title("Two confidence statistics vs the truth", fontsize=8.5)
    ax[0].legend(fontsize=6.5, frameon=False, loc="lower right")

    if rel:
        names = [("score_auc", "masked NCC\npeak value"),
                 ("psr_auc", "peak-to-\nsidelobe ratio"),
                 ("quad_rms_auc", "quadrant\nconsistency")]
        vals = [rel["separation"][k] for k, _ in names]
        ax[1].bar(range(len(vals)), vals,
                  color=[BLUE if v >= 0.8 else (GREEN if v >= 0.65 else GREY)
                         for v in vals])
        for i, v in enumerate(vals):
            ax[1].text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
        ax[1].axhline(0.5, color=INK, ls="--", lw=1)
        ax[1].text(len(vals) - 0.5, 0.52, "chance", fontsize=7, ha="right")
        ax[1].set_xticks(range(len(vals)))
        ax[1].set_xticklabels([n for _, n in names], fontsize=7)
        ax[1].set_ylim(0.4, 1.0)
        ax[1].set_ylabel("AUC: does it predict a correct registration?")
        ax[1].set_title(f"Ranking power (n = {rel['n_total']})\n"
                        f"the frozen rule itself passes none", fontsize=8.5)
    fig.savefig(os.path.join(FIG, "fig3_reliability.png"))
    plt.close(fig)


def fig4_real():
    """What the method returns on the real pairs, and the independent checks."""
    real = jload("real_pairs.json")
    cross = jload("crossslab.json")
    base = jload("baseline_mi.json")
    if not real:
        return
    slabs = list(real["slabs"])
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.2))

    # panel 1: reliability of each real registration
    keys = [("A_tomo_to_mosaic", "SXT tomo -> SXT mosaic\n(same modality)", GREEN),
            ("B_et_to_mosaic", "cryoET -> SXT mosaic\n(cross-modal)", BLUE),
            ("C_et_to_tomo", "cryoET -> SXT tomo\n(cross-modal)", ORANGE)]
    w = 0.26
    for i, (k, lab, c) in enumerate(keys):
        vals = [real["slabs"][s][k]["psr"] for s in slabs]
        ax[0].bar(np.arange(len(slabs)) + (i - 1) * w, vals, w, color=c, label=lab)
    ax[0].axhline(mr.PSR_MIN, color=INK, ls="--", lw=1)
    ax[0].text(len(slabs) - 0.6, mr.PSR_MIN + 0.15, "PASS threshold", fontsize=6.5,
               ha="right")
    ax[0].set_xticks(np.arange(len(slabs)))
    ax[0].set_xticklabels([f"slab {s}" for s in slabs])
    ax[0].set_ylabel("peak-to-sidelobe ratio")
    ax[0].set_title(f"Real pairs, n = {len(slabs)} slabs", fontsize=9)
    ax[0].set_ylim(0, max(9.0, ax[0].get_ylim()[1]))
    ax[0].legend(fontsize=5.5, frameon=False, loc="upper left", ncol=1)

    # panel 2: descriptor ablation on the hard pair
    abl = [("B_et_to_mosaic", "MIND", BLUE),
           ("B_ablation_gradmag", "gradient mag.", ORANGE),
           ("B_ablation_intensity", "raw intensity", GREY)]
    for i, (k, lab, c) in enumerate(abl):
        if k not in real["slabs"][slabs[0]]:
            continue
        vals = [real["slabs"][s][k]["psr"] for s in slabs]
        ax[1].bar(np.arange(len(slabs)) + (i - 1) * w, vals, w, color=c, label=lab)
    ax[1].axhline(mr.PSR_MIN, color=INK, ls="--", lw=1)
    ax[1].set_xticks(np.arange(len(slabs)))
    ax[1].set_xticklabels([f"slab {s}" for s in slabs])
    ax[1].set_ylabel("peak-to-sidelobe ratio")
    ax[1].set_title("Descriptor ablation, cryoET -> cryoSXT\n"
                    "(all nine registrations fail; the ordering does not\n"
                    "reproduce the planted result)", fontsize=8)
    ax[1].set_ylim(0, max(9.0, ax[1].get_ylim()[1]))
    ax[1].legend(fontsize=6.5, frameon=False, loc="upper left")

    # panel 3: cross-slab score matrix
    if cross:
        M = np.zeros((len(slabs), len(slabs)))
        for i, a_ in enumerate(slabs):
            for j, b_ in enumerate(slabs):
                M[i, j] = cross["matrix"][f"et{a_}_mosaic{b_}"]["psr"]
        im = ax[2].imshow(M, cmap="BuPu")
        for i in range(len(slabs)):
            for j in range(len(slabs)):
                ax[2].text(j, i, f"{M[i, j]:.1f}", ha="center", va="center",
                           fontsize=7,
                           color="white" if M[i, j] > M.mean() else INK)
        ax[2].set_xticks(range(len(slabs)))
        ax[2].set_xticklabels([f"mosaic {s}" for s in slabs], fontsize=7)
        ax[2].set_yticks(range(len(slabs)))
        ax[2].set_yticklabels([f"ET {s}" for s in slabs], fontsize=7)
        ax[2].set_title(f"Cross-slab PSR (n = {cross['n_cells']} cells)\n"
                        f"diagonal wins {cross['diagonal_wins']}/"
                        f"{cross['n_rows']} rows", fontsize=9)
        ax[2].grid(False)
        fig.colorbar(im, ax=ax[2], fraction=0.046)
    fig.savefig(os.path.join(FIG, "fig4_real.png"))
    plt.close(fig)
    if base:
        print("baseline MI present:",
              {s: base["slabs"][s]["best_mattes_mi"] for s in base["slabs"]})


def main():
    os.makedirs(FIG, exist_ok=True)
    rows = load_rows()
    tr = load_trans()
    made = []
    for name, fn in [("fig2_translation", lambda: fig2_translation(tr)),
                     ("fig3_reliability", lambda: fig3_reliability(tr)),
                     ("fig1_data", fig1_data),
                     ("fig4_real", fig4_real)]:
        try:
            fn()
            made.append(name)
        except Exception as e:  # noqa: BLE001
            print(f"  skipped {name}: {e}")
    print("figures written:", made,
          f"(n translation rows = {len(tr)}, n plant rows = {len(rows)})")


if __name__ == "__main__":
    main()
