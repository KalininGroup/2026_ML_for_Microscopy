"""Summary figures: every estimate on one axis (fig17) and the pipeline (fig18).

Reads the results/*.json files written by the other scripts.
Usage: python src/evidence.py <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ORANGE, BLUE, GREEN, GREY = "#E07B39", "#3B6FB6", "#3A9A5B", "0.45"
H_SI = 0.85          # Si height above its neighbours (MACE)


def load(out, name):
    return json.loads((out / "results" / name).read_text())


def to3d(L, e=0.0):
    r = np.hypot(L, H_SI); return r, e * L / r


def forest(out):
    tw = load(out, "twin_check.json"); bond = load(out, "bond.json"); mace = load(out, "mace_si_graphene.json")
    bulk = load(out, "bulk_check.json"); ph = load(out, "si_phonons.json"); ks = load(out, "mace_ks.json")
    val = load(out, "image_fit_validation.json"); af = load(out, "atom_finder_eval_v2.json")["real"]
    prov = (bond["P"]["Si_C_all_A"], bond["P"]["Si_C_all_err_A"])
    gaus = (tw["gaussian_fits"]["real_corrected_A"], tw["gaussian_fits"]["real_err_A"])
    pix = (tw["pixel_fit"]["real_corrected_A"], tw["pixel_fit"]["real_err_A"])
    unet = (af["sic_corrected"], af["sic_corrected_err"])
    meas = np.array([prov[0], gaus[0], pix[0], unet[0]])
    cons = (float(meas.mean()), float(meas.std(ddof=1)))
    mace_proj = 1.591
    rows_a = [("provided coordinates (labelling network)", *prov, GREY),
              ("our per-atom fits, twin-corrected", *gaus, BLUE),
              ("our pixel-level fit (ML), twin-corrected", *pix, BLUE),
              ("our U-Net atom finder (ML), twin-corrected", *unet, BLUE),
              ("pixel fit on abTEM test images (truth 1.591)", val["fit_L1_A"], val["fit_L1_err_A"], GREEN),
              ("MACE-MP-0 simulation", mace_proj, 0, GREEN)]
    r_cons, e_cons = to3d(*cons)
    rows_b = [("this work (consensus of 4 measurements)", r_cons, e_cons, ORANGE),
              ("MACE-MP-0", 1.804, 0, GREEN),
              ("DFT (Nosraty-Alamdary 2017)", 1.762, 0, GREEN),
              ("Hofer 2018 theory", 1.74, 0, GREEN),
              ("Hofer 2018 experiment", 1.68, 0.07, GREY)]
    def pct(a, b): return 100 * (a / b - 1)
    rows_c = [("C–C stiffness in graphene vs DFT Morse", pct(ks["k_CC_MACE"], 43.8)),
              ("Si–C stretch stiffness, bulk SiC vs experiment", pct(bulk["SiC"]["k_bond_MACE_eV_A2"], bulk["SiC"]["k_bond_exp_eV_A2"])),
              ("C–C stretch stiffness, diamond vs experiment", pct(bulk["diamond"]["k_bond_MACE_eV_A2"], bulk["diamond"]["k_bond_exp_eV_A2"])),
              ("Si vibration vs vibrational EELS (55 meV)", pct(ph["Si_inplane_peak_calibrated_meV"], ph["reference_DFT_vEELS_meV"])),
              ("3D Si–C length vs DFT", pct(r_cons, 1.762))]

    fig, axs = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.0]))
    for ax, rows, title, xl in ((axs[0], rows_a, "A  projected Si–C length (top view)", "Å"),
                                (axs[1], rows_b, "B  true 3D Si–C length (r_eq)", "Å")):
        y = np.arange(len(rows))[::-1]
        for yi, (lab, v, e, c) in zip(y, rows):
            ax.errorbar(v, yi, xerr=e if e else None, fmt="o", color=c, ms=8, capsize=4, lw=2)
        ax.set_yticks(y, [r[0] for r in rows], fontsize=9); ax.set_xlabel(xl); ax.set_title(title, fontsize=11, loc="left")
        ax.grid(axis="x", alpha=0.3)
    axs[0].axvspan(cons[0] - cons[1], cons[0] + cons[1], color=ORANGE, alpha=0.15, lw=0)
    axs[0].axvline(cons[0], color=ORANGE, lw=1.5, label=f"consensus {cons[0]:.3f} ± {cons[1]:.3f} Å")
    axs[0].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    axs[1].axvspan(r_cons - e_cons, r_cons + e_cons, color=ORANGE, alpha=0.15, lw=0)
    axs[1].set_xlabel(f"Å   (this work: r_eq = {r_cons:.2f} ± {e_cons:.2f} Å, Si 0.85 Å above neighbours)")
    ax = axs[2]; y = np.arange(len(rows_c))[::-1]
    vals = [r[1] for r in rows_c]
    ax.barh(y, vals, color=[GREEN if abs(v) < 5 else BLUE for v in vals], height=0.55)
    for yi, v in zip(y, vals):
        ax.text(v + (0.3 if v >= 0 else -0.3), yi, f"{v:+.1f}%", va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax.axvline(0, color="0.2", lw=1); ax.axvspan(-5, 5, color=GREEN, alpha=0.08)
    ax.set_yticks(y, [r[0] for r in rows_c], fontsize=9); ax.set_xlim(-9, 9)
    ax.set_xlabel("deviation from reference (%)"); ax.set_title("C  MACE and result vs references", fontsize=11, loc="left")
    fig.suptitle("Si–C force law: U(r) = ½ k (r − r_eq)²   ·   every estimate and check on one page", fontsize=13)
    fig.tight_layout(); fig.savefig(out / "figures" / "fig17_evidence.png", dpi=150); plt.close(fig)
    res = dict(projected_consensus_A=cons, r_eq_consensus_A=[float(r_cons), float(e_cons)],
               rows_projected=[r[:3] for r in rows_a], rows_3d=[r[:3] for r in rows_b], checks_pct=rows_c)
    (out / "results" / "evidence.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=2, default=float))


def pipeline(out):
    stages = [("Data", "50-frame STEM movie\n+ provided labels", GREY),
              ("Audit", "noise budget · label audit\n(fluctuations unusable;\nlabels miss edge atoms)", BLUE),
              ("Measure", "average push · per-atom fits\npixel-level fit (ML,\ngradient descent)", ORANGE),
              ("Model", "MACE-MP-0 stiffness\n+ height · abTEM\nimage physics", GREEN),
              ("Force law", "U = ½ k (r − r_eq)²\nSi–C bond", ORANGE),
              ("Verify", "synthetic & twin movies\nbulk SiC/diamond\nvibrations · literature", BLUE)]
    fig, ax = plt.subplots(figsize=(16, 3.2)); ax.axis("off"); ax.set_xlim(0, 16); ax.set_ylim(-0.6, 3.2)
    w, h, gap = 2.3, 2.2, 0.36
    for i, (t, body, c) in enumerate(stages):
        x = 0.2 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.5), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=c, alpha=0.15, ec=c, lw=2))
        ax.text(x + w / 2, 2.35, t, ha="center", va="center", fontsize=13, weight="bold", color="0.15")
        ax.text(x + w / 2, 1.35, body, ha="center", va="center", fontsize=9.5, color="0.15")
        if i < len(stages) - 1:
            ax.annotate("", xy=(x + w + gap - 0.03, 1.6), xytext=(x + w + 0.03, 1.6),
                        arrowprops=dict(arrowstyle="-|>", color="0.3", lw=1.8))
    ax.annotate("", xy=(0.2 + 2 * (w + gap) + w / 2, 0.45), xytext=(0.2 + 5 * (w + gap) + w / 2, 0.45),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.5, ls="--", connectionstyle="arc3,rad=-0.12"))
    ax.text(0.2 + 3.5 * (w + gap) + w / 2, -0.45, "twin movie measures each method's bias → corrected measurements",
            ha="center", fontsize=9, color=BLUE)
    fig.savefig(out / "figures" / "fig18_pipeline.png", dpi=150, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    o = Path(sys.argv[1]); forest(o); pipeline(o)
