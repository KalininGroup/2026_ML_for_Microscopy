"""Deterministic figure regeneration script for curated A4 outputs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path.cwd()
CURATED_RES = ROOT / "results" / "curated" / "a4"
CURATED_FIG = ROOT / "figures" / "curated" / "a4"


def _style():
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 200,
            "savefig.dpi": 200,
        }
    )


def plot_learning_curve():
    data = json.loads((CURATED_RES / "learning_curve.json").read_text())
    pts = data["curve"]
    ns = [p["n_parents"] for p in pts]
    s_dir = [p["direct_metrics"]["official"]["overall"] for p in pts]
    s_ridge = [p["ridge_reference_overall"] for p in pts]
    s_hard = [p["direct_metrics"]["official"]["hard"]["near"] for p in pts]
    dth_h = [p["direct_metrics"]["official"]["hard"]["mean_dtheta"] for p in pts]
    dep_h = [p["direct_metrics"]["official"]["hard"]["mean_deps"] for p in pts]
    cov = [p["class_coverage"]["seen_classes"] for p in pts]
    gen_s = [p["gen_seconds_cumulative"] for p in pts]
    fit_s = [p["fit_seconds"] for p in pts]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8), constrained_layout=True)

    # Panel A: Weighted S & Hard Near vs N
    ax = axes[0]
    ax.plot(ns, s_dir, "o-", color="#1b4f72", lw=2.2, ms=6, label="A4 Direct (nonlinear bottleneck)")
    ax.plot(ns, s_ridge, "s--", color="#7f8c8d", lw=1.6, ms=5, label="Linear primal ridge (PCA-112)")
    ax.plot(ns, s_hard, "^:", color="#c0392b", lw=1.8, ms=5.5, label="A4 Direct Hard near-hit rate")
    ax.axvline(data["n_locked"], color="#27ae60", ls="-.", lw=1.2, alpha=0.8, label=f"Locked N = {data['n_locked']:,}")
    for x, y in zip(ns, s_dir):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.8, color="#1b4f72")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels([f"{n:,}" for n in ns], rotation=20)
    ax.set_ylim(0.42, 1.05)
    ax.set_xlabel("Unique training parents N (log2 scale)")
    ax.set_ylabel("Near-hit rate (weighted S or Hard)")
    ax.set_title("A. Scaling on [12000, 12240) (n=240)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel B: Hard MAE (theta, eps) + class coverage
    ax = axes[1]
    l1 = ax.plot(ns, [v * 1000.0 for v in dth_h], "o-", color="#2874a6", lw=2.0, label="Hard mean |dtheta| (mdeg)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels([f"{n:,}" for n in ns], rotation=20)
    ax.set_xlabel("Unique training parents N")
    ax.set_ylabel("Hard mean |dtheta| (mdeg)", color="#2874a6")
    ax.tick_params(axis="y", labelcolor="#2874a6")
    ax.set_ylim(-1.0, 23.0)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    l2 = ax2.plot(ns, dep_h, "s--", color="#d35400", lw=1.8, label="Hard mean |deps| (units)")
    ax2.set_ylabel("Hard mean |deps| (dielectric units)", color="#d35400")
    ax2.tick_params(axis="y", labelcolor="#d35400")
    ax2.set_ylim(-0.05, 1.05)
    for x, c in zip(ns, cov):
        ax.annotate(f"{c}/86", (x, 21.0), ha="center", fontsize=7.5, color="#555555")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", frameon=True, framealpha=0.9)
    ax.set_title("B. Hard Material MAE & Class Coverage")

    # Panel C: Compute Cost (gen & fit time)
    ax = axes[2]
    x_pos = np.arange(len(ns))
    w = 0.38
    ax.bar(x_pos - w / 2, gen_s, width=w, color="#5dade2", label="Cumulative draw+feat gen (s)")
    ax.bar(x_pos + w / 2, fit_s, width=w, color="#1f618d", label="L-BFGS-B fit time (s)")
    for i, (g, f) in enumerate(zip(gen_s, fit_s)):
        ax.text(i - w / 2, g + 2.5, f"{g:.0f}s", ha="center", va="bottom", fontsize=7.5)
        ax.text(i + w / 2, f + 2.5, f"{f:.1f}s", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{n:,}" for n in ns], rotation=20)
    ax.set_xlabel("Unique training parents N")
    ax.set_ylabel("Wall time (seconds)")
    ax.set_ylim(0, max(gen_s) * 1.18)
    ax.set_title("C. Single-CPU Compute Cost (RSS <= 609 MiB)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    fig.suptitle(
        f"A4 Direct Nested Learning Curve (Run {data['id'][:12]}..., seed=31, n=80/level, cascade-v1)",
        fontsize=11,
        fontweight="bold",
    )
    out = CURATED_FIG / "learning_curve.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_tuning_comparison():
    # Ordered by canonical look 1..7
    order = [
        ("baseline/official", "L1: Baseline\n(official)"),
        ("a4/direct", "L2: Direct*\n(selected)"),
        ("a4/augmented", "L3: Augmented\n(alpha=0)"),
        ("a4/joint", "L4: Joint\n(alpha=0.5)"),
        ("a4/regression", "L5: Regression\n(continuous)"),
        ("a4/representation", "L6: No-PCA\n(diag)"),
        ("a4/repeat", "L7: Repeat\n(seed 73, diag)"),
    ]
    by_target = {}
    for p in sorted(CURATED_RES.glob("2026*.json")):
        rec = json.loads(p.read_text())
        by_target[rec["target"]] = rec

    labels, easy_n, med_n, hard_n, overall_s, hard_ex = [], [], [], [], [], []
    for spec, lbl in order:
        rec = by_target[spec]
        m = rec["outputs"][spec]["metrics"]
        labels.append(lbl)
        easy_n.append(m["easy"]["near"])
        med_n.append(m["medium"]["near"])
        hard_n.append(m["hard"]["near"])
        overall_s.append(m["overall"])
        hard_ex.append(m["hard"]["exact"])

    x = np.arange(len(order))
    w = 0.20
    fig, ax = plt.subplots(figsize=(11.5, 4.4), constrained_layout=True)

    b1 = ax.bar(x - 1.5 * w, easy_n, width=w, color="#85c1e9", label="Easy near (n=20)")
    b2 = ax.bar(x - 0.5 * w, med_n, width=w, color="#3498db", label="Medium near (n=20)")
    b3 = ax.bar(x + 0.5 * w, hard_n, width=w, color="#1b4f72", label="Hard near (n=20)")
    b4 = ax.bar(x + 1.5 * w, overall_s, width=w, color="#27ae60", edgecolor="#145a32", lw=0.8, label="Overall weighted S")

    ax.axhline(overall_s[0], color="#c0392b", ls="--", lw=1.2, alpha=0.85, label=f"Baseline S = {overall_s[0]:.3f}")
    ax.axhline(overall_s[0] + 0.02, color="#e67e22", ls=":", lw=1.2, alpha=0.9, label="Practical target (+0.020)")
    ax.axvline(4.5, color="#7f8c8d", ls="-.", lw=1.0, alpha=0.6)
    ax.text(2.5, 1.065, "Eligible Selection Roster (Looks 2–5)", ha="center", fontsize=8.8, color="#1b4f72", fontweight="bold")
    ax.text(5.5, 1.065, "Diagnostics Only", ha="center", fontsize=8.8, color="#555555", fontweight="bold")

    for i, (s_val, hex_val) in enumerate(zip(overall_s, hard_ex)):
        ax.text(x[i] + 1.5 * w, s_val + 0.012, f"{s_val:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#145a32")
        if i != 4:
            ax.text(x[i] + 0.5 * w, hard_n[i] - 0.075, f"ex\n{hex_val:.2f}", ha="center", va="center", fontsize=7.0, color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.13)
    ax.set_ylabel("Near-hit rate / Weighted score S")
    ax.set_title(
        "Canonical Synthetic Tuning Split Comparison (n=60, 20/level, inputs_sha256=569d37a6..., 7/7 looks complete)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.legend(loc="lower left", ncol=3, frameon=True, framealpha=0.94)

    out = CURATED_FIG / "tuning_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_diagnostics_panel():
    d = json.loads((CURATED_RES / "diagnostics.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), constrained_layout=True)

    # Panel A: H2/H3 Measurement Robustness across stress conditions
    ax = axes[0, 0]
    stress_keys = [
        ("identity", "Identity\n(clean)"),
        ("b_pos0p75_oor", "Gate shift\n+0.75 V"),
        ("a_neg0p045_oor", "Stretch\n-4.5%"),
        ("d_pos0p75_oor", "Bias shift\n+0.75 mV"),
        ("combined_oor", "Combined\nOOR"),
        ("res_blur", "Blur\n1.5mV/0.8V"),
        ("narrow_21V", "Support\n|Vg|<=21V"),
        ("oneside_pos_artificial", "One-side*\nVg>=0"),
    ]
    xs = np.arange(len(stress_keys))
    w = 0.26
    rob = d["robustness_h2_h3"]
    for idx, (m, col, lbl) in enumerate([
        ("direct", "#1b4f72", "Direct"),
        ("augmented", "#2e86c1", "Augmented (alpha=0)"),
        ("joint", "#16a085", "Joint (alpha=0.5)"),
    ]):
        vals = [rob[k][m]["overall"] for k, _ in stress_keys]
        ax.bar(xs + (idx - 1) * w, vals, width=w, color=col, label=lbl)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in stress_keys], fontsize=7.2)
    ax.set_ylim(0.80, 1.02)
    ax.set_ylabel("Weighted near-hit rate S")
    ax.set_title("A. H2/H3 Measurement Perturbation & Support Stress (n=240)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Panel B: Joint auxiliary (b, a, d) recovery on unfamiliar combined OOR pairs
    ax = axes[0, 1]
    aux = d["aux_diag_240"]["unfamiliar_combined_oor"]
    coords = [
        ("b_V", "Gate offset b (norm by 0.6 V)", 0.6, "#1f618d"),
        ("a_stretch", "Gate stretch a (norm by 0.04)", 0.04, "#d35400"),
        ("d_mV", "Bias shift d (norm by 0.75 mV)", 0.75, "#16a085"),
    ]
    ax.plot([-1.15, 1.15], [-1.15, 1.15], "k--", lw=1.0, alpha=0.6, label="Ideal y = x")
    for key, lbl, norm, col in coords:
        t_vals = np.asarray(aux[key]["true_sample"]) / norm
        p_vals = np.asarray(aux[key]["pred_sample"]) / norm
        r2 = aux[key]["r2"]
        ax.scatter(t_vals, p_vals, s=12, alpha=0.55, color=col, label=f"{lbl} (R2={r2:.3f})")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_xlabel("True applied perturbation (normalized to OOR bound)")
    ax.set_ylabel("Auxiliary head prediction (normalized)")
    ax.set_title("B. Joint Head Auxiliary Shift Recovery on Unfamiliar OOR Pairs")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)

    # Panel C: Calibration Reliability Diagram (Direct Clean vs Combined OOR)
    ax = axes[1, 0]
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect calibration")
    for key, col, mk, lbl in [
        ("direct_clean", "#1b4f72", "o", f"Direct clean (NLL={d['uncertainty_audit']['direct_clean']['nll_calibrated']:.3f}, ECE={d['uncertainty_audit']['direct_clean']['ece_exact']:.3f})"),
        ("direct_combined_oor", "#c0392b", "s", f"Direct OOR shift (NLL={d['uncertainty_audit']['direct_combined_oor']['nll_calibrated']:.3f}, ECE={d['uncertainty_audit']['direct_combined_oor']['ece_exact']:.3f})"),
        ("joint_combined_oor", "#16a085", "^", f"Joint OOR shift (NLL={d['uncertainty_audit']['joint_combined_oor']['nll_calibrated']:.3f}, ECE={d['uncertainty_audit']['joint_combined_oor']['ece_exact']:.3f})"),
    ]:
        bins = [b for b in d["uncertainty_audit"][key]["reliability_10bin"] if b["count"] > 0]
        mc = [b["mean_conf"] for b in bins]
        ea = [b["exact_acc"] for b in bins]
        sizes = [max(18, min(140, b["count"] * 0.6)) for b in bins]
        ax.plot(mc, ea, "-", color=col, lw=1.3, alpha=0.75)
        ax.scatter(mc, ea, s=sizes, color=col, marker=mk, alpha=0.85, label=lbl)
    ax.set_xlim(0.25, 1.03)
    ax.set_ylim(-0.05, 1.06)
    ax.set_xlabel("Temperature-calibrated top-1 confidence (marker size ~ bin count)")
    ax.set_ylabel("Empirical exact accuracy")
    ax.set_title("C. Reliability Diagram (T fitted on disjoint [24000, 24240))")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel D: Negative Control, H4 Unseen Angle Interpolation & Profile Transfer
    ax = axes[1, 1]
    items = [
        ("Perm N=120\n(neg ctrl)", d["permutation_control"]["permuted_direct_N120"]["official"]["overall"], "#95a5a6"),
        ("Perm N=4128\n(neg ctrl)", d["permutation_control"]["permuted_direct_N4128"]["official"]["overall"], "#7f8c8d"),
        ("H4 Const\n(1.06 deg)", d["h4_interpolation"]["training_only_constant"]["unweighted_near"], "#e67e22"),
        ("H4 Held-out\nReg (1.06 deg)", d["h4_interpolation"]["heldout_angle_regressor"]["unweighted_near"], "#27ae60"),
        ("Baseline\n[36k,36240)", d["head_to_head_240"]["baseline_official"]["official"]["overall"], "#c0392b"),
        ("No-Mixed\n-> Mixed", d["profile_transfer"]["direct_without_mixed"]["official"]["overall"], "#8e44ad"),
        ("A4 Direct\n[36k,36240)", d["head_to_head_240"]["direct"]["official"]["overall"], "#1b4f72"),
    ]
    xp = np.arange(len(items))
    bars = ax.bar(xp, [v for _, v, _ in items], color=[c for _, _, c in items], width=0.62)
    for bar, (_, val, _) in zip(bars, items):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.018, f"{val:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for lbl, _, _ in items], fontsize=7.6)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Near-hit rate (S or slice rate)")
    ax.set_title("D. Controls, H4 Unseen 1.06 deg Interpolation & Profile Transfer")

    fig.suptitle(
        f"Post-Selection Training-Only Diagnostics on [36000, 36240) (Run {d['id'][:12]}..., n=240, 0 exclusions)",
        fontsize=11.5,
        fontweight="bold",
    )
    out = CURATED_FIG / "diagnostics_panel.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    _style()
    CURATED_FIG.mkdir(parents=True, exist_ok=True)
    paths = [plot_learning_curve(), plot_tuning_comparison(), plot_diagnostics_panel()]
    for p in paths:
        print(f"Wrote {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
