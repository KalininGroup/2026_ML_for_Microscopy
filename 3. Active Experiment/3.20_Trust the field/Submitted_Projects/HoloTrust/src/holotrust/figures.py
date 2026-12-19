"""Figures and headline numbers for the report (run after evaluate/diagnose/experimental).

    python -m holotrust.figures --outputs outputs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from holo_challenge.core import measurement, reconstruct
from .decide import FROZEN, analyse_pair, combined_maps, decide
from .evaluate import bootstrap_ci
from .noise import pair_budget
from .twin import simulate_scene
from holo_challenge.synthetic import simulate

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GRAY, LIGHTGRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#bdbdbd"
YELLOW = "#f2a600"
POLICY_STYLE = {
    "always_4": ("Fixed 4 pairs", LIGHTGRAY),
    "always_16": ("Fixed 16 pairs", GRAY),
    "quality_gate": ("Starter quality gate", ORANGE),
    "gate_unadjusted_futility": ("Gate, unadj. looks + futility*", YELLOW),
    "holotrust": ("HoloTrust", BLUE),
    "gate_unadjusted_futility_refcheck": ("Gate + futility* + ref. check", "#ee7fac"),
    "holotrust_refcheck": ("HoloTrust + ref. check", AQUA),
}
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "legend.frameon": False,
    }
)


def synthetic_calibration(seeds=(1, 2, 3), pairs=48):
    rows = []
    for counts, vis in [(5, 0.35), (15, 0.2), (15, 0.35), (50, 0.2), (50, 0.35), (200, 0.35), (200, 0.5), (1000, 0.35)]:
        for s in seeds:
            o, r, _ = simulate(700 + s, counts=counts, visibility=vis, pairs=pairs)
            ms = [measurement(reconstruct(a, b).phase) for a, b in zip(o, r)]
            pred = np.mean([pair_budget(a, b, n_boot=24, seed=i).sigma_measurement for i, (a, b) in enumerate(zip(o[:4], r[:4]))])
            rows.append({"counts": counts, "visibility": vis, "seed": s, "observed": float(np.std(ms, ddof=1)), "predicted": float(pred)})
    return pd.DataFrame(rows)


def fig_calibration(cal, vac, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), layout="constrained")
    ax = axes[0]
    ax.scatter(cal.predicted, cal.observed, s=36, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
    lim = [0.004, 0.2]
    ax.plot(lim, lim, color=INK2, lw=1, ls="--")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Predicted from ONE pair (rad)", ylabel="Observed sd over 48 repeats (rad)")
    r = cal.observed / cal.predicted
    ax.set_title("Synthetic: noise budget vs repeat scatter")
    ax.text(0.04, 0.92, f"observed / predicted = {np.median(r):.2f} (median)\nrange {r.min():.2f}-{r.max():.2f}, n={len(r)}", transform=ax.transAxes, color=INK, va="top")
    ax = axes[1]
    for det, mk in (("counting", "o"), ("linear", "s")):
        d = vac[vac.detector == det]
        ax.scatter(d.predicted_sd_rad, d.observed_sd_rad, marker=mk, s=36, color=BLUE if det == "counting" else AQUA, edgecolor="white", linewidth=1, zorder=3, label=f"{det} detector: spectral noise floor")
        ax.scatter(d.naive_poisson_predicted_sd_rad, d.observed_sd_rad, marker=mk, s=30, facecolor="none", edgecolor=GRAY, linewidth=1, zorder=2, label=f"{det}: naive Poisson (gain 1)")
    lim = [0.0015, 0.4]
    ax.plot(lim, lim, color=INK2, lw=1, ls="--")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Predicted from the pair itself (rad)", ylabel="Observed block scatter (rad)")
    ax.set_title("Real vacuum holograms (38 pairs)")
    rr = vac.ratio_observed_to_predicted
    ax.text(0.04, 0.92, f"observed / predicted = {np.median(rr):.2f} (median)\n100x exposure range, no calibration", transform=ax.transAxes, color=INK, va="top")
    ax.legend(loc="lower right", fontsize=7.5)
    fig.savefig(out / "fig1_noise_budget_calibration.png", dpi=170)
    plt.close(fig)


def fig_policies(test, out):
    from .evaluate import summarise

    s = summarise(test)
    pols = list(POLICY_STYLE)
    metrics = [
        ("good_accept_fraction", "Correct accepts\n(fraction of scenes)", 1),
        ("wrong_accept_fraction_accepted", "Accepted results that\nare wrong (> 0.03 rad)", 1),
        ("mean_total_frames", "Frames per scene\n(object + reference)", 1),
        ("frames_per_good_accept", "Frames per\ncorrect accept", 1),
    ]
    k = len(pols)
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.3), layout="constrained")
    for ax, (key, title, _) in zip(axes, metrics):
        vals = [s[p][key] for p in pols]
        bars = ax.bar(range(k), vals, color=[POLICY_STYLE[p][1] for p in pols], width=0.7, edgecolor="white", linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}" if v < 2 else f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(range(k), [POLICY_STYLE[p][0] for p in pols], fontsize=6.5, rotation=40, ha="right")
        ax.set_title(title, fontsize=9)
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"Held-out stress test: {s['holotrust']['scenes']} scenes, 7 failure families, 0.03 rad tolerance  (*stronger baseline added after external review)", fontsize=9.5, color=INK)
    fig.savefig(out / "fig2_policy_comparison.png", dpi=170)
    plt.close(fig)


def fig_diagnostics(diag, out):
    order = ["none", "fringe_drift", "bad_frames", "reference_jitter", "specimen_drift", "specimen_change", "reference_bias"]
    d = diag.set_index("fault").loc[order]
    cols = [("excess_scatter_rate", "Excess scatter\nflagged"), ("nonstationary_flag_rate", "Trend / step\nflagged"), ("reference_check_flag_rate", "Independent-ref.\ncheck flagged"), ("interval_coverage", "Interval covers\nintended truth"), ("accepted", "Accepted")]
    m = d[[c for c, _ in cols]].to_numpy()
    fig, ax = plt.subplots(figsize=(7.4, 3.4), layout="constrained")
    ax.imshow(m, cmap="Blues", vmin=0, vmax=1.25, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", color="white" if m[i, j] > 0.7 else INK, fontsize=8)
    labels = {
        "none": "none (noise only)",
        "fringe_drift": "fringe drift (harmless)",
        "bad_frames": "bad frames",
        "reference_jitter": "reference jitter",
        "specimen_drift": "specimen drift",
        "specimen_change": "specimen change",
        "reference_bias": "reference bias",
    }
    ax.set_yticks(range(len(order)), [labels[o] for o in order])
    ax.set_xticks(range(len(cols)), [c for _, c in cols], fontsize=8)
    ax.grid(False)
    ax.set_title("Why does it fail? Good-signal scenes, all 16 pairs (n=24 each)")
    fig.savefig(out / "fig3_failure_diagnostics.png", dpi=170)
    plt.close(fig)


def fig_overlay(out):
    o, r, truth, _ = simulate_scene(424242, counts=200, visibility=0.35, fault="none")
    recs = [analyse_pair(a, b, seed=i) for i, (a, b) in enumerate(zip(o[:8], r[:8]))]
    phase, psd, gsd = combined_maps(recs)
    gy, gx = np.gradient(phase)
    g = np.hypot(gx, gy)
    snr = g / gsd
    inner = (slice(8, -8), slice(8, -8))
    err = phase - truth
    err -= err[inner].mean()
    z = (err / psd)[inner].ravel()
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.9), layout="constrained")
    axes[0].imshow(o[0], cmap="gray")
    axes[0].set_title("One object hologram")
    im = axes[1].imshow(phase, cmap="viridis")
    axes[1].set_title("Phase, 8 pairs (rad)")
    fig.colorbar(im, ax=axes[1], shrink=0.75)
    im = axes[2].imshow(psd, cmap="magma")
    axes[2].set_title("Detector-noise phase sd (rad)")
    fig.colorbar(im, ax=axes[2], shrink=0.75)
    edge = np.ones_like(g, bool)
    edge[inner] = False
    shown = np.ma.masked_where((snr < 3) | edge, g)
    axes[3].imshow(np.zeros_like(g), cmap="gray", vmin=-1, vmax=1)
    im = axes[3].imshow(shown, cmap="viridis")
    axes[3].set_title("|grad| > 3x noise RMS (rad/px)")
    fig.colorbar(im, ax=axes[3], shrink=0.75)
    for a in axes[:4]:
        a.axis("off")
        a.grid(False)
    ax = axes[4]
    ax.hist(z, bins=60, range=(-4, 4), density=True, color=BLUE, alpha=0.85)
    xx = np.linspace(-4, 4, 200)
    ax.plot(xx, np.exp(-xx**2 / 2) / np.sqrt(2 * np.pi), color=INK, lw=1.5)
    cov = np.mean(np.abs(z) <= 1.96)
    ax.set_title(f"Error / predicted sd\n95% band covers {cov:.1%} of pixels")
    ax.set_xlabel("z = (estimate - truth) / sd")
    fig.savefig(out / "fig4_confidence_overlay.png", dpi=170)
    plt.close(fig)


def fig_replay(out):
    cases = [
        ("Noise-limited: accept early", dict(seed=31337, counts=50, visibility=0.35, fault="none")),
        ("Low dose: stop after 4 frames", dict(seed=31338, counts=5, visibility=0.35, fault="none")),
        ("Specimen drift: flagged, more frames won't help", dict(seed=31354, counts=200, visibility=0.35, fault="specimen_drift")),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    for ax, (title, kw) in zip(axes, cases):
        o, r, truth, info = simulate_scene(kw["seed"], counts=kw["counts"], visibility=kw["visibility"], fault=kw["fault"])
        recs = [analyse_pair(a, b, seed=i) for i, (a, b) in enumerate(zip(o, r))]
        tv = measurement(truth)
        vals = [x.value for x in recs]
        ax.scatter(np.arange(1, 17), vals, s=12, color=GRAY, zorder=2, label="single-pair value")
        stopped = None
        for n in FROZEN["looks"]:
            d = decide(recs[:n], params=FROZEN)
            color = {"accept": BLUE, "acquire_more": GRAY, "invalid": ORANGE}[d["decision"]]
            after = stopped is not None
            ax.errorbar(n, d["estimate_rad"], yerr=d["half_width_rad"], fmt="o", color=color, ms=6, capsize=3, lw=2, zorder=3, alpha=0.25 if after else 1.0)
            if stopped is None and d["decision"] != "acquire_more":
                stopped = (n, d)
        ax.axhline(tv, color=INK, lw=1, ls="--")
        ax.axhspan(tv - 0.03, tv + 0.03, color=AQUA, alpha=0.15, lw=0)
        if stopped:
            n, d = stopped
            msg = d["reason"].replace("_", " ")
            ax.text(0.02, 0.04, f"stop at {n} pairs ({2*n} frames):\n{d['decision']} - {msg}", transform=ax.transAxes, fontsize=7.5, color=INK)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("pairs acquired")
        ax.set_xticks([1, 2, 4, 8, 16])
        mid = tv
        span = max(0.15, 1.2 * np.nanmax(np.abs(np.array(vals) - mid)))
        ax.set_ylim(mid - span, mid + span)
    axes[0].set_ylabel("measurement (rad)")
    fig.suptitle("Replay: dashed = truth, band = 0.03 rad tolerance; intervals coloured by decision (blue accept, grey continue, orange stop); faded = what a longer run would have shown", fontsize=9, color=INK)
    fig.savefig(out / "fig5_replay.png", dpi=170)
    plt.close(fig)


def headline(test, diag, vac, cal):
    def frames_per_good(d, p):
        x = d[d.policy == p]
        return x.total_frames.sum() / max(1, x.good_accept.sum())

    hq = test[test.policy.isin(["holotrust", "quality_gate"])]
    ratio = lambda d: frames_per_good(d, "quality_gate") / frames_per_good(d, "holotrust")
    gdiff = lambda d: d[d.policy == "holotrust"].good_accept.mean() - d[d.policy == "quality_gate"].good_accept.mean()
    wdiff = lambda d: d[d.policy == "holotrust"].wrong_accept.mean() - d[d.policy == "quality_gate"].wrong_accept.mean()
    fdiff = lambda d: d[d.policy == "quality_gate"].total_frames.mean() / d[d.policy == "holotrust"].total_frames.mean()
    def pair_stats(a, b):
        dd = test[test.policy.isin([a, b])]
        r = lambda d: frames_per_good(d, b) / frames_per_good(d, a)
        g = lambda d: d[d.policy == a].good_accept.sum() - d[d.policy == b].good_accept.sum()
        w = lambda d: d[d.policy == a].wrong_accept.sum() - d[d.policy == b].wrong_accept.sum()
        return {
            "frames_per_good_ratio_b_over_a": [r(dd), *bootstrap_ci(dd, r, n=1000)],
            "good_accept_count_diff_a_minus_b": [float(g(dd)), *bootstrap_ci(dd, g, n=1000)],
            "wrong_accept_count_diff_a_minus_b": [float(w(dd)), *bootstrap_ci(dd, w, n=1000)],
        }

    comparisons = {
        "holotrust_vs_quality_gate": pair_stats("holotrust", "quality_gate"),
        "holotrust_vs_gate_unadjusted_futility": pair_stats("holotrust", "gate_unadjusted_futility"),
        "holotrust_bonferroni_vs_gate_futility": pair_stats("holotrust_bonferroni_looks", "gate_futility"),
        "holotrust_refcheck_vs_holotrust": pair_stats("holotrust_refcheck", "holotrust"),
        "holotrust_refcheck_vs_gate_unadjusted_futility_refcheck": pair_stats("holotrust_refcheck", "gate_unadjusted_futility_refcheck"),
    }
    h = test[test.policy == "holotrust"]
    ok = h[h.fixable & (h.sideband_snr > FROZEN["snr_min"])]
    res = {
        "test_scenes": int(h.scene.nunique()),
        "paired_comparisons": comparisons,
        "frames_per_good_accept_ratio_gate_over_holotrust": [ratio(hq), *bootstrap_ci(hq, ratio, n=1000)],
        "frames_per_scene_ratio_gate_over_holotrust": [fdiff(hq), *bootstrap_ci(hq, fdiff, n=1000)],
        "good_accept_diff_holotrust_minus_gate": [gdiff(hq), *bootstrap_ci(hq, gdiff, n=1000)],
        "wrong_accept_diff_holotrust_minus_gate": [wdiff(hq), *bootstrap_ci(hq, wdiff, n=1000)],
        "wrong_accepts_by_fault_holotrust": h[h.wrong_accept].fault.value_counts().to_dict(),
        "wrong_accepts_by_fault_gate": test[(test.policy == "quality_gate") & test.wrong_accept].fault.value_counts().to_dict(),
        "fixed_n_calibration_fixable_snr_ok": {
            f"n{n}": {
                "scenes": int(len(ok)),
                "budget_coverage": float(ok[f"cal_n{n}_budget_cover"].mean()),
                "budget_median_half_width": float(ok[f"cal_n{n}_budget_half"].median()),
                "starter_t_coverage": float(ok[f"cal_n{n}_t_cover"].mean()),
                "starter_t_median_half_width": float(ok[f"cal_n{n}_t_half"].median()),
            }
            for n in (4, 8, 16)
        },
        "pixel_coverage_median": {
            "phase": float(h.pixel_phase_coverage.median()),
            "gradient": float(h.pixel_gradient_coverage.median()),
        },
        "synthetic_noise_budget_ratio_median": float((cal.observed / cal.predicted).median()),
        "vacuum_ratio_median_by_detector": vac.groupby("detector").ratio_observed_to_predicted.median().to_dict(),
        "vacuum_noise_gain_median_by_detector": vac.groupby("detector").noise_gain_obj.median().to_dict(),
        "diagnostics": diag.set_index("fault").to_dict(orient="index"),
    }
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outputs", default="outputs")
    a = ap.parse_args(argv)
    out = Path(a.outputs)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(out / "test_rows.csv")
    diag = pd.read_csv(out / "diagnostics_by_fault.csv")
    vac = pd.read_csv(out / "experimental" / "vacuum_noise_budget.csv")
    cal_path = out / "synthetic_noise_calibration.csv"
    if cal_path.exists():
        cal = pd.read_csv(cal_path)
    else:
        cal = synthetic_calibration()
        cal.to_csv(cal_path, index=False)
    fig_calibration(cal, vac, figs)
    fig_policies(test, figs)
    fig_diagnostics(diag, figs)
    fig_overlay(figs)
    fig_replay(figs)
    res = headline(test, diag, vac, cal)
    (out / "headline.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
