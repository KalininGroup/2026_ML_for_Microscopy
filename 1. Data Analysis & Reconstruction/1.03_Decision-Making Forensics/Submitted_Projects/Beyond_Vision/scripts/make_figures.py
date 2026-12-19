"""Figures from the DEV result files.

    python scripts/make_figures.py        # writes reports/figures/*.png

Most figures read reports/*.json only. Two also read DEV choices (steps 0-69) through the
guard: the cross-trace panel of the transfer figure and the markers on the utility maps.
No figure uses a LOCKED label. Every figure states its partition; DEV figures are
model-selection evidence.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from dmf import dataset, evaluate, features, final, io, transfer

ROOT = io.project_root()
OUT = ROOT / "reports/figures"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
COLOUR = {"gpt0": "#257de0", "gpt1": "#f47230", "gpt2": "#00b894"}   # categorical slots 1-3, fixed per trace
RAMP = {"gpt0": ("#eaf3fe", "#0e3d7e"), "gpt1": ("#fdeee5", "#8f3a0b"), "gpt2": ("#e3f8f3", "#00594a")}   # light -> dark, one hue
GPT = ("gpt0", "gpt1", "gpt2")
NEUTRAL = "#666666"
FAMILY_OF = {n: fam for fam, members in features.CONTENT_FAMILIES.items() for n in members}
ORDER = [n for members in features.CONTENT_FAMILIES.values() for n in members]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load(name: str) -> dict:
    return json.loads((ROOT / "reports" / name).read_text())


def finish(fig, name: str, title: str, note: str) -> None:
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.suptitle(title, x=0.01, y=0.985, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.01, -0.01, note, ha="left", va="top", fontsize=7.5, color=MUTED)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print(f"wrote {(OUT / name).relative_to(ROOT)}")


def family_bands(ax, names) -> None:
    """Label feature families at the right edge and separate them with a faint rule."""
    start = 0
    for fam, members in features.CONTENT_FAMILIES.items():
        rows = [i for i, n in enumerate(names) if n in members]
        if start:
            ax.axhline(rows[0] - 0.5, color=GRID, linewidth=0.8)
        ax.text(1.01, sum(rows) / len(rows), fam, transform=ax.get_yaxis_transform(), va="center",
                fontsize=7.5, color=MUTED)
        start += 1


def fig_coefficients() -> None:
    gpt = load("per_trace_dev.json")["gpt"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.9), sharey=True, sharex=True)
    for ax, trace in zip(axes, ("gpt0", "gpt1")):
        coefs = gpt[trace]["coefficients"]
        for i, n in enumerate(ORDER):
            c = coefs[n]
            stable = c["boot_ci95"][0] > 0 or c["boot_ci95"][1] < 0
            ax.plot(c["boot_ci95"], [i, i], color=COLOUR[trace], linewidth=2, alpha=1.0 if stable else 0.35,
                    solid_capstyle="round")
            ax.plot(c["estimate"], i, "o", markersize=6.5, color=COLOUR[trace] if stable else SURFACE,
                    markeredgecolor=COLOUR[trace], markeredgewidth=1.6)
        ax.axvline(0, color=MUTED, linewidth=0.9)
        ax.set_yticks(range(len(ORDER)), ORDER)
        ax.set_title(f"{trace}   (ridge penalty {gpt[trace]['hyper']['lam']:g})", color=INK)
        ax.set_xlabel("standardised coefficient  (← avoided · preferred →)")
        ax.grid(axis="y", visible=False)
        ax.invert_yaxis() if ax is axes[0] else None
    family_bands(axes[1], ORDER)
    finish(fig, "coefficients_gpt01_dev.png",
           "What each trace behaves as if it values — content model, raw features",
           "DEV (steps 0–69), 70 decisions per trace. Dot: estimate on all DEV steps. Bar: 95 % interval from 300 "
           "bootstrap refits\nof the whole pipeline (stability, not causation). Filled dot: interval excludes 0. "
           "Features within a family are strongly correlated,\nso single coefficients are not separately identified.")


def fig_pooling() -> None:
    blocks = load("representation_dev.json")["controlled_comparison"]["by_representation"]
    rows = [("independent_minus_shared", "separate vectors − one shared vector"),
            ("independent_minus_scaled", "separate vectors − shared direction,\nown sharpness"),
            ("independent_minus_partial", "separate vectors − partial pooling"),
            ("shared_minus_uniform", "one shared vector − uniform guessing")]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), sharey=True, sharex=True)
    for ax, (rep, title) in zip(axes, [("raw", "raw features"), ("display", "per-patch rescaled features"),
                                       ("both", "both feature sets")]):
        for i, (key, _) in enumerate(rows):
            d = blocks[rep]["comparisons"][key]
            ax.plot(d["ci95"], [i, i], color=NEUTRAL, linewidth=2, solid_capstyle="round")
            ax.plot(d["mean"], i, "o", markersize=6.5, color=NEUTRAL)
            ax.text(d["ci95"][1] + 0.02, i, "0.00" if abs(d["mean"]) < 0.005 else f"{d['mean']:+.2f}", va="center", fontsize=8, color=INK)
        ax.axvline(0, color=MUTED, linewidth=0.9)
        ax.set_title(title, color=INK)
        ax.set_xlim(-0.12, 0.72)
        ax.set_yticks(range(len(rows)), [label for _, label in rows])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("gain in log score, nats per decision")
    axes[0].invert_yaxis()
    finish(fig, "pooling_by_representation_dev.png",
           "gpt0 and gpt1 need separate preference vectors under every representation",
           "DEV (steps 0–69), gpt0 and gpt1 on identical candidate sets. Paired out-of-fold log-score differences,\n"
           "nested CV (5 × 5-fold), identical folds for all models. Bar: 95 % bootstrap over steps, conditional "
           "on the folds.\n Model-selection evidence, not independent validation.")


def fig_leading_feature() -> None:
    res = load("leading_feature_dev.json")["traces"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.7), sharey=True, sharex=True)
    for ax, trace in zip(axes, ("gpt0", "gpt1")):
        freq = res[trace]["raw"]["leader_frequency_by_feature"]
        values = [100 * freq[n] for n in ORDER]
        ax.barh(range(len(ORDER)), values, height=0.62, color=COLOUR[trace])
        for i, v in enumerate(values):
            if v >= 1:
                ax.text(v + 1.5, i, f"{v:.0f} %", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(ORDER)), ORDER)
        ax.set_xlim(0, 108)
        ax.set_title(trace, color=INK)
        ax.set_xlabel("share of bootstrap refits in which the feature\nhas the largest |coefficient|, %")
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    family_bands(axes[1], ORDER)
    finish(fig, "leading_feature_dev.png",
           "On DEV, one feature leads consistently for gpt0; none does for gpt1",
           "DEV (steps 0–69), raw features, 300 bootstrap refits of the whole pipeline per trace. "
           "Provisional until the LOCKED evaluation.\nUnder raw + rescaled features the share for ridge_dark "
           "in gpt0 is 68 % (reports/leading_feature_dev.json).")


def fig_recovery() -> None:
    sc = load("recovery_benchmark.json")["scenarios"]
    rows = [("gpt0_like_x1", "gpt0-like"), ("gpt0_like_x2", "gpt0-like, twice as sharp"),
            ("gpt1_like_x1", "gpt1-like"), ("gpt1_like_x2", "gpt1-like, twice as sharp"),
            ("sparse_sharp", "three features, near-deterministic"),
            ("omitted_nonlinear", "objective outside the feature library")]
    fig, ax = plt.subplots(figsize=(8.2, 3.3))
    for i, (key, _) in enumerate(rows):
        s = sc[key]["summary_mean_sd"]
        oracle, fitted = 100 * s["oracle_top1"][0], 100 * s["fitted_top1"][0]
        ax.plot([fitted, oracle], [i, i], color=GRID, linewidth=3, solid_capstyle="round", zorder=1)
        ax.plot(oracle, i, "o", markersize=8, color=SURFACE, markeredgecolor=INK, markeredgewidth=1.6, zorder=3)
        ax.plot(fitted, i, "o", markersize=8, color=COLOUR["gpt0"], markeredgecolor=SURFACE, markeredgewidth=1.2,
                zorder=3)
        if "top_feature_hits" in sc[key]:
            note = f"leading feature found in {sc[key]['top_feature_hits']}/30;  direction cosine {s['cosine'][0]:.2f}"
        else:
            note = "no linear truth to recover"
        ax.text(max(oracle, fitted) + 2.5, i, note, va="center", fontsize=8, color=MUTED)
    ax.axvline(5, color=MUTED, linewidth=0.9, linestyle=(0, (3, 3)))
    ax.text(5.6, -0.72, "chance 5 %", fontsize=7.5, color=MUTED, va="center")
    ax.set_yticks(range(len(rows)), [label for _, label in rows])
    ax.set_xlim(0, 128)
    ax.set_xticks(range(0, 101, 20))
    ax.set_ylim(len(rows) - 0.5, -1.1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("top-1 accuracy on new candidate sets, %")
    ax.plot([], [], "o", markersize=8, color=SURFACE, markeredgecolor=INK, markeredgewidth=1.6,
            label="planted objective itself (oracle)")
    ax.plot([], [], "o", markersize=8, color=COLOUR["gpt0"], label="model fitted to 70 simulated decisions")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8)
    finish(fig, "recovery_benchmark.png",
           "SIMULATED agents: can the pipeline recover a known objective from 70 decisions?",
           "Simulated logit agents with planted objectives, choosing on the real candidate sets; 30 replicates per "
           "scenario;\nfitted on 70 set-A sets, scored on 100 set-B sets. A property of the method under simulated "
           "assumptions.\nNot a measure of the real GPT agent's randomness or of an accuracy ceiling.")


def fig_explanation_models() -> None:
    res = load("explanation_models_dev.json")["traces"]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 4.0), sharey=True)
    for ax, trace in zip(axes, GPT):
        coefs = res[trace]["coefficients"]
        for i, n in enumerate(ORDER):
            c = coefs[n]
            stable = c["boot_ci95"][0] > 0 or c["boot_ci95"][1] < 0
            ax.plot(c["boot_ci95"], [i, i], color=COLOUR[trace], linewidth=2, alpha=1.0 if stable else 0.35,
                    solid_capstyle="round")
            ax.plot(c["estimate"], i, "o", markersize=6.5, color=COLOUR[trace] if stable else SURFACE,
                    markeredgecolor=COLOUR[trace], markeredgewidth=1.6)
        ax.axvline(0, color=MUTED, linewidth=0.9)
        ax.set_yticks(range(len(ORDER)), ORDER)
        rep = {"raw": "raw features", "display": "per-patch rescaled features"}[res[trace]["representation"]]
        ax.set_title(f"{trace} — {rep}", color=INK)
        ax.set_xlabel("standardised coefficient\n(← avoided · preferred →)")
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    family_bands(axes[2], ORDER)
    finish(fig, "explanation_models_dev.png",
           "Three GPT traces, three different preference patterns — explanation models",
           "DEV (steps 0–69), 70 decisions per trace; gpt2 on its own candidate sets. Dot: estimate on all DEV steps. "
           "Bar: 95 % interval from 300 bootstrap refits of the whole pipeline\n(stability, not causation); filled dot: "
           "interval excludes 0. Coefficient scales differ between panels and between representations. ridge_dark = "
           "positive-curvature proxy;\nstripe_peak = spectral concentration. Features within a family are correlated: "
           "read families and direction, not single coefficients. Provisional until LOCKED.")


def _rank_rows(models: dict, design: dict, y) -> dict:
    out = {}
    for key, logp in transfer.log_probs(models, design).items():
        d = evaluate.decision_scores(logp, y)["rank"] - 0.5
        mean, lo, hi = evaluate.bootstrap_mean_ci(d, 10000, 20261215)
        out[key] = (mean, lo, hi)
    return out


def fig_transfer() -> None:
    forward = load("gpt2_transfer_dev.json")
    own = load("gpt2_own_dev.json")
    rep = load("representation_dev.json")["optimised_prediction"]
    frozen = json.loads((ROOT / "reports/frozen/gpt01_content_models.json").read_text())
    names = frozen["feature_names"]
    design_a = final.designs("A", names, dataset.DEV_STEPS)
    y_a = {t: dataset.load_choices(t, dataset.DEV_STEPS) for t in ("gpt0", "gpt1")}        # DEV labels, set A
    cross = {t: _rank_rows({k: frozen["models"][k] for k in ("gpt0/both", "gpt1/both")}, design_a, y_a[t]) for t in y_a}

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9), gridspec_kw={"width_ratios": [1, 1.05]})
    ax = axes[0]
    rows = [("gpt0", "selected", "primary (raw + rescaled)"), ("gpt0", "raw", "raw"), ("gpt0", "display", "rescaled"),
            ("gpt1", "selected", "primary (raw + rescaled)"), ("gpt1", "raw", "raw"), ("gpt1", "display", "rescaled")]
    labels = []
    for i, (src, key, label) in enumerate(rows):
        m = forward["models"][f"{src}/{key}"]["rank_minus_half"]
        primary = key == "selected"
        if primary:
            fam = forward["primary"]["family"][f"alignment_{src}"]["family"]["ci"]
            ax.plot(fam, [i, i], color=COLOUR[src], linewidth=1.1, solid_capstyle="round")
        ax.plot(m["ci"], [i, i], color=COLOUR[src], linewidth=3 if primary else 2, alpha=1.0 if primary else 0.55,
                solid_capstyle="round")
        ax.plot(m["mean"], i, "o", markersize=7.5 if primary else 6, color=COLOUR[src] if primary else SURFACE,
                markeredgecolor=COLOUR[src], markeredgewidth=1.6)
        ax.text(0.47, i, f"{m['mean']:+.2f}", va="center", ha="right", fontsize=8, color=INK)
        labels.append(f"{src} model, {label}")
    ax.axvline(0, color=MUTED, linewidth=0.9)
    ax.set_yticks(range(len(rows)), labels)
    ax.set_xlim(-0.47, 0.47)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title("Frozen gpt0 / gpt1 models on gpt2's 70 DEV choices", color=INK)
    ax.set_xlabel("mean rank of the chosen candidate − 0.5\n(← ranked low · chance · ranked high →)")

    ax = axes[1]
    entries = [("gpt0", "gpt0", (rep["gpt0"]["selected"]["rank"] - 0.5, None, None), "own model, nested CV"),
               ("gpt0", "gpt1", cross["gpt1"]["gpt0/both"], None), ("gpt0", "gpt2", None, None),
               ("gpt1", "gpt1", (rep["gpt1"]["selected"]["rank"] - 0.5, None, None), "own model, nested CV"),
               ("gpt1", "gpt0", cross["gpt0"]["gpt1/both"], None), ("gpt1", "gpt2", None, None),
               ("gpt2", "gpt2", (own["nested_cv"]["selected"]["rank_minus_half"]["mean"], None, None), "own model, nested CV"),
               ("gpt2", "gpt0", None, None), ("gpt2", "gpt1", None, None)]
    labels = []
    for i, (src, tgt, value, note) in enumerate(entries):
        if value is None and tgt == "gpt2":
            m = forward["models"][f"{src}/selected"]["rank_minus_half"]
            value = (m["mean"], *m["ci"])
        elif value is None:
            m = own["reverse_transfer"][tgt]["gpt2/selected"]["rank_minus_half"]
            value = (m["mean"], *m["ci95"])
        mean, lo, hi = value
        diagonal = src == tgt
        if lo is not None:
            ax.plot([lo, hi], [i, i], color=COLOUR[src], linewidth=2, solid_capstyle="round")
        ax.plot(mean, i, "o", markersize=6.5, color=SURFACE if diagonal else COLOUR[src], markeredgecolor=COLOUR[src],
                markeredgewidth=1.6)
        ax.text(0.66, i, f"{mean:+.2f}", va="center", ha="right", fontsize=8, color=INK)
        labels.append(f"{src} model → {tgt} choices" + ("  (own)" if diagonal else ""))
        if i in (3, 6):
            ax.axhline(i - 0.5, color=GRID, linewidth=0.8)
    ax.axvline(0, color=MUTED, linewidth=0.9)
    ax.set_yticks(range(len(entries)), labels)
    ax.set_xlim(-0.47, 0.66)
    ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title("Each trace's prediction model on every trace's choices", color=INK)
    ax.set_xlabel("mean rank of the chosen candidate − 0.5")
    finish(fig, "gpt2_transfer_dev.png",
           "No trace's prediction model ranks another trace's choices detectably above chance; gpt0's ranks gpt2's choices near the bottom",
           "DEV (steps 0–69). Left: zero-shot transfer, run once with models frozen beforehand; thick bar 95 % bootstrap "
           "interval over steps, thin bar Bonferroni-adjusted interval of the primary statement;\nopen dots are the "
           "fixed-representation sensitivity rows. Right: open dot = a model on its own trace by nested CV (no interval "
           "shown); filled = a stored model applied without refitting.\ngpt0 ↔ gpt1 share candidate sets with each "
           "other's training steps. Same image throughout; not a test on new image content. Provisional until LOCKED.")


def fig_utility_maps() -> None:
    preview = load("final_eval_preview.json")
    names = preview["feature_names"]
    windows = dataset.all_windows()                                        # (237, 237, 20, 20), label-free
    flat = windows.reshape(-1, io.PATCH, io.PATCH)
    raw = features.feature_matrix(features.content_features(flat), names)
    disp = features.feature_matrix(features.content_features(features.display_patches(flat)), names)
    design = transfer.stack_representations(raw, disp)
    image = io.load_patch_image(ROOT / "data")
    extent = (io.HALF - 0.5, io.HALF + windows.shape[1] - 0.5, io.HALF + windows.shape[0] - 0.5, io.HALF - 0.5)
    sets = dataset.load_candidate_sets()

    fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.7))
    shown = axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("AFM image (source of all patches)", color=INK)
    spacer = fig.colorbar(shown, ax=axes[0], orientation="horizontal", fraction=0.046, pad=0.04)
    spacer.ax.set_visible(False)                                           # keeps the four panels the same size
    last = None
    for ax, trace in zip(axes[1:], GPT):
        key = preview["roles"]["explanation"][trace]
        m = preview["models"][key]
        z = (design[m["representation"]] - np.array(m["mean"])) / np.array(m["scale"])
        utility = (z @ np.array(m["coef"])).reshape(windows.shape[:2])
        pct = (utility.ravel().argsort().argsort() / (utility.size - 1)).reshape(utility.shape)
        cmap = LinearSegmentedColormap.from_list(trace, RAMP[trace])
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        last = ax.imshow(pct, cmap=cmap, vmin=0, vmax=1, extent=extent, interpolation="nearest")
        cs = sets[dataset.SET_OF_TRACE[trace]]
        y = dataset.load_choices(trace, dataset.DEV_STEPS, purpose="markers on the DEV utility map")
        chosen = cs.positions[dataset.DEV_STEPS, y]
        ax.plot(chosen[:, 0], chosen[:, 1], "o", markersize=3.6, color=SURFACE, markeredgecolor=INK, markeredgewidth=0.9)
        rep = {"raw": "raw", "display": "rescaled"}[m["representation"]]
        ax.set_title(f"{trace} — {rep} features", color=INK)
        bar = fig.colorbar(last, ax=ax, orientation="horizontal", fraction=0.046, pad=0.04, ticks=[0, 0.5, 1])
        bar.ax.set_xticklabels(["lowest", "median", "highest"], fontsize=7.5)
        bar.outline.set_visible(False)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_xlim(-0.5, 255.5); ax.set_ylim(255.5, -0.5)
    finish(fig, "utility_maps_dev.png",
           "Content utility under each trace's explanation model, and where the trace chose",
           "Utility of the 20 × 20 window centred at each pixel, as a percentile among all 56,169 windows; darker = "
           "higher. Models fitted on DEV steps 0–69. Circles: centres of the 70 candidates the trace chose on DEV\n"
           "(gpt0, gpt1: candidate collection A; gpt2: collection B). Content utility of a patch, not a choice "
           "probability: a choice depends on the 19 rivals in its set. Border of 10 px has no full window. Provisional until LOCKED.")


if __name__ == "__main__":
    fig_coefficients()
    fig_pooling()
    fig_leading_feature()
    fig_recovery()
    fig_explanation_models()
    fig_transfer()
    fig_utility_maps()
