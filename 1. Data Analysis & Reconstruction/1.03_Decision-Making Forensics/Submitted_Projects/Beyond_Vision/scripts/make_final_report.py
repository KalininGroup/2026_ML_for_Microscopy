"""Final tables and figures, built from the committed result files.

    python scripts/make_final_report.py --aggregate   # tables + the three aggregate figures; needs no raw
                                                      # data and no per-step file (the distributed version)
    python scripts/make_final_report.py               # everything; needs data/ and the per-step file

READS NO LABEL THROUGH THE LOADER AND SCORES NOTHING. Everything about the held-out decisions comes
from the files written by the single LOCKED run: reports/locked_eval.json (summary statistics) and,
in the full mode only, reports/locked_eval_per_step.json (selected index and each predictor's
ordering, step by step; it contains the held-out labels and is not distributed). Candidate patches
and the image come from data/ (the organisers' files, label-free use, not distributed). Nothing is
fitted or re-selected here: the models are the ones in configs/final_eval_frozen.json.

Aggregate mode rebuilds reports/final_results.md and the figures that are functions of the summary
files alone (contrasts, reward functions, transfer). The other three final figures need the
per-step file (accuracy: lower row) or the per-step file and data/ (preference maps, chosen against
predicted); their committed copies are left as they are.

DEV numbers (nested cross-validation on steps 0-69, model-selection evidence) and LOCKED numbers
(steps 70-99, scored once) are always in separate, labelled columns or markers.
"""
import argparse
import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from dmf import dataset, features, io, protocol, transfer
from make_figures import COLOUR, GPT, GRID, INK, MUTED, ORDER, RAMP, ROOT, SURFACE, family_bands, load

OUT = ROOT / "reports/figures"


def finish(fig, name: str, title: str, note: str, top: float = 0.92) -> None:
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.suptitle(title, x=0.01, y=0.985, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.01, -0.01, note, ha="left", va="top", fontsize=7.5, color=MUTED)
    fig.savefig(OUT / name)
    plt.close(fig)
    print(f"wrote {(OUT / name).relative_to(ROOT)}")

LOCKED = np.array(dataset.LOCKED_STEPS)
CHANCE = 1 / io.N_CAND
SIM = [f"simulated{i}" for i in range(7)]
BASELINE = "baseline/mean-max"
# DEV evidence for the four confirmatory contrasts, as fixed in docs/FINAL_EVAL_PROTOCOL.md section 4
# (E-013, E-019, E-026, E-025). Intervals: nominal 95 % except the transfer one (98.33 %, its DEV family).
DEV_CONTRAST = {
    "heterogeneity_raw": (0.398, 0.266, 0.517),
    "gpt0_ridge_dark_ablation": (0.236, 0.091, 0.374),
    "gpt2_edges_family_ablation": (0.623, 0.404, 0.841),
    "gpt2_ranked_by_gpt0_model": (-0.332, -0.386, -0.271),
}
CONTRAST_LABEL = {
    "heterogeneity_raw": "gpt0 and gpt1: own coefficients − shared coefficients (raw features)",
    "gpt0_ridge_dark_ablation": "gpt0: full model − model without the positive-curvature feature",
    "gpt2_edges_family_ablation": "gpt2: full model − model without the edges family",
    "gpt2_ranked_by_gpt0_model": "gpt2's choices ranked by the gpt0 model (mean rank − 0.5)",
}


PER_STEP = ROOT / "reports/locked_eval_per_step.json"
# What each final figure is built from. "aggregate": summary files only. The others are not rebuilt in aggregate mode.
FIGURE_NEEDS = {"final_accuracy_locked.png": "per-step file (lower row)",
                "final_contrasts_locked.png": "aggregate",
                "final_reward_functions.png": "aggregate",
                "final_preference_maps.png": "per-step file and raw data",
                "final_chosen_vs_predicted.png": "per-step file and raw data",
                "final_transfer_locked.png": "aggregate"}


def sources(aggregate: bool = False) -> dict:
    """The committed files the report is built from, with the integrity checks that tie them together.

    aggregate: do not open the per-step file (``per_step`` is None); enough for the tables and the aggregate figures.
    """
    result, record = load("locked_eval.json"), json.loads((ROOT / "configs/final_eval_frozen.json").read_text())
    assert result["final_freeze_record_sha256"] == record["record_sha256"], "result does not belong to the freeze record"
    per_step = None
    if not aggregate:
        if not PER_STEP.exists():
            raise SystemExit(f"{PER_STEP.relative_to(ROOT)} is not here (it holds the held-out labels and is not distributed). "
                             "Run with --aggregate for the tables and the aggregate figures.")
        text = PER_STEP.read_bytes()
        assert hashlib.sha256(text).hexdigest() == result["per_step_file"]["sha256"], "per-step file does not belong to the result"
        per_step = json.loads(text)["traces"]
    return {"result": result, "record": record, "per_step": per_step,
            "explanation": load("explanation_models_dev.json")["traces"],
            "dev_selected": {**{t: v["selected"] for t, v in load("representation_dev.json")["optimised_prediction"].items()},
                             "gpt2": load("gpt2_own_dev.json")["nested_cv"]["selected"]},
            "dev_matrix": load("gpt2_own_dev.json")["transfer_matrix_rank_minus_half"]["matrix"],
            "dev_scan": {**{t: v["rows"] for t, v in load("scan_dev.json")["traces"].items()},
                         "gpt2": load("gpt2_own_dev.json")["scan"]["rows"]}}


def integrity(src: dict) -> list[tuple[str, str]]:
    """Every consistency check that the files present allow, as (check, outcome). Raises if a check fails.

    Without data/ the raw-data hashes cannot be compared and are reported as not checked; without the per-step
    file its hash cannot be compared. Nothing here reads a label or scores a prediction.
    """
    res, record, out = src["result"], src["record"], []
    have_data = (ROOT / "data").is_dir() and all((ROOT / "data" / f).is_file() for f in record["data_sha256"])
    files = None if have_data else []
    for kind, name in (("final", "final freeze record"), ("gpt01", "gpt0/gpt1 freeze record")):
        r = protocol.verify(ROOT, kind, ROOT / "data", data_files=files, strict=True)
        out.append((name, f"seal {r['record_sha256'][:16]}… valid; schema, status, authorising decision ({r['authorisation']['decision']}), "
                          f"model structure and the {len(r['code_sha256'])} code, {len(r['config_sha256'])} configuration and "
                          f"{len(r['protocol_sha256'])} protocol hashes match the files here"))
    out.append(("raw data", f"all {len(record['data_sha256'])} files match the hashes in the record" if have_data else
                f"not checked: data/ is not here (the record lists SHA-256 values for {len(record['data_sha256'])} organiser files)"))
    assert record["gpt01_freeze_record_sha256"] == protocol.verify(ROOT, "gpt01", ROOT / "data", data_files=[])["record_sha256"]
    out.append(("gpt0/gpt1 models", "the final record names the seal of the gpt0/gpt1 record"))
    preview = load("final_eval_preview.json")
    resealed = protocol.seal({k: v for k, v in preview.items() if k != "record_sha256"})["record_sha256"]
    assert resealed == preview["record_sha256"] == record["reviewed_preview_sha256"] == res["reviewed_preview_sha256"]
    out.append(("reviewed preview", f"seal {resealed[:16]}… valid and named by both the record and the result"))
    marker = load("locked_eval_attempt.json")
    assert marker["final_freeze_record_sha256"] == record["record_sha256"] and marker["git_commit"] == res["run"]["git_commit"]
    out.append(("evaluation", f"result and attempt marker name the record; run {res['run']['time']} at commit "
                              f"{res['run']['git_commit'][:7]} (record built from source commit {res['freeze_commit'][:7]}); "
                              f"stored and recomputed predictions differ by {res['max_prediction_difference']}"))
    log = [json.loads(line) for line in (ROOT / protocol.ACCESS_LOG).read_text().splitlines()]
    locked = [r for r in log if r["last_step"] >= dataset.LOCKED_STEPS[0]]
    assert len(locked) == len({r["trace"] for r in locked}) == 10 and {r["git_commit"] for r in locked} == {res["run"]["git_commit"]}
    out.append(("access log", f"{len(log)} protected reads logged; {len(locked)} on held-out steps, one per trace, all in the "
                              f"evaluation run ({sorted({r['time'][:16] for r in locked})[0]})"))
    if src["per_step"] is None:
        state = "present, not opened in aggregate mode" if PER_STEP.exists() else "not here (holds the held-out labels; not distributed)"
        out.append(("per-step file", f"{state}; the result records its SHA-256 {res['per_step_file']['sha256'][:16]}…"))
    else:
        out.append(("per-step file", "matches the SHA-256 recorded in the result"))
    return out


def _pct(k: int, n: int = 30) -> str:
    return f"{k}/{n} ({k / n:.0%})"


def _ci(d: dict, digits: int = 3) -> str:
    return f"{d['mean']:+.{digits}f} [{d['ci'][0]:+.{digits}f}, {d['ci'][1]:+.{digits}f}]"


def _role_rows(src: dict, trace: str) -> list[tuple[str, str]]:
    roles, comp = src["record"]["roles"], src["record"]["comparators"]
    rule = comp[f"rule/{trace}"]
    return [("Prediction model (primary endpoint)", roles["prediction_primary"][trace]),
            ("Explanation model", roles["explanation"][trace]),
            (f"Best single DEV rule ({rule['direction']} `{rule['feature']}`)", f"rule/{trace}"),
            ("Notebook baseline (max mean intensity)", BASELINE)]


def markdown(src: dict) -> str:
    res, record = src["result"], src["record"]
    out = ["# Final results — held-out (LOCKED) evaluation", "",
           f"Generated by `scripts/make_final_report.py` from `reports/locked_eval.json` (run {res['run']['time']}, commit "
           f"`{res['run']['git_commit'][:7]}`), frozen record `{record['record_sha256'][:12]}…` (decision "
           f"{record['authorisation']['decision']}). 30 held-out decisions per trace (steps 70–99), 20 candidates each, "
           "chance 5 %. Models were fitted on steps 0–69 and frozen before any held-out label was read; the evaluation "
           "ran once. Same image and overlapping candidate positions: this is a test on unseen candidate sets, not on new "
           "image content.", "",
           "## 1. Prediction on held-out decisions — GPT traces", "",
           "| Trace | Predictor | Top-1 hits | Wilson 95 % | Top-3 hits | Mean rank − 0.5 [95 %] | Log score − uniform [95 %] | Model-implied top-1 |",
           "|---|---|---|---|---|---|---|---|"]
    for trace in GPT:
        for label, key in _role_rows(src, trace):
            r = res["rows"][trace][key]
            out.append(f"| `{trace}` | {label} | {_pct(r['top1_hits'])} | {r['top1_wilson95'][0]:.0%}–{r['top1_wilson95'][1]:.0%} | "
                       f"{_pct(r['top3_hits'])} | {_ci(r['rank_minus_half'])} | "
                       + (f"{_ci(r['logp_minus_uniform'])} | {r['implied_top1']:.0%} |" if "logp_minus_uniform" in r else "— | — |"))
    out += ["", "Primary endpoints (one family of three exact one-sided binomial tests against 5 %, Bonferroni 0.05 / 3):", ""]
    for trace, row in res["primary_endpoints"].items():
        dev = src["dev_selected"][trace]
        out.append(f"- `{trace}`: {row['top1_hits']}/30, p = {row['p_vs_chance']:.2g} → **{row['reading']}**. "
                   f"DEV nested cross-validation of the same procedure: {dev['top1']:.1%} top-1 (a different quantity: 70 decisions, "
                   "refit in every fold).")
    out += ["", "Rules and the notebook baseline are orderings and have no log score. Intervals for rank and log score: "
            "percentile bootstrap over the 30 steps, nominal 95 %, conditional on the fitted models.", "",
            "## 2. Confirmatory contrasts (one family of four; direction fixed from DEV; read from 98.75 % intervals)", "",
            "| Statement | DEV evidence | LOCKED estimate [95 %] | LOCKED 98.75 % interval | Reading |", "|---|---|---|---|---|"]
    for cid, label in CONTRAST_LABEL.items():
        c, d = res["contrasts"][cid], DEV_CONTRAST[cid]
        out.append(f"| {label} | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] | {_ci(c['nominal'])} | "
                   f"[{c['family']['ci'][0]:+.3f}, {c['family']['ci'][1]:+.3f}] | **{c['reading']}** |")
    exact = res["contrasts"]["gpt2_ranked_by_gpt0_model"]["exact_uniform_rank_test"]
    out += ["", "Log-score contrasts in nats per decision. Sensitivity check fixed in advance for the rank statement: exact "
            f"uniform-rank test, one-sided p = {exact['p_ranked_low']:.1e} (it agrees with the bootstrap reading). "
            "A confirmed ablation means incremental predictive information on these decisions, not a causal or physical "
            "attribution.", "",
            "## 3. Descriptive contrasts (nominal 95 % intervals; no reading attached)", "",
            "| Contrast | Metric | LOCKED estimate [95 %] |", "|---|---|---|"]
    for cid, c in res["contrasts"].items():
        if c["status"] != "confirmatory":
            out.append(f"| `{cid}` | {c.get('metric', '')} | {_ci(c['nominal'])} |")
    out += ["", "## 4. Whose model ranks whose choices — mean rank − 0.5 on held-out decisions", "",
            "Rows: the trace whose prediction model is applied. Columns: the trace whose 30 held-out choices are ranked. "
            "0 = chance, +0.5 = always first, −0.5 = always last. `gpt2` answered different candidate sets from `gpt0`/`gpt1`.", "",
            "| Model of ↓ / choices of → | `gpt0` | `gpt1` | `gpt2` |", "|---|---|---|---|"]
    for source in GPT:
        cells = [_ci(res["rows"][target][f"{source}/selected"]["rank_minus_half"]) for target in GPT]
        out.append(f"| `{source}` | " + " | ".join(f"**{c}**" if s == source else c for c, s in zip(cells, GPT)) + " |")
    out += ["", "Top-1 hits of a foreign model: " + "; ".join(
        f"`{s}` model on `{t}` {res['rows'][t][f'{s}/selected']['top1_hits']}/30" for s in GPT for t in GPT if s != t) + ".", "",
        "## 5. Reward functions — explanation models (fitted on DEV, evaluated above)", "",
        "Utility of a patch = Σ coefficient × standardised feature; choice probability = softmax of utility over the 20 "
        "candidates. Coefficients below are per standard deviation of the feature among DEV candidates. Interval: 95 % range "
        "over 300 bootstrap refits of the whole pipeline on DEV (stability, not a confidence statement about a true reward). "
        "`gpt0`: features of the raw patch. `gpt1`, `gpt2`: features of the per-patch rescaled patch.", "",
        "| Family | Feature | `gpt0` | `gpt1` | `gpt2` |", "|---|---|---|---|---|"]
    family_of = {n: fam for fam, members in features.CONTENT_FAMILIES.items() for n in members}
    for n in ORDER:
        cells = []
        for trace in GPT:
            c = src["explanation"][trace]["coefficients"][n]
            stable = c["boot_ci95"][0] > 0 or c["boot_ci95"][1] < 0
            text = f"{c['estimate']:+.2f} [{c['boot_ci95'][0]:+.2f}, {c['boot_ci95'][1]:+.2f}]"
            cells.append(f"**{text}**" if stable else text)
        out.append(f"| {family_of[n]} | `{n}` | " + " | ".join(cells) + " |")
    out += ["", "Bold: the bootstrap range excludes 0. Features within a family are correlated; read families and direction. "
            "`ridge_dark` is a positive-curvature (dark-valley, band-edge) proxy and `stripe_peak` is spectral concentration; "
            "neither is a detector of domain walls or periodic stripes.", "",
            "## 6. Simulated traces (descriptive; same pipeline, no dedicated feature work for `simulated3`–`6`)", "",
            "| Trace | Prediction model, top-1 | Raw model, top-1 | Best single DEV rule | Rule, top-1 | Notebook baseline, top-1 | DEV nested-CV top-1 (prediction model) |",
            "|---|---|---|---|---|---|---|"]
    for t in SIM:
        rows, rule = res["rows"][t], record["comparators"][f"rule/{t}"]
        out.append(f"| `{t}` | {_pct(rows[f'{t}/selected']['top1_hits'])} | {_pct(rows[f'{t}/raw']['top1_hits'])} | "
                   f"{rule['direction']} `{rule['feature']}` | {_pct(rows[f'rule/{t}']['top1_hits'])} | "
                   f"{_pct(rows[BASELINE]['top1_hits'])} | {src['dev_selected'][t]['top1']:.1%} |")
    out += ["", "The `simulated3` baseline row was not blind: its all-step accuracy is published in the organisers' notebook.", "",
            "## 7. DEV against LOCKED, side by side (different quantities; never pooled)", "",
            "| Trace | DEV: nested-CV top-1 of the prediction procedure (70 decisions) | LOCKED: top-1 of the frozen prediction model (30 decisions) | "
            "DEV hits of the best single rule (selected on the same data) | LOCKED hits of that rule | DEV hits of the notebook baseline | LOCKED hits of the notebook baseline |",
            "|---|---|---|---|---|---|---|"]
    for t in GPT:
        rule = record["comparators"][f"rule/{t}"]
        mean_row = next(r for r in src["dev_scan"][t] if r["feature"] == "mean")
        out.append(f"| `{t}` | {src['dev_selected'][t]['top1']:.1%} | {_pct(res['rows'][t][f'{t}/selected']['top1_hits'])} | "
                   f"{_pct(rule['dev_hits'], 70)} | {_pct(res['rows'][t][f'rule/{t}']['top1_hits'])} | "
                   f"{_pct(mean_row['hits_max'], 70)} | {_pct(res['rows'][t][BASELINE]['top1_hits'])} |")
    out += ["", "The best single rule was picked as the best of 22 on the DEV decisions, so its DEV count is optimistic by "
            "construction; its held-out count is the fair one. The DEV counts of the notebook baseline are from the DEV rule "
            "scan (`reports/scan_dev.json`, `reports/gpt2_own_dev.json`); nothing was fitted for it.", ""]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------ figures
def fig_accuracy(src: dict) -> None:
    res = src["result"]
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 5.6), gridspec_kw={"height_ratios": [1.0, 1.05]})
    for col, trace in enumerate(GPT):
        ax, rows = axes[0, col], _role_rows(src, trace)
        for i, (label, key) in enumerate(rows):
            r = res["rows"][trace][key]
            lo, hi = (30 * v for v in r["top1_wilson95"])
            ax.plot([lo, hi], [i, i], color=COLOUR[trace], linewidth=2, solid_capstyle="round", alpha=1.0 if i == 0 else 0.45)
            ax.plot(r["top1_hits"], i, "o", markersize=8, color=COLOUR[trace] if i == 0 else SURFACE,
                    markeredgecolor=COLOUR[trace], markeredgewidth=1.8)
            ax.text(hi + 0.6, i, f"{r['top1_hits']}/30", va="center", fontsize=8.5, color=INK)
        ax.axvline(30 * CHANCE, color=MUTED, linewidth=0.9, linestyle=(0, (3, 2)))
        ax.text(30 * CHANCE + 0.3, -0.62, "chance", fontsize=7.5, color=MUTED, va="center")
        ax.set_ylim(len(rows) - 0.5, -0.9)
        ax.set_xlim(-0.9, 24)
        ax.set_yticks(range(len(rows)), ["prediction model", "explanation model", "best single DEV rule", "notebook baseline\n(max mean intensity)"]
                      if col == 0 else [""] * len(rows))
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.set_xlabel("top-1 hits of 30")
        ax.set_title(trace, color=INK)
        ax.grid(axis="y", visible=False)

        ax, place = axes[1, col], np.array(src["per_step"][trace]["predictors"][f"{trace}/selected"]["place_of_selected"]) + 1
        counts = np.bincount(place, minlength=io.N_CAND + 1)[1:]
        ax.bar(np.arange(1, io.N_CAND + 1), counts, width=0.62, color=COLOUR[trace])
        ax.axhline(30 / io.N_CAND, color=MUTED, linewidth=0.9, linestyle=(0, (3, 2)))
        ax.text(20.4, 30 / io.N_CAND + 0.25, "if unrelated: 1.5 each", fontsize=7.5, color=MUTED, ha="right")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlim(0.2, 20.8)
        ax.set_ylim(0, 15)
        ax.set_yticks([0, 5, 10, 15])
        ax.set_xlabel("place of the chosen candidate in the\nprediction model's ordering (1 = first choice)")
        if col == 0:
            ax.set_ylabel("held-out decisions")
        ax.grid(axis="x", visible=False)
    finish(fig, "final_accuracy_locked.png",
           "Held-out prediction: all three GPT traces above chance; gpt2 is the most predictable",
           "LOCKED (steps 70–99), 30 decisions per trace, scored once against models frozen beforehand; 20 candidates per "
           "decision, chance 5 % (1.5 of 30). Top: hits with Wilson 95 % intervals; filled dot = the pre-specified primary "
           "endpoint.\nThe rule is the best of 22 single-feature rules on steps 0–69; the notebook baseline is the organisers' "
           "example reward. Bottom: where the chosen candidate stood in the prediction model's ordering of the 20.\n"
           "Same image and overlapping candidate positions as in fitting: unseen candidate sets, not new image content.")


def fig_contrasts(src: dict) -> None:
    res = src["result"]["contrasts"]
    logs = [c for c in CONTRAST_LABEL if c != "gpt2_ranked_by_gpt0_model"]
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 4.5), gridspec_kw={"height_ratios": [3, 1.25]})
    short = {"heterogeneity_raw": "gpt0, gpt1: own − shared coefficients", "gpt0_ridge_dark_ablation": "gpt0: with − without curvature feature",
             "gpt2_edges_family_ablation": "gpt2: with − without edges family", "gpt2_ranked_by_gpt0_model": "gpt2's choices under the gpt0 model"}
    for ax, ids, unit in ((axes[0], logs, "log-score difference, nats per decision (> 0: the DEV direction)"),
                          (axes[1], ["gpt2_ranked_by_gpt0_model"], "mean rank − 0.5 (< 0: ranked below chance, the DEV direction)")):
        for i, cid in enumerate(ids):
            d, c = DEV_CONTRAST[cid], res[cid]
            ax.plot(d[1:], [i - 0.17] * 2, color=MUTED, linewidth=2, solid_capstyle="round")
            ax.plot(d[0], i - 0.17, "o", markersize=7, color=SURFACE, markeredgecolor=MUTED, markeredgewidth=1.7)
            ax.plot(c["family"]["ci"], [i + 0.17] * 2, color=INK, linewidth=2, solid_capstyle="round")
            ax.plot(c["family"]["mean"], i + 0.17, "o", markersize=7, color=INK)
            ax.text(1.02, i, c["reading"].replace(" on held-out decisions", ""), transform=ax.get_yaxis_transform(),
                    va="center", fontsize=8.5, color=INK)
        ax.axvline(0, color=MUTED, linewidth=0.9)
        ax.set_yticks(range(len(ids)), [short[c] for c in ids])
        ax.set_ylim(len(ids) - 0.5, -0.5)
        ax.set_xlabel(unit)
        ax.grid(axis="y", visible=False)
    axes[0].plot([], [], "o-", color=MUTED, markerfacecolor=SURFACE, markeredgewidth=1.7, linewidth=2, label="DEV, steps 0–69 (evidence that fixed the direction)")
    axes[0].plot([], [], "o-", color=INK, linewidth=2, label="LOCKED, steps 70–99 (98.75 % interval)")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, fontsize=8, borderaxespad=0.2)
    finish(fig, "final_contrasts_locked.png",
           "The four statements fixed in advance all hold on the held-out decisions",
           "Each statement's direction was fixed from DEV before the held-out labels were read. LOCKED: 30 decisions, paired "
           "differences, percentile bootstrap over steps, Bonferroni-adjusted for the four statements (approximate; conditional\n"
           "on the fitted models). DEV intervals: nominal 95 % from cross-validation, transfer statement 98.33 %. A confirmed "
           "ablation means incremental predictive information, not a causal or physical attribution.")


def fig_maps(src: dict) -> None:
    record = src["record"]
    names = record["feature_names"]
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
    fig.colorbar(shown, ax=axes[0], orientation="horizontal", fraction=0.046, pad=0.04).ax.set_visible(False)
    for ax, trace in zip(axes[1:], GPT):
        m = record["models"][record["roles"]["explanation"][trace]]
        z = (design[m["representation"]] - np.array(m["mean"])) / np.array(m["scale"])
        utility = (z @ np.array(m["coef"])).reshape(windows.shape[:2])
        pct = (utility.ravel().argsort().argsort() / (utility.size - 1)).reshape(utility.shape)
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        last = ax.imshow(pct, cmap=LinearSegmentedColormap.from_list(trace, RAMP[trace]), vmin=0, vmax=1, extent=extent,
                         interpolation="nearest")
        chosen = sets[dataset.SET_OF_TRACE[trace]].positions[LOCKED, np.array(src["per_step"][trace]["selected"])]
        ax.plot(chosen[:, 0], chosen[:, 1], "o", markersize=4.4, color=SURFACE, markeredgecolor=INK, markeredgewidth=1.0)
        at = pct[chosen[:, 1] - io.HALF, chosen[:, 0] - io.HALF]
        rep = {"raw": "raw", "display": "rescaled"}[m["representation"]]
        ax.set_title(f"{trace} — {rep} features", color=INK)
        ax.set_xlabel(f"median percentile at the 30 choices: {np.median(at):.0%}", fontsize=8, color=INK)
        bar = fig.colorbar(last, ax=ax, orientation="horizontal", fraction=0.046, pad=0.12, ticks=[0, 0.5, 1])
        bar.ax.set_xticklabels(["lowest", "median", "highest"], fontsize=7.5)
        bar.outline.set_visible(False)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_xlim(-0.5, 255.5); ax.set_ylim(255.5, -0.5)
    finish(fig, "final_preference_maps.png",
           "What each trace behaves as if it values, mapped onto the AFM image — with its held-out choices",
           "Content utility of the 20 × 20 window centred at each pixel under the trace's explanation model (fitted on steps "
           "0–69), as a percentile among all 56,169 windows; darker = higher. Circles: centres of the 30 candidates\nthe trace "
           "chose on the held-out steps 70–99 (not used for fitting). Utility of a patch, not a choice probability: a choice "
           "depends on the 19 rivals offered with it. gpt2 saw different candidate sets. Border of 10 px has no full window.",
           top=0.86)


def fig_chosen_vs_predicted(src: dict, n_steps: int = 12) -> None:
    sets = dataset.load_candidate_sets()
    fig = plt.figure(figsize=(12.2, 7.3))
    outer = fig.add_gridspec(3, 1, hspace=0.5, top=0.88, bottom=0.1)
    for block, trace in enumerate(GPT):
        step = src["per_step"][trace]
        pred = step["predictors"][f"{trace}/selected"]
        patches = sets[dataset.SET_OF_TRACE[trace]].patches
        inner = outer[block].subgridspec(2, n_steps, wspace=0.08, hspace=0.06)
        hits = int(sum(p == 0 for p in pred["place_of_selected"]))
        for j in range(n_steps):
            t, chosen, first, place = step["steps"][j], step["selected"][j], pred["top1"][j], pred["place_of_selected"][j] + 1
            for row, idx in enumerate((chosen, first)):
                ax = fig.add_subplot(inner[row, j])
                ax.imshow(patches[t, idx], cmap="gray", interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color(COLOUR[trace] if place == 1 else GRID)
                    spine.set_linewidth(2.4 if place == 1 else 0.8)
                if row == 0:
                    ax.set_title(f"step {t}", fontsize=7.5, color=MUTED, fontweight="normal", loc="center", pad=2)
                else:
                    ax.set_xlabel("same" if place == 1 else f"#{place}", fontsize=8, color=INK if place == 1 else MUTED, labelpad=2)
                if j == 0:
                    ax.set_ylabel(("chosen by\n" + trace) if row == 0 else "model's\nfirst choice", fontsize=8, color=INK, rotation=0,
                                  ha="right", va="center", labelpad=6)
        fig.text(0.125, outer[block].get_position(fig).y1 + 0.03,
                 f"{trace} — {hits} of its 30 held-out decisions matched the model's first choice", ha="left", fontsize=9,
                 fontweight="bold", color=INK)
    fig.suptitle("Chosen patch against the frozen model's first choice — the first twelve held-out decisions of each trace",
                 x=0.03, y=0.985, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.03, 0.035,
             "LOCKED steps 70–81 of each trace, taken in order (no selection of cases). Coloured frame: the prediction model's first "
             "choice was the chosen candidate (\"same\"). \"#k\": the chosen candidate was the model's k-th of 20.\n"
             "Each patch is shown with its own grey scale, as in the organisers' notebook; what the agent was actually shown is not "
             "known. gpt2 answered different candidate sets from gpt0 and gpt1.", ha="left", va="top", fontsize=7.5, color=MUTED)
    out = ROOT / "reports/figures/final_chosen_vs_predicted.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out.relative_to(ROOT)}")


def fig_transfer(src: dict) -> None:
    res, dev, dev_own = src["result"]["rows"], src["dev_matrix"], src["dev_selected"]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.3), sharex=True)
    for ax, target in zip(axes, GPT):
        for i, source in enumerate(GPT):
            r = res[target][f"{source}/selected"]["rank_minus_half"]
            own = source == target
            d = (dev_own[target]["rank"] - 0.5 if "rank" in dev_own[target] else dev_own[target]["rank_minus_half"]["mean"]) if own \
                else dev[source][target]
            ax.plot(d, i - 0.2, "D", markersize=5.5, color=SURFACE, markeredgecolor=MUTED, markeredgewidth=1.4)
            ax.plot(r["ci"], [i + 0.12] * 2, color=COLOUR[source], linewidth=2, solid_capstyle="round")
            ax.plot(r["mean"], i + 0.12, "o", markersize=7.5, color=COLOUR[source], markeredgecolor=SURFACE, markeredgewidth=1.2)
            ax.text(r["ci"][1] + 0.03 if r["mean"] >= 0 else r["ci"][0] - 0.03, i + 0.12, f"{r['mean']:+.2f}", va="center",
                    ha="left" if r["mean"] >= 0 else "right", fontsize=8.5, color=INK)
        ax.axvline(0, color=MUTED, linewidth=0.9)
        ax.set_yticks(range(3), [f"{s} model" + (" (own)" if s == target else "") for s in GPT])
        ax.set_ylim(2.6, -0.6)
        ax.set_xlim(-0.56, 0.56)
        ax.set_xticks([-0.5, -0.25, 0, 0.25, 0.5], ["−0.5\nalways last", "−0.25", "0\nchance", "0.25", "0.5\nalways first"])
        ax.set_title(f"{target}'s held-out choices", color=INK)
        ax.grid(axis="y", visible=False)
    axes[0].plot([], [], "D", color=SURFACE, markeredgecolor=MUTED, markeredgewidth=1.4, label="DEV, steps 0–69")
    axes[0].plot([], [], "o-", color=INK, linewidth=2, label="LOCKED, steps 70–99, 95 % interval")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.99, 1.0), ncol=2, frameon=False,
               fontsize=8, handletextpad=0.4)
    finish(fig, "final_transfer_locked.png",
           "Only the own-model point estimates are above chance",
           "Mean rank (minus 0.5) that a trace's frozen prediction model gives the candidates another trace chose. LOCKED: 30 "
           "held-out decisions, bootstrap over steps, nominal 95 % (only \"gpt2's choices under the gpt0 model\" was a\npre-specified "
           "confirmatory statement). DEV diamonds: own model from nested cross-validation; foreign models applied to steps 0–69. "
           "gpt2 answered different candidate sets from gpt0 and gpt1.\nA negative value means the model ranks the other trace's "
           "choices below chance; it says nothing about prompts or internal objectives.")


def fig_reward_functions(src: dict) -> None:
    res = src["explanation"]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 4.0), sharey=True)
    for ax, trace in zip(axes, GPT):
        for i, n in enumerate(ORDER):
            c = res[trace]["coefficients"][n]
            stable = c["boot_ci95"][0] > 0 or c["boot_ci95"][1] < 0
            ax.plot(c["boot_ci95"], [i, i], color=COLOUR[trace], linewidth=2, alpha=1.0 if stable else 0.35, solid_capstyle="round")
            ax.plot(c["estimate"], i, "o", markersize=6.5, color=COLOUR[trace] if stable else SURFACE,
                    markeredgecolor=COLOUR[trace], markeredgewidth=1.6)
        ax.axvline(0, color=MUTED, linewidth=0.9)
        ax.set_yticks(range(len(ORDER)), ORDER)
        rep = {"raw": "raw features", "display": "per-patch rescaled features"}[res[trace]["representation"]]
        hits = src["result"]["rows"][trace][src["record"]["roles"]["explanation"][trace]]["top1_hits"]
        ax.set_title(f"{trace} — {rep}\nheld-out top-1: {hits}/30", color=INK)
        ax.set_xlabel("standardised coefficient\n(← avoided · preferred →)")
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    family_bands(axes[2], ORDER)
    finish(fig, "final_reward_functions.png",
           "Reward functions of the three GPT traces — explanation models",
           "Utility = Σ coefficient × standardised feature; softmax over the 20 candidates. Fitted on steps 0–69 (dot); bar: 95 % "
           "range over 300 bootstrap refits of the whole pipeline (stability); filled dot: range excludes 0.\nHeld-out top-1 from "
           "the single LOCKED evaluation (chance 1.5 of 30). Scales differ between panels. ridge_dark = positive-curvature proxy; "
           "stripe_peak = spectral concentration.\nFeatures within a family are correlated: read families and direction, not "
           "single coefficients. \"Behaves as if\": no statement about internal reasoning.")


FIGURES = {"final_accuracy_locked.png": fig_accuracy, "final_contrasts_locked.png": fig_contrasts,
           "final_reward_functions.png": fig_reward_functions, "final_preference_maps.png": fig_maps,
           "final_chosen_vs_predicted.png": fig_chosen_vs_predicted, "final_transfer_locked.png": fig_transfer}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--aggregate", action="store_true",
                        help="summary files only: no raw data, no per-step file; tables and the aggregate figures")
    args = parser.parse_args()
    src = sources(aggregate=args.aggregate)
    for check, outcome in integrity(src):
        print(f"ok  {check}: {outcome}")
    (ROOT / "reports/final_results.md").write_text(markdown(src))
    print("wrote reports/final_results.md")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURES.items():
        if args.aggregate and FIGURE_NEEDS[name] != "aggregate":
            print(f"kept  reports/figures/{name}: needs the {FIGURE_NEEDS[name]}" + ("" if (OUT / name).exists() else " (no copy here)"))
        else:
            draw(src)


if __name__ == "__main__":
    main()
