#!/usr/bin/env python3
"""Generate publication-quality report figures for docs/tetrahedron_kg_report.md."""

from __future__ import annotations

from collections import Counter
import gzip
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from tetrahedron_kg.plot_style import set_font
except ImportError:
    def set_font(size=20, family="Arial", weight="bold"):
        plt.rcParams.update({
            "xtick.labelsize": size,
            "ytick.labelsize": size,
            "axes.labelsize": size,
            "axes.titlesize": size,
            "font.size": size,
            "legend.title_fontsize": size,
            "legend.fontsize": size,
            "figure.titlesize": size,
            "font.family": family,
            "font.weight": weight,
            "axes.labelweight": weight,
            "axes.titleweight": weight,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "mathtext.fontset": "custom",
            "mathtext.rm": family,
            "mathtext.it": f"{family}:italic",
            "mathtext.bf": f"{family}:bold",
        })

RESULTS_DIR = REPO_ROOT / "tetrahedron_kg" / "results"
FIG_DIR = REPO_ROOT / "docs" / "figures"

# v1 BFS baseline mean scores (from initial benchmark run before IDF + multi-hop upgrade)
V1_LLM_KG_SCORES = {
    "quantitative_accuracy": 3.267,
    "experimental_actionability": 2.500,
    "multihop_faithfulness": 2.433,
    "provenance_no_hallucination": 3.833,
    "abstention_transfer": 4.467,
}


def _style_axis(ax) -> None:
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True, length=6, width=1.5)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.5)
    ax.set_axisbelow(True)


def _load_consolidated_kg() -> dict:
    gz_path = RESULTS_DIR / "consolidated_kg" / "kg_nodes_edges.json.gz"
    if gz_path.is_file():
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            return json.load(f)
    raw_path = REPO_ROOT / "tetrahedron_kg" / "output" / "consolidated_kg" / "kg_nodes_edges.json"
    return json.loads(raw_path.read_text(encoding="utf-8"))


def plot_hackathon_benchmark(hk_bench: dict, out_path: Path) -> None:
    set_font(size=20, family="Arial", weight="bold")
    metrics = [
        ("quantitative_accuracy", "Quantitative\nAccuracy"),
        ("experimental_actionability", "Experimental\nActionability"),
        ("multihop_faithfulness", "Multi-Hop\nFaithfulness"),
        ("provenance_no_hallucination", "Provenance /\nNo Halluc."),
        ("abstention_transfer", "Abstention &\nTransfer"),
    ]
    x = np.arange(len(metrics))
    w = 0.36

    llm_only = [hk_bench["mean_metrics"]["llm_only"][k] for k, _ in metrics]
    llm_kg = [hk_bench["mean_metrics"]["llm_kg"][k] for k, _ in metrics]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(23, 8.5), dpi=200, gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    # Panel A: 5-metric comparison
    b1 = ax1.bar(
        x - w / 2, llm_only, width=w,
        label="LLM-only (Haiku 5.5)", color="#cbd5e1", edgecolor="#475569", linewidth=1.5,
    )
    b2 = ax1.bar(
        x + w / 2, llm_kg, width=w,
        label="LLM + KG (Haiku 5.5)", color="#2563eb", edgecolor="#1e3a8a", linewidth=1.5,
    )
    for bar in b1:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0, h + 0.08, f"{h:.2f}",
            ha="center", va="bottom", fontsize=16, fontweight="bold", color="#334155",
        )
    for bar in b2:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0, h + 0.08, f"{h:.2f}",
            ha="center", va="bottom", fontsize=16, fontweight="bold", color="#1e3a8a",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in metrics])
    ax1.set_ylim(0, 5.45)
    ax1.set_ylabel("Mean Opus 5.5 Judge Score (1–5)")
    ax1.set_title("(a) Reference-Grounded Scores (15 Qs)", pad=14)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    _style_axis(ax1)
    ax1.legend(frameon=False, loc="upper left")

    # Panel B: Pairwise wins by split
    judgments = hk_bench["judgments"]
    splits = [
        ("auto_kg_single_paper", "Single-Paper\nauto_kg (10 Qs)"),
        ("multi_paper_synthesis", "Multi-Paper\nSynthesis (5 Qs)"),
        ("__overall__", "Overall\n(15 Qs)"),
    ]
    labels, kg_wins, llm_wins = [], [], []
    for k, lbl in splits:
        sub = judgments if k == "__overall__" else [j for j in judgments if j.get("tier") == k]
        labels.append(lbl)
        kg_wins.append(sum(1 for j in sub if j["preferred_arm"] == "llm_kg"))
        llm_wins.append(sum(1 for j in sub if j["preferred_arm"] == "llm_only"))

    y = np.arange(len(splits))
    ax2.barh(y, kg_wins, height=0.52, color="#2563eb", edgecolor="#1e3a8a", linewidth=1.5, label="LLM + KG Win")
    ax2.barh(
        y, llm_wins, left=kg_wins, height=0.52,
        color="#cbd5e1", edgecolor="#475569", linewidth=1.5, label="LLM-only Win",
    )
    for i, (kw, lw) in enumerate(zip(kg_wins, llm_wins)):
        tot = kw + lw
        ax2.text(
            tot + 0.35, i, f"{kw}/{tot} ({kw / max(1, tot) * 100:.0f}%)",
            va="center", ha="left", fontsize=18, fontweight="bold", color="#0f172a",
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 21.5)
    ax2.set_xlabel("Number of Questions")
    ax2.set_title("(b) Blinded Pairwise Wins", pad=14)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    _style_axis(ax2)
    ax2.legend(loc="center right", frameon=False)

    ls = hk_bench.get("length_stats", {})
    tok_kg = ls.get("llm_kg_mean_est_input_tokens", 0)
    tok_llm = ls.get("llm_only_mean_est_input_tokens", 0)
    fig.suptitle(
        f"Leakage-Free Reference-Grounded Benchmark (Opus 5.5 Judge): LLM + KG 15/15 (100%)  |  "
        f"Mean Input: {tok_kg:,.0f} vs. {tok_llm:,.0f} est. tokens",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_benchmark_metrics(bench: dict, out_path: Path) -> None:
    set_font(size=20, family="Arial", weight="bold")
    metrics = [
        ("quantitative_accuracy", "Quantitative\nAccuracy"),
        ("experimental_actionability", "Experimental\nActionability"),
        ("multihop_faithfulness", "Multi-Hop\nFaithfulness"),
        ("provenance_no_hallucination", "Provenance /\nNo Halluc."),
        ("abstention_transfer", "Abstention &\nTransfer"),
    ]
    x = np.arange(len(metrics))
    w = 0.27

    llm_only = [bench["mean_metrics"]["llm_only"][k] for k, _ in metrics]
    kg_v1 = [V1_LLM_KG_SCORES[k] for k, _ in metrics]
    kg_v2 = [bench["mean_metrics"]["llm_kg"][k] for k, _ in metrics]

    fig, ax = plt.subplots(figsize=(18.5, 8.2), dpi=200)
    b1 = ax.bar(x - w, llm_only, width=w, label="LLM-only (Haiku 5.5)", color="#cbd5e1", edgecolor="#475569", linewidth=1.4)
    b2 = ax.bar(x, kg_v1, width=w, label="LLM + KG (v1 Unranked BFS)", color="#93c5fd", edgecolor="#2563eb", linewidth=1.4)
    b3 = ax.bar(x + w, kg_v2, width=w, label="LLM + KG (v2 IDF + Multi-Hop)", color="#2563eb", edgecolor="#1e3a8a", linewidth=1.4)

    for bars, col in ((b1, "#334155"), (b2, "#1d4ed8"), (b3, "#0f172a")):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, h + 0.08, f"{h:.2f}",
                ha="center", va="bottom", fontsize=15, fontweight="bold", color=col,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics])
    ax.set_ylim(0, 5.65)
    ax.set_ylabel("Mean Judge Score (1–5 scale)")
    ax.set_title("2-Arm Blinded Benchmark (30 Questions, Sonnet 5.5 Judge): LLM-only vs. LLM + KG", pad=16)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    _style_axis(ax)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_wins_by_tier_and_category(bench: dict, out_path: Path) -> None:
    set_font(size=20, family="Arial", weight="bold")
    judgments = bench["judgments"]

    tier_order = [
        ("in_graph", "In-Graph (15)"),
        ("tier_1_in_distribution", "Holdout T1: In-Dist (6)"),
        ("tier_2_unseen_alloy_same_family", "Holdout T2: Unseen Alloy (5)"),
        ("tier_3_out_of_family", "Holdout T3: Out-of-Family (4)"),
    ]
    cat_order = [
        ("experimental_protocol", "Experimental Protocol"),
        ("multihop_pspp", "Multi-Hop PSPP"),
        ("cross_paper_synthesis", "Cross-Paper Synthesis"),
        ("mechanistic_why", "Mechanistic Why"),
        ("evidence_verification", "Evidence Verification"),
        ("abstention_control", "Abstention (Tier 3)"),
        ("unanswerable_control", "Unanswerable Control"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 9.0), dpi=200)

    def _draw_stacked(ax, groups, key_name, title):
        labels, kg_wins, llm_wins = [], [], []
        for k, lbl in groups:
            sub = [j for j in judgments if j[key_name] == k]
            labels.append(lbl)
            kg_wins.append(sum(1 for j in sub if j["preferred_arm"] == "llm_kg"))
            llm_wins.append(sum(1 for j in sub if j["preferred_arm"] == "llm_only"))

        y = np.arange(len(groups))
        ax.barh(y, kg_wins, color="#2563eb", edgecolor="#1e3a8a", linewidth=1.3, label="LLM + KG Win")
        ax.barh(y, llm_wins, left=kg_wins, color="#cbd5e1", edgecolor="#475569", linewidth=1.3, label="LLM-only Win")

        max_tot = max(kw + lw for kw, lw in zip(kg_wins, llm_wins))
        for i, (kw, lw) in enumerate(zip(kg_wins, llm_wins)):
            tot = kw + lw
            ax.text(
                tot + max_tot * 0.03, i, f"{kw}/{tot} ({kw / max(1, tot) * 100:.0f}%)",
                va="center", ha="left", fontsize=17, fontweight="bold", color="#0f172a",
            )
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlim(0, max_tot * 1.42)
        ax.set_xlabel("Number of Questions")
        ax.set_title(title, pad=14)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        _style_axis(ax)

    _draw_stacked(ax1, tier_order, "tier", "(a) Pairwise Wins by Evaluation Tier")
    _draw_stacked(ax2, cat_order, "category", "(b) Pairwise Wins by Question Category")
    ax2.legend(loc="lower right", frameon=False)
    fig.suptitle("Overall Pairwise Win Rate: LLM + KG 27/30 (90.0%) vs. LLM-only 3/30 (10.0%)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_kg_overview(kg: dict, out_path: Path) -> None:
    set_font(size=20, family="Arial", weight="bold")
    type_counts = Counter(n["type"] for n in kg["nodes"])
    types_sorted = sorted(type_counts.items(), key=lambda x: x[1], reverse=True)

    palette = {
        "Structure": "#7c3aed",
        "Characterization": "#475569",
        "Mechanism": "#db2777",
        "Processing": "#d97706",
        "Material": "#2563eb",
        "Property": "#059669",
        "Performance": "#0891b2",
    }

    top_hubs = sorted(kg["nodes"], key=lambda n: len(n.get("papers", [])), reverse=True)[:12]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 9.5), dpi=200)

    t_labels = [t for t, _ in types_sorted]
    t_vals = [v for _, v in types_sorted]
    t_cols = [palette.get(t, "#64748b") for t in t_labels]
    y1 = np.arange(len(t_labels))
    ax1.barh(y1, t_vals, color=t_cols, edgecolor="#0f172a", linewidth=1.0)
    for i, v in enumerate(t_vals):
        ax1.text(v + 55, i, f"{v:,}", va="center", ha="left", fontsize=17, fontweight="bold")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(t_labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(t_vals) * 1.24)
    ax1.set_xlabel("Node Count")
    ax1.set_title("(a) Nodes by Materials Tetrahedron Type", pad=14)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    _style_axis(ax1)

    h_labels = [f"{n['label']} [{n['type'][:4]}]" for n in top_hubs]
    h_vals = [len(n.get("papers", [])) for n in top_hubs]
    h_cols = [palette.get(n["type"], "#64748b") for n in top_hubs]
    y2 = np.arange(len(h_labels))
    ax2.barh(y2, h_vals, color=h_cols, edgecolor="#0f172a", linewidth=1.0)
    for i, v in enumerate(h_vals):
        ax2.text(v + 0.8, i, f"{v} papers", va="center", ha="left", fontsize=16, fontweight="bold")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(h_labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(h_vals) * 1.32)
    ax2.set_xlabel("Unique Supporting Papers")
    ax2.set_title("(b) Top 12 Cross-Paper Hub Concepts", pad=14)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    _style_axis(ax2)

    stats = kg["stats"]
    fig.suptitle(
        f"Consolidated 142-Paper Materials Tetrahedron KG: {stats['num_nodes']:,} Nodes · {stats['num_edges']:,} Edges",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_sonnet_vs_haikukg(sonnet_bench: dict, out_path: Path) -> None:
    set_font(size=20, family="Arial", weight="bold")
    metrics = [
        ("quantitative_accuracy", "Quantitative\nAccuracy"),
        ("experimental_actionability", "Experimental\nActionability"),
        ("multihop_faithfulness", "Multi-Hop\nFaithfulness"),
        ("provenance_no_hallucination", "Provenance /\nNo Halluc."),
        ("abstention_transfer", "Abstention &\nTransfer"),
    ]
    x = np.arange(len(metrics))
    w = 0.36

    llm_only = [sonnet_bench["mean_metrics"]["llm_only"][k] for k, _ in metrics]
    kg_haiku = [sonnet_bench["mean_metrics"]["llm_kg"][k] for k, _ in metrics]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(24, 8.8), dpi=200, gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    b1 = ax1.bar(x - w / 2, llm_only, width=w, label="LLM-only (Sonnet 5.5)", color="#cbd5e1", edgecolor="#475569", linewidth=1.4)
    b2 = ax1.bar(x + w / 2, kg_haiku, width=w, label="LLM + KG (Haiku 5.5)", color="#2563eb", edgecolor="#1e3a8a", linewidth=1.4)
    for bars, col in ((b1, "#334155"), (b2, "#1e3a8a")):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0, h + 0.08, f"{h:.2f}",
                ha="center", va="bottom", fontsize=16, fontweight="bold", color=col,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in metrics])
    ax1.set_ylim(0, 5.55)
    ax1.set_ylabel("Mean Opus 5.5 Judge Score (1–5)")
    ax1.set_title("(a) Mean Scores: Sonnet 5.5 vs. Haiku 5.5 + KG", pad=14)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    _style_axis(ax1)
    ax1.legend(frameon=False, loc="upper left")

    judgments = sonnet_bench["judgments"]
    tier_order = [
        ("in_graph", "In-Graph (15)"),
        ("tier_1_in_distribution", "Holdout T1: In-Dist (6)"),
        ("tier_2_unseen_alloy_same_family", "Holdout T2: Unseen Alloy (5)"),
        ("tier_3_out_of_family", "Holdout T3: Out-of-Family (4)"),
    ]
    labels, kg_wins, llm_wins = [], [], []
    for k, lbl in tier_order:
        sub = [j for j in judgments if j["tier"] == k]
        labels.append(lbl)
        kg_wins.append(sum(1 for j in sub if j["preferred_arm"] == "llm_kg"))
        llm_wins.append(sum(1 for j in sub if j["preferred_arm"] == "llm_only"))

    y = np.arange(len(tier_order))
    ax2.barh(y, kg_wins, color="#2563eb", edgecolor="#1e3a8a", linewidth=1.3, label="Haiku 5.5 + KG Win")
    ax2.barh(y, llm_wins, left=kg_wins, color="#cbd5e1", edgecolor="#475569", linewidth=1.3, label="Sonnet 5.5 Only Win")
    for i, (kw, lw) in enumerate(zip(kg_wins, llm_wins)):
        tot = kw + lw
        ax2.text(
            tot + 0.35, i, f"{kw}/{tot} ({kw / max(1, tot) * 100:.0f}%)",
            va="center", ha="left", fontsize=17, fontweight="bold", color="#0f172a",
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 21.5)
    ax2.set_xlabel("Number of Questions")
    ax2.set_title("(b) Pairwise Wins by Tier (18/30 Haiku+KG)", pad=14)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    _style_axis(ax2)
    ax2.legend(loc="lower right", frameon=False)

    fig.suptitle("Stronger-Baseline Ablation (Opus 5.5 Judge): Sonnet 5.5 (20× Cost) vs. Haiku 5.5 + KG", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_answer_length_distributions(
    kg: dict,
    hk_results: dict,
    bench_results: dict,
    out_path: Path,
) -> None:
    set_font(size=20, family="Arial", weight="bold")

    # Panel A data: unique (paper_id, question) QA answers stored in consolidated KG
    seen: dict[tuple[str, str], str] = {}
    for e in kg.get("edges", []):
        for p in e.get("provenance", []):
            ans = (p.get("answer") or "").strip()
            if not ans:
                continue
            key = (str(p.get("paper_id", "")), str(p.get("question", "") or ans[:80]))
            if key not in seen or len(ans) > len(seen[key]):
                seen[key] = ans
    kg_words = [len(a.split()) for a in seen.values()]

    def _split_narr(ans: str) -> int:
        return len(ans.split("KG Multi-Hop PSPP Chains:")[0].split("KG Evidence Paths:")[0].split())

    hk_rows = hk_results["results"]
    b_rows = bench_results["results"]

    groups = [
        ("Hackathon (15 Qs)\nLLM-only", [len(r["llm_only_answer"].split()) for r in hk_rows], "#94a3b8"),
        ("Hackathon (15 Qs)\nLLM+KG (Narr.)", [_split_narr(r["llm_kg_answer"]) for r in hk_rows], "#60a5fa"),
        ("Hackathon (15 Qs)\nLLM+KG (Full)", [len(r["llm_kg_answer"].split()) for r in hk_rows], "#2563eb"),
        ("30-Q Eval (30 Qs)\nLLM-only", [len(r["llm_only_answer"].split()) for r in b_rows], "#cbd5e1"),
        ("30-Q Eval (30 Qs)\nLLM+KG (Narr.)", [_split_narr(r["llm_kg_answer"]) for r in b_rows], "#93c5fd"),
        ("30-Q Eval (30 Qs)\nLLM+KG (Full)", [len(r["llm_kg_answer"].split()) for r in b_rows], "#1d4ed8"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(24, 9.0), dpi=200, gridspec_kw={"width_ratios": [1.0, 1.25]}
    )

    # Panel A: Histogram of KG QA answer lengths
    med_kg = float(np.median(kg_words))
    mean_kg = float(np.mean(kg_words))
    ax1.hist(kg_words, bins=26, color="#2563eb", alpha=0.82, edgecolor="#1e3a8a", linewidth=1.2)
    ax1.axvline(med_kg, color="#dc2626", linestyle="--", linewidth=2.5, label=f"Median = {med_kg:.0f} words")
    ax1.axvline(mean_kg, color="#0f172a", linestyle=":", linewidth=2.5, label=f"Mean = {mean_kg:.1f} words")
    ax1.set_xlabel("Answer Length (Words)")
    ax1.set_ylabel("Number of Unique KG QA Answers")
    ax1.set_title(f"(a) KG Build QA Answers (n = {len(kg_words):,})", pad=14)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    _style_axis(ax1)
    ax1.legend(loc="upper right", frameon=False)

    # Panel B: Horizontal boxplots + jittered points of eval answer lengths
    data = [g[1] for g in groups]
    labels = [g[0] for g in groups]
    colors = [g[2] for g in groups]
    positions = np.arange(len(groups))

    bp = ax2.boxplot(
        data,
        positions=positions,
        vert=False,
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#0f172a", "linewidth": 2.4},
        whiskerprops={"color": "#334155", "linewidth": 1.6},
        capprops={"color": "#334155", "linewidth": 1.6},
        boxprops={"edgecolor": "#1e293b", "linewidth": 1.5},
    )
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)

    rng = np.random.default_rng(42)
    for i, vals in enumerate(data):
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax2.scatter(vals, np.full(len(vals), i) + jitter, color="#0f172a", s=24, alpha=0.55, zorder=3)
        ax2.text(
            max(vals) + 22,
            i,
            f"med={int(round(float(np.median(vals))))}w",
            va="center",
            ha="left",
            fontsize=15,
            fontweight="bold",
            color="#0f172a",
        )

    ax2.set_yticks(positions)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1460)
    ax2.set_xlabel("Answer Length (Words)")
    ax2.set_title("(b) Evaluation Answer Lengths (Narrative vs. Full)", pad=14)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    _style_axis(ax2)

    fig.suptitle(
        "Answer Length Distributions: Knowledge Graph QA Generation vs. Evaluation Benchmarks",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    bench = json.loads((RESULTS_DIR / "benchmark" / "auto_judge_summary.json").read_text(encoding="utf-8"))
    kg = _load_consolidated_kg()

    plot_benchmark_metrics(bench, FIG_DIR / "benchmark_metrics.png")
    plot_wins_by_tier_and_category(bench, FIG_DIR / "benchmark_wins_by_tier.png")
    plot_kg_overview(kg, FIG_DIR / "kg_overview.png")

    sonnet_path = RESULTS_DIR / "benchmark_sonnet_vs_haikukg" / "auto_judge_summary.json"
    if sonnet_path.is_file():
        sonnet_bench = json.loads(sonnet_path.read_text(encoding="utf-8"))
        plot_sonnet_vs_haikukg(sonnet_bench, FIG_DIR / "benchmark_sonnet_vs_haikukg.png")

    hk_path = RESULTS_DIR / "benchmark_hackathon" / "auto_judge_summary.json"
    if hk_path.is_file():
        hk_bench = json.loads(hk_path.read_text(encoding="utf-8"))
        plot_hackathon_benchmark(hk_bench, FIG_DIR / "benchmark_hackathon.png")

    hk_res_path = RESULTS_DIR / "benchmark_hackathon" / "benchmark_results.json"
    bench_res_path = RESULTS_DIR / "benchmark" / "benchmark_results.json"
    if hk_res_path.is_file() and bench_res_path.is_file():
        hk_res = json.loads(hk_res_path.read_text(encoding="utf-8"))
        bench_res = json.loads(bench_res_path.read_text(encoding="utf-8"))
        plot_answer_length_distributions(kg, hk_res, bench_res, FIG_DIR / "answer_length_distributions.png")

    print("Generated figures in", FIG_DIR)


if __name__ == "__main__":
    main()
