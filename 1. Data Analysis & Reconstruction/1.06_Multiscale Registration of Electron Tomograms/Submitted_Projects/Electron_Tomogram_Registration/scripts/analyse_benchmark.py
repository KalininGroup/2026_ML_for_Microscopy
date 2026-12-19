"""Summarise the ground-truth benchmark and null test (see make_benchmark.py, benchmark.yml).

    python scripts/analyse_benchmark.py --runs results/benchmark/shard* --out results/benchmark

Writes <out>/benchmark_summary.csv, <out>/benchmark_report.json and docs/figures/benchmark.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

VOXEL_NM = 4.0
MIN_MARGIN_Z = 4.0
COL = {"reliable": "#0AAC23", "uncertain": "#FBB315", "unreliable": "#DC3C3D"}


def load(runs: list[str]) -> pd.DataFrame:
    rows = []
    for run in runs:
        res = json.loads((Path(run) / "results.json").read_text())
        truth = {}
        for f in Path(run).glob("truth_shard*.json"):
            truth.update(json.loads(f.read_text()))
        for name, r in res.items():
            t = truth.get(name, {})
            rows.append({
                "name": name, "kind": "synthetic" if name.startswith(("bench_", "hard_")) else "null",
                "target_ncc": t.get("level"), "true_ncc": t.get("true_ncc"),
                "reliability": r["reliability"], "ncc": r["ncc"], "margin_z": r["extra"]["candidate_margin"],
                "stability_nm": r.get("stability_median_nm"), "true_error_nm": r.get("vs_reference_nm"),
            })
    return pd.DataFrame(rows).sort_values(["kind", "target_ncc", "name"], ascending=[False, False, True])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--figure", default="docs/figures/benchmark.png")
    args = p.parse_args()
    df = load(args.runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "benchmark_summary.csv", index=False, float_format="%.3f")

    syn, null = df[df.kind == "synthetic"].copy(), df[df.kind == "null"].copy()
    syn["correct"] = syn.true_error_nm <= VOXEL_NM
    syn["found"] = syn.true_error_nm <= 40.0  # right area: within ~1/4 of the 157-px footprint
    rep = {"n_synthetic": len(syn), "n_null": len(null), "by_label": {}, "by_difficulty": {}, "null": {}}
    for lab, g in syn.groupby("reliability"):
        rep["by_label"][lab] = {"n": len(g), "median_error_nm": float(g.true_error_nm.median()),
                                "max_error_nm": float(g.true_error_nm.max()),
                                "within_1_voxel": int(g.correct.sum()), "within_40_nm": int(g.found.sum())}
    for lev, g in syn.groupby("target_ncc"):
        rep["by_difficulty"][f"{lev:.2f}"] = {"n": len(g), "median_error_nm": float(g.true_error_nm.median()),
                                              "within_1_voxel": int(g.correct.sum()),
                                              "labels": g.reliability.value_counts().to_dict()}
    rep["null"] = {"labels": null.reliability.value_counts().to_dict(),
                   "margin_z_median": float(null.margin_z.median()), "margin_z_max": float(null.margin_z.max()),
                   "margin_z_95pct": float(null.margin_z.quantile(0.95)),
                   "above_threshold": int((null.margin_z >= MIN_MARGIN_Z).sum())}
    rel = syn[syn.reliability == "reliable"]
    rep["reliable_precision"] = float(rel.correct.mean()) if len(rel) else None
    (out / "benchmark_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    figure(syn, null, args.figure)


def figure(syn: pd.DataFrame, null: pd.DataFrame, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), dpi=170, gridspec_kw={"width_ratios": [1.15, 1]})
    levels = sorted(syn.target_ncc.unique(), reverse=True)
    rng = np.random.default_rng(0)
    for i, lev in enumerate(levels):
        g = syn[syn.target_ncc == lev]
        for lab, gg in g.groupby("reliability"):
            a.scatter(i + rng.uniform(-0.18, 0.18, len(gg)), np.maximum(gg.true_error_nm, 0.1), s=46,
                      color=COL[lab], edgecolor="white", linewidth=0.8, zorder=3,
                      label=lab if i == 0 or lab not in a.get_legend_handles_labels()[1] else None)
    a.axhspan(0.08, VOXEL_NM, color="#0AAC23", alpha=0.08, zorder=0)
    a.text(1.5, 3.4, "≤ 1 medium-mag voxel (4 nm)", ha="center", va="top", fontsize=9, color="#0A7A1A")
    a.set_yscale("log")
    a.set_ylim(0.08, max(400, syn.true_error_nm.max() * 1.5))
    a.set_xticks(range(len(levels)), [f"true-pose NCC {lv:.2f}" for lv in levels])
    a.set_ylabel("true error, worst corner (nm, log)")
    a.set_title("Synthetic tomograms with known pose: true error by label", loc="left", fontsize=12)
    a.legend(frameon=False, fontsize=9, loc="upper left")

    bins = np.linspace(min(0, null.margin_z.min()), max(syn.margin_z.max(), null.margin_z.max()) + 1, 26)
    b.hist(null.margin_z, bins=bins, color="#9AA3AD", label=f"null: cannot match (n = {len(null)})")
    b.hist(syn[syn.true_error_nm <= 40].margin_z, bins=bins, color="#257DE0", alpha=0.75,
           label="synthetic, right position")
    b.axvline(MIN_MARGIN_Z, color="#1F2A36", lw=1.4, ls="--")
    b.text(MIN_MARGIN_Z + 0.3, b.get_ylim()[1] * 0.92, "threshold 4 z", fontsize=9)
    b.set_xlabel("margin Δ over the best competitor (z)")
    b.set_ylabel("tomograms")
    b.set_title("Margin: wrong-by-construction vs correct", loc="left", fontsize=12)
    b.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    print("wrote", path)


if __name__ == "__main__":
    main()
