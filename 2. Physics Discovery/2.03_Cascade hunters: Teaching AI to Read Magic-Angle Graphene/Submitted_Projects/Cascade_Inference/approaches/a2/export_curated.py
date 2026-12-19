"""Export reviewed aggregate records, aggregate tables, and per-run tuning ledgers.

Reads only canonical aggregate record.json files under runs/ (never row-level CSVs)
and committed/local training summaries in artifacts/a2/.
"""
import json
from pathlib import Path

MATRIX_ORDER = [
    ("baseline/official", "Look 1: Unmodified top-1 Pearson correlation comparator"),
    ("a2/window5", "Look 2 (H1 primary): Top-5 linear exponential weights + joint near-hit utility"),
    ("a2/uniform5", "Look 3 (H2 control): Top-5 equal weights + ratio vote & conditional means"),
    ("a2/proportional5", "Look 4 (literal proposal): Top-5 max(r,0) weights + ratio vote & conditional means"),
    ("a2/vote5", "Look 5 (H2 ablation): Top-5 linear exponential weights + ratio vote & conditional means"),
    ("a2/window2", "Look 6 (truncation ablation): Top-2 linear exponential weights + joint near-hit utility"),
    ("a2/window3", "Look 7 (truncation ablation): Top-3 linear exponential weights + joint near-hit utility"),
    ("a2/window86", "Look 8 (untruncated ablation): Full 86-way linear exponential weights + joint near-hit utility"),
    ("a2/profile5", "Look 9 (likelihood sensitivity): Top-5 profiled Gaussian weights + joint near-hit utility"),
]

INTERPRETATIONS = {
    "baseline/official": (
        "Valid complete canonical tuning baseline on synthetic tune (n=60, 20/level): "
        "easy 1.00 (20/20 near, 17/20 exact), medium 1.00 (20/20 near, 16/20 exact), "
        "hard 0.65 (13/20 near, 12/20 exact), weighted near-hit rate S = 0.8250. "
        "Establishes the common tuning comparator (inputs_sha256 verified identical across all 9 looks)."
    ),
    "a2/window5": (
        "Primary H1 candidate achieves S = 0.8500 (+2.50 pp vs baseline 0.8250; +1 hard near hit, 14/20 vs 13/20) "
        "with joint 2-sigma coverage 0.950 (1.00/0.95/0.90). However, pooled exact hits drop from 45/60 to 37/60 (-8), "
        "pooled |dtheta| worsens from 0.0080 to 0.0093 deg, and pooled |deps| increases 6x from 0.017 to 0.100. "
        "Consistent with reserved diagnostics (480..719), gains reflect loss-aligned coverage hedging rather than superior physical recovery. "
        "Ranked #3 by deterministic tie-break behind a2/window2 and a2/window3."
    ),
    "a2/uniform5": (
        "H2 uniform-weight control collapses to S = 0.6833 (-14.17 pp vs baseline), with exact hits falling to 6/60 "
        "and large increases in parameter MAE (|dtheta| 0.0162 deg, |deps| 0.378). Demonstrates that uncalibrated top-5 "
        "averaging degrades inference severely across all difficulty levels."
    ),
    "a2/proportional5": (
        "Original literal proportional weighting q_i proportional to max(r_i, 0) collapses to S = 0.6833 (-14.17 pp vs baseline), "
        "identical in near-hit counts per level to uniform5 (18/20, 14/20, 12/20) while reducing exact hits to 0/60 due to "
        "100% off-grid conditional means. Because top-5 Pearson correlations cluster close to 1, raw proportionality acts almost uniformly."
    ),
    "a2/vote5": (
        "Exponential temperature weighting rescues +14.17 pp over uniform5/proportional5 (S = 0.8250 vs 0.6833), confirming "
        "H2 that similarity gaps carry strong information beyond rank membership. However, vote5 only ties baseline on S (0.00 pp), "
        "sacrifices exact hits (1/60 vs 45/60) through off-grid averaging, worsens |dtheta| and |deps|, and trails window5 by -2.50 pp, "
        "showing that joint box utility accounts for the remaining near-hit difference at fixed weights."
    ),
    "a2/window2": (
        "Ties highest tuning weighted near-hit rate S = 0.8500 (+2.50 pp vs baseline; +1 hard near hit, 14/20 vs 13/20) "
        "while strictly improving pooled exact hits (46/60 vs 45/60; +1 easy exact), reducing pooled |dtheta| (0.00733 vs 0.00800 deg), "
        "preserving |deps| (0.0167), and achieving 0.950 pooled joint 2-sigma coverage (1.00/0.95/0.90). "
        "Selected #1 by the predeclared deterministic tie-break rule (highest S, then highest pooled exact count 46/60). "
        "Selection is exploratory and distinct from H1 (window5); on 240 reserved training maps its effect was +0.62 pp [0.00, +1.88] "
        "from pure midpoint bridging with zero boundary-to-interior coverage hedges."
    ),
    "a2/window3": (
        "Ties highest tuning S = 0.8500 (+2.50 pp vs baseline; 14/20 hard near) while preserving pooled exact count (45/60), "
        "reducing pooled |dtheta| (0.00733 vs 0.00800 deg), maintaining |deps| (0.0167), and delivering 0.950 joint 2-sigma coverage. "
        "Ranked #2 by deterministic tie-break (45/60 exact vs 46/60 for a2/window2)."
    ),
    "a2/window86": (
        "Untruncated joint utility ties S = 0.8500 (+2.50 pp vs baseline) with 0.983 joint 2-sigma coverage, "
        "but sacrifices more than half of exact hits (22/60 vs 45/60; only 3/20 hard exact) and degrades |dtheta| (0.0120 deg) "
        "and |deps| (0.233, 14x baseline). Because positive 86-way mass mathematically causes interior actions to dominate all 38 boundary "
        "templates under near-hit box utility, window86 heavily hedges inward without improving tuning S over window2."
    ),
    "a2/profile5": (
        "Profiled Gaussian log-likelihood (Zucker 2003, beta_prof=38.3278) achieves identical tuning exact/near counts and MAEs "
        "to linear window5 (S = 0.8500, +2.50 pp, 37/60 exact, |dtheta| 0.00933, |deps| 0.100) while improving hard 2-sigma coverage "
        "(1.00 vs 0.90; pooled 0.967 vs 0.950) with tighter median posterior widths seen on reserved diagnostics. Ranked #4 by matrix order tie-break."
    ),
}

COMMON_LIMITATIONS = (
    "Fixed 60-map synthetic tuning split (20/level; 1 hard case shifts S by 2.50 pp). "
    "Canonical runner exposes aggregates only, so tuning paired bootstrap intervals are unavailable (no tuning-label reconstruction performed). "
    "Adaptive multi-variant selection across 8 A2 configs (9 total looks) is exploratory and requires independent lead confirmation on a fresh frozen 240-map holdout cohort. "
    "Synthetic cascade-v1 draws test fresh instrument realizations on the known 86-template IPT grid, not unseen materials, CT-QMC, or experimental STM maps."
)


def main():
    runs_dir = Path("runs")
    records_by_spec = {}
    for p in sorted(runs_dir.glob("*/record.json")):
        rec = json.loads(p.read_text())
        records_by_spec[rec["target"]] = rec

    assert len(records_by_spec) == 9, f"Expected 9 tuning records, found {len(records_by_spec)}"
    common_fields = ("dataset", "protocol", "lock_sha256", "split", "inputs_sha256", "revision", "status")
    common = {}
    for f in common_fields:
        vals = {r[f] for r in records_by_spec.values()}
        assert len(vals) == 1, f"Mismatch on {f}: {vals}"
        common[f] = next(iter(vals))
    assert common["status"] == "complete" and common["split"] == "tune"

    curated_dir = Path("results/curated/a2")
    curated_dir.mkdir(parents=True, exist_ok=True)
    notes_dir = Path("notes/a2")
    notes_dir.mkdir(parents=True, exist_ok=True)

    base_s = records_by_spec["baseline/official"]["outputs"]["baseline/official"]["metrics"]["overall"]
    tuning_rows = []
    prev_id = "ffc969f17432455ab24ece45750d55a1 (reserved diagnostics 480..719)"

    for look, (spec, purpose) in enumerate(MATRIX_ORDER, 1):
        rec = json.loads(json.dumps(records_by_spec[spec]))
        rec["interpretation"] = INTERPRETATIONS[spec]
        rec["limitations"] = COMMON_LIMITATIONS
        (curated_dir / f"{rec['id']}.json").write_text(
            json.dumps(rec, indent=2, sort_keys=True) + "\n"
        )

        out = rec["outputs"][spec]
        m = out["metrics"]
        ex_counts = {lv: round(m[lv]["exact"] * m[lv]["n"]) for lv in ("easy", "medium", "hard")}
        nr_counts = {lv: round(m[lv]["near"] * m[lv]["n"]) for lv in ("easy", "medium", "hard")}
        ex_pool = sum(ex_counts.values())
        nr_pool = sum(nr_counts.values())
        dt_pool = sum(m[lv]["mean_dtheta"] * m[lv]["n"] for lv in ("easy", "medium", "hard")) / 60.0
        de_pool = sum(m[lv]["mean_deps"] * m[lv]["n"] for lv in ("easy", "medium", "hard")) / 60.0
        covs = [m[lv]["coverage_2sigma"] for lv in ("easy", "medium", "hard")]
        cov_pool = None if covs[0] is None else sum(covs) / 3.0

        row = {
            "look": look,
            "spec": spec,
            "purpose": purpose,
            "run_id": rec["id"],
            "started_utc": rec["started"],
            "status": rec["status"],
            "seed": rec["configs"][spec]["seed"],
            "overall": m["overall"],
            "diff_vs_baseline_pp": 100.0 * (m["overall"] - base_s),
            "paired_ci_tuning": "unavailable (canonical runner exposes aggregates only)",
            "pooled_exact_count": ex_pool,
            "pooled_exact_rate": ex_pool / 60.0,
            "pooled_near_count": nr_pool,
            "pooled_near_rate": nr_pool / 60.0,
            "hard_near_count": nr_counts["hard"],
            "hard_near_rate": m["hard"]["near"],
            "pooled_mean_dtheta": dt_pool,
            "pooled_mean_deps": de_pool,
            "pooled_coverage_2sigma": cov_pool,
            "by_level": {
                lv: {
                    "n": m[lv]["n"],
                    "exact_count": ex_counts[lv],
                    "exact": m[lv]["exact"],
                    "near_count": nr_counts[lv],
                    "near": m[lv]["near"],
                    "mean_dtheta": m[lv]["mean_dtheta"],
                    "mean_deps": m[lv]["mean_deps"],
                    "coverage_2sigma": m[lv]["coverage_2sigma"],
                }
                for lv in ("easy", "medium", "hard")
            },
            "predict_seconds": out["seconds"],
            "total_seconds": rec["seconds"],
            "csv_filename": out["csv"],
            "csv_sha256": out["sha256"],
        }
        tuning_rows.append(row)

        # Write per-run ledger note in notes/a2/<run-id>.md
        cov_fmt = lambda v: "-" if v is None else f"{v:.3f}"
        note_md = f"""# Canonical Tuning Run Ledger — `{rec['id']}` (Look {look}: `{spec}`)

- **ID:** `{rec['id']}`
- **UTC start:** `{rec['started']}`
- **Owner:** A2 researcher (`agent/a2`)
- **Hypothesis / Role:** {purpose}
- **Full Git SHA:** `{rec['revision']}`
- **Data revision:** `{rec['dataset']}`
- **Lock digest:** `{rec['lock_sha256']}`
- **Inputs SHA-256:** `{rec['inputs_sha256']}`
- **Command:** `source env.sh && .venv/bin/python -m evaluation.run tune {spec}`
- **Config:** `{json.dumps(rec['configs'][spec], sort_keys=True)}`
- **Seed:** `{rec['configs'][spec]['seed']}`
- **Split & count:** `tune` ($N = 60$: 20 easy, 20 medium, 20 hard; Look {look} of 9)
- **Preceding trial:** `{prev_id}`
- **Status:** `{rec['status']}`
- **Wall time & resources:** total `{rec['seconds']:.2f} s`, worker predict `{out['seconds']:.2f} s`; CPU only, single-thread BLAS, Landlock ABI 4+ isolated worker.
- **Outputs & digests:** ignored `runs/{rec['id']}/{out['csv']}` (SHA-256 `{out['sha256']}`), `runs/{rec['id']}/record.json` (unchanged); reviewed aggregate copy in `results/curated/a2/{rec['id']}.json`.
- **Missing or excluded observations:** None (`missing = 0` on all levels, 60/60 unique IDs).

## Metrics by Level (`tune`, $N = 60$)

| Level | n | Exact | Near | Mean $|\\Delta\\theta|$ (deg) | Mean $|\\Delta\\epsilon|$ | Joint $2\\sigma$ Cov |
|---|---:|---:|---:|---:|---:|---:|
| Easy | 20 | {ex_counts['easy']}/20 ({m['easy']['exact']:.2f}) | {nr_counts['easy']}/20 ({m['easy']['near']:.2f}) | {m['easy']['mean_dtheta']:.4f} | {m['easy']['mean_deps']:.4f} | {cov_fmt(m['easy']['coverage_2sigma'])} |
| Medium | 20 | {ex_counts['medium']}/20 ({m['medium']['exact']:.2f}) | {nr_counts['medium']}/20 ({m['medium']['near']:.2f}) | {m['medium']['mean_dtheta']:.4f} | {m['medium']['mean_deps']:.4f} | {cov_fmt(m['medium']['coverage_2sigma'])} |
| Hard | 20 | {ex_counts['hard']}/20 ({m['hard']['exact']:.2f}) | {nr_counts['hard']}/20 ({m['hard']['near']:.2f}) | {m['hard']['mean_dtheta']:.4f} | {m['hard']['mean_deps']:.4f} | {cov_fmt(m['hard']['coverage_2sigma'])} |
| **Pooled / Weighted** | **60** | **{ex_pool}/60 ({ex_pool/60:.3f})** | **{nr_pool}/60; $S={m['overall']:.4f}$ ({100*(m['overall']-base_s):+.2f} pp vs base)** | **{dt_pool:.5f}** | **{de_pool:.4f}** | **{cov_fmt(cov_pool)}** |

## Interpretation, Uncertainty, and Limitations
- **Interpretation:** {INTERPRETATIONS[spec]}
- **Uncertainty:** Tuning paired bootstrap intervals are unavailable because the canonical runner reports aggregates only (no tuning-label reconstruction performed). See reserved training diagnostics (`ffc969f17432455ab24ece45750d55a1`, $N=240$) for paired stratified bootstrap intervals and request lead paired analysis on the 240-map frozen holdout.
- **Limitations:** {COMMON_LIMITATIONS}
- **Departures from plan:** None.
- **Follow-up:** {"Proceed to next predeclared look in ordered matrix." if look < 9 else "Matrix exhausted (9/9 looks complete). Apply deterministic selection rule and prepare curated exports, figures, and final research report."}
"""
        (notes_dir / f"{rec['id']}.md").write_text(note_md)
        prev_id = f"{rec['id']} (Look {look}: {spec})"

    # Deterministic selection ranking among A2 candidates
    a2_rows = [r for r in tuning_rows if r["spec"] != "baseline/official"]
    ranked = sorted(
        a2_rows,
        key=lambda r: (r["overall"], r["pooled_exact_count"], r["hard_near_count"], -r["look"]),
        reverse=True,
    )
    winner = ranked[0] if ranked[0]["overall"] > base_s else None

    diag = json.loads(Path("artifacts/a2/diag_480_719_summary.json").read_text())
    fit = json.loads(Path("artifacts/a2/fit_summary.json").read_text())

    summary_obj = {
        "common_tuning_metadata": common,
        "look_count": 9,
        "look_cap_assignment": 9,
        "look_cap_repo": 10,
        "missing_work": "None (all 9 planned tuning rows complete; all 480 fit and 240 reserved diagnostic cases complete; 1 early CLI import-path failure logged and fixed prior to computation).",
        "primary_h1_contrast": {
            "spec": "a2/window5",
            "comparator": "baseline/official",
            "tuning_diff_pp": tuning_rows[1]["diff_vs_baseline_pp"],
            "tuning_s": tuning_rows[1]["overall"],
            "baseline_s": base_s,
            "tuning_exact_diff": tuning_rows[1]["pooled_exact_count"] - tuning_rows[0]["pooled_exact_count"],
            "tuning_paired_ci": "unavailable (aggregates only)",
            "reserved_diag_diff_pp": diag["paired_contrasts"]["window5_vs_baseline"]["diff_pp"],
            "reserved_diag_ci_pp": [
                diag["paired_contrasts"]["window5_vs_baseline"]["ci_2p5_pp"],
                diag["paired_contrasts"]["window5_vs_baseline"]["ci_97p5_pp"],
            ],
            "reserved_diag_cluster_ci_pp": [
                diag["primary_triple_cluster_bootstrap"]["ci_2p5_pp"],
                diag["primary_triple_cluster_bootstrap"]["ci_97p5_pp"],
            ],
        },
        "selection_decision": {
            "rule": "Highest tuning S > baseline, then higher pooled exact count, then higher hard near count, then earlier matrix look.",
            "selected_finalist": winner["spec"] if winner else None,
            "selected_run_id": winner["run_id"] if winner else None,
            "differs_from_h1_primary": bool(winner and winner["spec"] != "a2/window5"),
            "status": "exploratory finalist pending independent lead confirmation on 240-map frozen holdout",
            "ranking": [
                {
                    "rank": idx,
                    "spec": r["spec"],
                    "overall": r["overall"],
                    "diff_vs_baseline_pp": r["diff_vs_baseline_pp"],
                    "pooled_exact_count": r["pooled_exact_count"],
                    "hard_near_count": r["hard_near_count"],
                    "look": r["look"],
                    "run_id": r["run_id"],
                }
                for idx, r in enumerate(ranked, 1)
            ],
        },
        "tuning_matrix": tuning_rows,
        "reserved_diagnostics_ref": {
            "run_id": "ffc969f17432455ab24ece45750d55a1",
            "index_range": [480, 719],
            "n": 240,
            "distinct_triples": diag["distinct_targets"],
            "bootstrap_seed": 20261217,
            "bootstrap_reps": 10000,
            "comparison_count": 16,
            "paired_contrasts": diag["paired_contrasts"],
            "h3_window5_brier": diag["uncertainty_by_variant"]["window5"]["brier_vs_primary_fit_ref"],
        },
        "fit_ref": {
            "run_id": "a64fb4df82064b1fb4b32b02b622c7fd",
            "index_range": [0, 479],
            "n": 480,
            "beta_lin": fit["fits"]["linear_uniform"]["beta"],
            "beta_prof": fit["fits"]["profile_uniform"]["beta"],
            "beta_eq": fit["fits"]["linear_equal_ratio"]["beta"],
            "window5_fit_constant_ref": fit["constant_confidence_reference"]["window5_nominal_near_rate"],
        },
    }
    (curated_dir / "summary.json").write_text(json.dumps(summary_obj, indent=2, sort_keys=True) + "\n")

    # Markdown aggregate summary table
    lines = [
        "# Curated Aggregate Results — A2 (Weighted Multi-Template Inference)",
        "",
        "## Provenance & Protocol Verification",
        f"- **Locked revision (all 9 tuning looks):** `{common['revision']}`",
        f"- **Dataset revision:** `{common['dataset']}` | **Protocol:** `{common['protocol']}`",
        f"- **Lock SHA-256:** `{common['lock_sha256']}`",
        f"- **Tuning `inputs_sha256` (verified identical across all 9 looks):** `{common['inputs_sha256']}`",
        "- **Look count:** `9 / 9` predeclared looks complete (below repository cap of 10). **Missing work:** None.",
        "- **Population separation:** Tuning (`tune`, $n=60$) and reserved training diagnostics (`training(480..719)`, $n=240$) are strictly separated below. No dev, holdout, real, or blind data accessed.",
        "",
        "## 1. Canonical Tuning Matrix (`tune`, $n = 60$, 20 per level)",
        "",
        "Note: One hard tuning case changes $S$ by `2.50 pp`. Canonical tuning runner exposes aggregates only, so paired bootstrap intervals on tuning are **unavailable** (requested for lead confirmation on the 240-map frozen holdout).",
        "",
        "| Look | Spec | Run ID | Easy Near (Ex) | Med Near (Ex) | Hard Near (Ex) | Weighted $S$ | $\\Delta S$ vs Base | Pooled Ex | Pooled Near | $|\\Delta\\theta|$ (deg) | $|\\Delta\\epsilon|$ | Cov $2\\sigma$ | Pred (s) |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in tuning_rows:
        e = r["by_level"]["easy"]
        md = r["by_level"]["medium"]
        h = r["by_level"]["hard"]
        cov = "-" if r["pooled_coverage_2sigma"] is None else f"{r['pooled_coverage_2sigma']:.3f}"
        lines.append(
            f"| {r['look']} | `{r['spec']}` | `{r['run_id']}` | "
            f"{e['near']:.2f} ({e['exact_count']}) | {md['near']:.2f} ({md['exact_count']}) | {h['near']:.2f} ({h['exact_count']}) | "
            f"**{r['overall']:.4f}** | {r['diff_vs_baseline_pp']:+.2f} pp | {r['pooled_exact_count']}/60 | {r['pooled_near_count']}/60 | "
            f"{r['pooled_mean_dtheta']:.5f} | {r['pooled_mean_deps']:.4f} | {cov} | {r['predict_seconds']:.2f} |"
        )

    lines += [
        "",
        "## 2. Primary H1 Contrast & Deterministic Selection Decision",
        f"- **Primary H1 contrast (`a2/window5` vs `baseline/official`):** Tuning $S = 0.8500$ vs $0.8250$ (`+2.50 pp`, 1 hard case; exact hits `37/60` vs `45/60`, `-8`; $|\\Delta\\theta|$ `0.00933` vs `0.00800` deg; $|\\Delta\\epsilon|$ `0.1000` vs `0.0167`). Reserved diagnostics (`480..719`, $n=240$): `+1.87 pp`, 95% stratified paired bootstrap CI `[-1.04, +5.00] pp` (triple-clustered CI `[-1.10, +5.32] pp`), exact hits `144/240` vs `177/240` (`-33`).",
        "- **Deterministic tuning ranking** (by highest $S$, then pooled exact count, then hard near count, then earlier look):",
        "  1. **`a2/window2`** — $S = 0.8500$ (`+2.50 pp`), exact `46/60` (+1 vs baseline), hard near `14/20`, $|\\Delta\\theta| = 0.00733^\\circ$, $|\\Delta\\epsilon| = 0.0167$, Look 6",
        "  2. `a2/window3` — $S = 0.8500$ (`+2.50 pp`), exact `45/60`, hard near `14/20`, Look 7",
        "  3. `a2/window5` — $S = 0.8500$ (`+2.50 pp`), exact `37/60`, hard near `14/20`, Look 2",
        "  4. `a2/profile5` — $S = 0.8500$ (`+2.50 pp`), exact `37/60`, hard near `14/20`, Look 9",
        "  5. `a2/window86` — $S = 0.8500$ (`+2.50 pp`), exact `22/60`, hard near `14/20`, Look 8",
        "  6. `a2/vote5` — $S = 0.8250$ (`+0.00 pp`, does not exceed baseline), exact `1/60`, hard near `13/20`, Look 5",
        "  7. `a2/uniform5` — $S = 0.6833$ (`-14.17 pp`), exact `6/60`, hard near `12/20`, Look 3",
        "  8. `a2/proportional5` — $S = 0.6833$ (`-14.17 pp`), exact `0/60`, hard near `12/20`, Look 4",
        "- **Recommended finalist:** **`a2/window2`** (run `20261217T084538Z-0a78983506c24d929b1657690801809b`) strictly exceeds baseline on tuning $S$ and wins the predeclared exact-hit tie-break without exact-hit sacrifice or MAE increase. **Explicit caveat:** `a2/window2` differs from H1 (`a2/window5`), is exploratory until independently confirmed on the lead's 240-map frozen holdout, and showed only `+0.62 pp [0.00, +1.88]` on reserved `480..719` (`+0.42 pp` on fit `0..479`).",
        "",
        "## 3. Reserved Training Diagnostics (`training(480..719)`, $n = 240$, 80/level, 82/86 triples)",
        "",
        "Paired stratified within-level bootstrap: seed `20261217`, `10,000` repetitions, 16 predeclared contrasts. Run ID: `ffc969f17432455ab24ece45750d55a1`.",
        "",
        "| Variant | Easy Near | Med Near | Hard Near | Weighted $S$ | Paired $\\Delta S$ vs Base (95% CI, pp) | Pooled Exact | Off-Grid | Cov-Pres Shifts (W/L) | Truth-Trade Shifts (W/L) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    diag_order = [
        "baseline", "window5", "uniform5", "proportional5", "vote5",
        "window2", "window3", "window86", "profile5",
        "uwindow5", "window5_eqratio", "vote5_eqratio",
    ]
    for vn in diag_order:
        m = diag["variant_metrics"][vn]
        if vn == "baseline":
            diff_str = "0.00 (ref)"
            cp_str = "-"
            tt_str = "-"
        else:
            cname = f"{vn}_vs_baseline"
            if cname in diag["paired_contrasts"]:
                pc = diag["paired_contrasts"][cname]
                diff_str = f"{pc['diff_pp']:+.2f} [{pc['ci_2p5_pp']:+.2f}, {pc['ci_97p5_pp']:+.2f}]"
            else:
                diff_str = f"{100*(m['overall']-diag['variant_metrics']['baseline']['overall']):+.2f} (ctrl)"
            sh = diag["shift_decomposition"][vn]["breakdown"]
            cp = sh["coverage_preserving"]
            tt = sh["truth_trading"]
            cp_str = f"{cp['n']} ({cp['near_wins']}/{cp['near_losses']})"
            tt_str = f"{tt['n']} ({tt['near_wins']}/{tt['near_losses']})"
        lines.append(
            f"| `{vn}` | {m['easy']['near']:.3f} | {m['medium']['near']:.3f} | {m['hard']['near']:.3f} | "
            f"{m['overall']:.4f} | {diff_str} | {m['pooled_exact_count']}/240 | {m['off_grid_count']}/240 | {cp_str} | {tt_str} |"
        )

    lines += [
        "",
        "## 4. H2 Mechanism Contrasts (Reserved `480..719` Paired Bootstrap & Tuning Aggregates)",
        "",
        "| Contrast | Mechanism Tested | Tuning $\\Delta S$ (pp, no CI) | Reserved `480..719` $\\Delta S$ (95% CI, pp) |",
        "|---|---|---:|---:|",
    ]
    t_s = {r["spec"]: r["overall"] for r in tuning_rows}
    mech = [
        ("`vote5 - uniform5`", "Gap weighting at fixed K=5 (voting)",
         100 * (t_s["a2/vote5"] - t_s["a2/uniform5"]), diag["paired_contrasts"]["vote5_vs_uniform5"]),
        ("`proportional5 - uniform5`", "Literal max(r,0) vs uniform at fixed K=5",
         100 * (t_s["a2/proportional5"] - t_s["a2/uniform5"]), diag["paired_contrasts"]["proportional5_vs_uniform5"]),
        ("`window5 - vote5`", "Joint box utility vs conditional-mean voting (fixed weights)",
         100 * (t_s["a2/window5"] - t_s["a2/vote5"]), diag["paired_contrasts"]["window5_vs_vote5"]),
        ("`window5 - uwindow5`", "Gap weighting at fixed K=5 (joint utility; train-only ctrl)",
         None, diag["paired_contrasts"]["window5_vs_uwindow5"]),
        ("`window5 - window5_eqratio`", "Unequal 20/42/24 ratio prior sensitivity (train-only ctrl)",
         None, diag["paired_contrasts"]["window5_vs_window5_eqratio"]),
        ("`profile5 - window5`", "Profiled Gaussian vs linear correlation score family",
         100 * (t_s["a2/profile5"] - t_s["a2/window5"]), diag["paired_contrasts"]["profile5_vs_window5"]),
    ]
    for name, desc, tdiff, pc in mech:
        td = "N/A (train ctrl)" if tdiff is None else f"{tdiff:+.2f} pp"
        lines.append(f"| {name} | {desc} | {td} | {pc['diff_pp']:+.2f} pp `[{pc['ci_2p5_pp']:+.2f}, {pc['ci_97p5_pp']:+.2f}]` |")

    (curated_dir / "summary.md").write_text("\n".join(lines) + "\n")

    # Master ledger notes/a2/ledger.md covering all 13 runs (4 non-runner + 9 tuning)
    ledger = [
        "# Complete Experiment Ledger — A2",
        "",
        "Every attempted computational job in this assignment (including 1 failed CLI import-path attempt, 3 non-runner training/diagnostic jobs, and all 9 canonical tuning looks).",
        "",
        "| # | Run ID | Kind / Split | Target / Mode | Git SHA | Status | Wall (s) | Key Outcome | Ledger File |",
        "|---:|---|---|---|---|---|---:|---|---|",
        "| 1 | `ad384320c8b345fe85137de27a125f2a` | Non-runner (`train 0..11`) | `fit.py --mode parity` | `a4d1025e` | **failed** | <1.0 | `ModuleNotFoundError: evaluation` (fixed in `e9ea5f4b`) | [ad384320...md](ad384320c8b345fe85137de27a125f2a.md) |",
        "| 2 | `e50e060483464829a1b9e9df94420061` | Non-runner (`train 0..11`) | `fit.py --mode parity` | `e9ea5f4b` | complete | 4.72 | 12/12 exact parity (`0` mismatches); ~35.7 ms gen, 5.8 ms score | [e50e0604...md](e50e060483464829a1b9e9df94420061.md) |",
        "| 3 | `a64fb4df82064b1fb4b32b02b622c7fd` | Non-runner (`train 0..479`) | `fit.py --mode fit` | `e9ea5f4b` | complete | 25.28 | `beta_lin=55.7689`, `beta_prof=38.3278`, `p_ref=0.90625`, 480/480 parity | [a64fb4df...md](a64fb4df82064b1fb4b32b02b622c7fd.md) |",
        "| 4 | `ffc969f17432455ab24ece45750d55a1` | Non-runner (`train 480..719`) | `diagnostics.py` (reserved) | `fcc01b65` | complete | 15.67 | Oracle K=5 96.3%; `window5` +1.87 pp `[-1.04,+5.00]`; Brier -0.0221 | [ffc969f1...md](ffc969f17432455ab24ece45750d55a1.md) |",
    ]
    for idx, r in enumerate(tuning_rows, 5):
        ledger.append(
            f"| {idx} | `{r['run_id']}` | Canonical `tune` (Look {r['look']}/9) | `{r['spec']}` | `{common['revision'][:8]}` | "
            f"{r['status']} | {r['total_seconds']:.2f} | $S={r['overall']:.4f}$ ({r['diff_vs_baseline_pp']:+.2f} pp), exact {r['pooled_exact_count']}/60 | "
            f"[{r['run_id'][:20]}...md]({r['run_id']}.md) |"
        )
    tot_tuning_s = sum(r["total_seconds"] for r in tuning_rows)
    ledger += [
        "",
        f"**Tuning compute total:** {tot_tuning_s:.1f} s across 9 looks. **Training/diagnostics total:** 45.7 s. **Unit & protocol tests:** ~100 s. **Cumulative session compute:** < 4.5 minutes (well under the 45-minute budget).",
    ]
    (notes_dir / "ledger.md").write_text("\n".join(ledger) + "\n")
    print(f"Exported 9 curated run JSONs, summary.json, summary.md, 9 per-run notes, and ledger.md.")


if __name__ == "__main__":
    main()
