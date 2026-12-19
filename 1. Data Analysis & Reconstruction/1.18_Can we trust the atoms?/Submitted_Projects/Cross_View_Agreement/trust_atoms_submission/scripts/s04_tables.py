"""Deterministic summary tables (CSV + markdown) from validation and final results."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trust_atoms import core  # noqa: E402

R = json.loads((ROOT / "outputs/final_results.json").read_text())
V = json.loads((ROOT / "outputs/validation/validation_results.json").read_text())
T = ROOT / "outputs/tables"
T.mkdir(parents=True, exist_ok=True)
md = []
f = lambda x, n=4: "" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))
SC = ["official_gaussian", "official_raw", "agreement", "combined", "random"]


def table(name, rows, title):
    core.write_csv(T / f"{name}.csv", rows)
    cols = list(rows[0])
    md.append(f"\n### {title}\n\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        md.append("| " + " | ".join(f(r[c]) for c in cols) + " |")


def methods_rows(tab):
    out = []
    for m in ["raw", "gaussian_only", "union", "filtered_union_t0.5", "filtered_union_t0.7", "filtered_union_t0.85"]:
        t = tab[m]
        row = {"method": m, "TP": t["tp"], "FP": t["fp"], "FN": t["fn"], "precision": t["precision"],
               "recall": t["recall"], "F1": t["f1"], "mean_err_px": t["mean_error_px"],
               "median_err_px": t["median_error_px"], "failures": t["n_failures"], "n_images": t["n_images"]}
        if "grouped_bootstrap_ci" in t:
            row["F1_CI95"] = "[{:.4f}, {:.4f}]".format(*t["grouped_bootstrap_ci"]["f1_ci"])
            row["err_CI95"] = "[{:.4f}, {:.4f}]".format(*t["grouped_bootstrap_ci"]["mean_error_ci"])
        out.append(row)
    return out


table("validation_methods", methods_rows(V["candidates_table"]), "Synthetic validation (9 scenes, 108 images): candidates")
for ds, label in [("synthetic_test", "Synthetic test (21 scenes, 252 images)"), ("experimental", "Experimental (10 images)")]:
    D = R[ds]
    table(f"{ds}_methods", methods_rows(D["methods_table"]), f"{label}: all methods (selection frozen on validation)")
    rows = []
    for s in SC:
        for c in D["reliability"][s]["official_curve"]:
            rows.append({"score": s, "coverage": c["coverage"], "accepted": c["accepted_images"],
                         "total": c["total_images"], "failure_rate": c["accepted_failure_rate"],
                         "reliable_yield": c["reliable_yield"], "F1": c["f1"], "mean_err_px": c["mean_error_px"]})
    table(f"{ds}_coverage", rows, f"{label}: reliability vs coverage, final method ({R['final_method']}), official scorer")
    rows = []
    for s in SC[:-1]:
        for c in D["reliability"][s]["tiebreak_random_official"]:
            rows.append({"score": s, "coverage": c["coverage"], "failure_rate_mean": c["accepted_failure_rate"],
                         "F1_mean": c["f1"], "mean_err_mean": c["mean_error_px"]})
    table(f"{ds}_coverage_random_tiebreak", rows, f"{label}: supplementary random tie-break (1000 seeds)")
    rows = []
    for s in SC[:-1]:
        a, b, t = D["reliability"][s]["spearman_f1"], D["reliability"][s]["spearman_mean_error"], D["reliability"][s]["ties"]
        rows.append({"score": s, "rho_F1": a["rho"], "F1_CI95": f"[{a['ci_low']:.3f}, {a['ci_high']:.3f}]",
                     "rho_err": b["rho"], "err_CI95": f"[{b['ci_low']:.3f}, {b['ci_high']:.3f}]",
                     "n_err_excluded": b["n_excluded_undefined"], "distinct_scores": t["n_distinct_scores"],
                     "images_in_ties": t["n_images_in_ties"], "zero_scores": t["n_zero_scores"]})
    table(f"{ds}_spearman", rows, f"{label}: Spearman (grouped bootstrap 95% CI) and ties")
    cs = D["column_level_summary"]
    rows = [{"stratum": k, **v} for k, v in cs.items() if isinstance(v, dict) and "fp_rate" in v]
    table(f"{ds}_column_fp_rates", rows, f"{label}: column-level FP rate by cross-view status (evaluation-only)")
    extra = {k: v for k, v in cs.items() if not (isinstance(v, dict) and "fp_rate" in v)}
    md.append(f"\n{label} column summary: `{json.dumps(extra)}`")
    nn = D["nn_diagnostic"]
    table(f"{ds}_nn_diagnostic", [{"method": m, **v} for m, v in nn.items()], f"{label}: nearest-neighbour duplicate diagnostic")
    cd = D["confidence_distributions"]
    rows = []
    for grp in ("per_column", "unmatched_per_column", "image_level"):
        for k, q in cd[grp].items():
            if q:
                rows.append({"set": f"{grp}:{k}", **{c: q[c] for c in ("n", "min", "p05", "median", "max", "mean")}})
    table(f"{ds}_confidence_distributions", rows, f"{label}: official confidence distributions (raw vs Gaussian)")
    md.append(f"\nUnmatched retained fraction by t: `{json.dumps(cd['unmatched_retained_fraction'])}`; zero-detection images: `{cd['zero_detection_images']}`; cross-view: `{D['cross_view_pooled']}`")

D = R["synthetic_test"]
rows = []
for lv in sorted(D["strata"]["raw"]["by_noise"]):
    row = {"noise": lv}
    for m, tag in (("raw", "raw"), ("gaussian_only", "gauss"), ("union", "union")):
        s = D["strata"][m]["by_noise"][lv]
        row.update({f"{tag}_F1": s["f1"], f"{tag}_err": s["mean_error_px"], f"{tag}_fail": s["n_failures"]})
    row.update({f"mean_{k}": v for k, v in D["noise_mean_scores"][lv].items()})
    w = D["within_noise_spearman"][lv]
    row.update({"rhoF1_offG": w["official_gaussian"]["rho_f1"], "rhoF1_comb": w["combined"]["rho_f1"],
                "rhoErr_offG": w["official_gaussian"]["rho_error"], "rhoErr_comb": w["combined"]["rho_error"]})
    rows.append(row)
table("synthetic_test_per_noise", rows, "Synthetic test per noise level (21 images each)")
rows = []
for g in sorted(D["strata"]["raw"]["by_scene"]):
    row = {"scene": g[-5:]}
    for m, tag in (("raw", "raw"), ("gaussian_only", "gauss"), ("union", "union")):
        s = D["strata"][m]["by_scene"][g]
        row.update({f"{tag}_F1": s["f1"], f"{tag}_err": s["mean_error_px"], f"{tag}_fail": s["n_failures"]})
    rows.append(row)
table("synthetic_test_per_scene", rows, "Synthetic test per base scene (12 variants each)")
md.append(f"\nScene variation: `{json.dumps(D['scene_variation'])}`")
e7 = [k for k in R["experimental"]["column_level_by_image"] if "00007" in k][0]
md.append(f"\nExperimental 00007 column-level: `{json.dumps(R['experimental']['column_level_by_image'][e7])}`")
(ROOT / "outputs/summary_tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
