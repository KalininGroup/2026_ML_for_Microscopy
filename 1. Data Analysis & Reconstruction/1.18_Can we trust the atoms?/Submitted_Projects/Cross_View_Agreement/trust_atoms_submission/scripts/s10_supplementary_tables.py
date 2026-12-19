"""Supplementary markdown tables: replication (held-out synthetic) + post-hoc Option B."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "outputs/replication/replication_results.json").read_text())
O = json.loads((ROOT / "outputs/final_results.json").read_text())["synthetic_test"]
P = json.loads((ROOT / "outputs/posthoc/posthoc_results.json").read_text())
md = ["# Supplementary results (separate from the official 30-scene benchmark)\n",
      "Replication = frozen method on held-out synthetic scenes 30-499 (same procedural generator). "
      "Rows marked POST HOC were motivated after viewing frozen results.\n"]
f = lambda x, n=4: "NA" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))

md.append("\n## Full-set metrics (official evaluator)\n\n| set | method | TP | FP | FN | F1 [95% CI] | mean err px [95% CI] | median err | failures / images |\n|---|---|---|---|---|---|---|---|---|")
for name, src in (("original test (21 scenes)", O["methods_table"]), ("replication (470 scenes)", R["methods_table"])):
    for m in ("raw", "gaussian_only", "union"):
        t = src[m]; ci = t["grouped_bootstrap_ci"]
        md.append(f"| {name} | {m} | {t['tp']} | {t['fp']} | {t['fn']} | {f(t['f1'])} [{ci['f1_ci'][0]:.4f}, {ci['f1_ci'][1]:.4f}] | "
                  f"{f(t['mean_error_px'])} [{ci['mean_error_ci'][0]:.4f}, {ci['mean_error_ci'][1]:.4f}] | {f(t['median_error_px'])} | {t['n_failures']} / {t['n_images']} |")

md.append("\n## Ranking the final (Gaussian-only) predictions\n\n| set | score | rho(F1) [CI] | rho(err) [CI] | cov | accepted | fail rate | reliable yield | F1 | mean err |\n|---|---|---|---|---|---|---|---|---|---|")
for name, rel_ in (("original test", {**O["reliability"], "raw_count": P["synthetic_test"]["ranking"]["raw_count"]}),
                   ("replication", R["reliability"])):
    for s in ("official_gaussian", "official_raw", "agreement", "combined", "raw_count", "random"):
        v = rel_[s]
        sp = v.get("spearman_f1"); se = v.get("spearman_mean_error")
        for c in v["official_curve"]:
            lab = s + (" (POST HOC)" if s == "raw_count" else "")
            rf = f"{sp['rho']:+.3f} [{sp['ci_low']:+.2f}, {sp['ci_high']:+.2f}]" if sp and c["requested_coverage"] == 0.25 else ""
            re_ = f"{se['rho']:+.3f} [{se['ci_low']:+.2f}, {se['ci_high']:+.2f}]" if se and c["requested_coverage"] == 0.25 else ""
            md.append(f"| {name} | {lab} | {rf} | {re_} | {c['coverage']:.2f} | {c['accepted_images']} | {f(c['accepted_failure_rate'])} | "
                      f"{f(c['reliable_yield'])} | {f(c['f1'])} | {f(c['mean_error_px'])} |")

md.append("\n## Within-noise-level Spearman, replication (470 scenes per level): rho(F1) / rho(err)\n\n| noise | Gauss F1 | Gauss fails | official_G | official_R | agreement | combined | raw_count (POST HOC) |\n|---|---|---|---|---|---|---|---|")
for lv, w in R["within_noise_spearman"].items():
    g = R["per_noise"][lv]["gaussian_only"]
    md.append(f"| {lv} | {g['f1']:.4f} | {g['n_failures']} | " + " | ".join(
        f"{w[s]['rho_f1']:+.2f} / {w[s]['rho_error']:+.2f}" for s in ("official_gaussian", "official_raw", "agreement", "combined", "raw_count")) + " |")

md.append("\n## Column-level discrimination of reference-unmatched (FP) detections (POST HOC)\n\n| set | view | FP rate agreed | FP rate single-view | flag recall of FPs | AUROC flag | AUROC instability | rho(disp, ref err) matched TP |\n|---|---|---|---|---|---|---|---|")
for name, cl in (("original test", P["synthetic_test"]["column_level"]), ("replication", R["column_level"]), ("experimental", P["experimental"]["column_level"])):
    for v in ("raw", "gaussian"):
        c = cl[v]
        md.append(f"| {name} | {v} | {f(c['fp_rate_matched'])} | {f(c['fp_rate_single_view'])} | {f(c['single_view_flag_recall_of_fp'])} | "
                  f"{f(c['auroc_fp_single_view_flag'], 3)} | {f(c['auroc_fp_instability(1-exp(-d/tau), single=1)'], 3)} | {f(c.get('matched_tp_spearman_disp_vs_ref_error'), 3)} |")

s = R["saturation"]
md.append(f"\n## Official-confidence saturation (POST HOC)\n\nReplication: noise==0 in {s['n_images_noise_eq_0']} images; official_G >= 1-1e-6 in "
          f"{s['n_images_official_gaussian_ge_1-1e-6']}; union {s['n_saturated_union']}, of which failures {s['saturated_failures']}.\n")
md.append("| image | noise level | F1 | official_G | agreement | frac pixels at min | frac residual = median |\n|---|---|---|---|---|---|---|")
for x in s["saturated_images"]:
    md.append(f"| {x['image_id'][-20:]} | {x['noise_level']} | {x['f1']:.3f} | {x['official_gaussian']:.6f} | {x['agreement']:.3f} | {x['frac_pixels_at_min']:.3f} | {x['frac_residual_equal_median']:.3f} |")
for ds in ("synthetic_test", "experimental"):
    md.append(f"\n{ds}: images with noise==0: {list(P[ds]['saturation']['images_noise_eq_0'])}")

md.append(f"\n## Border ROI diagnostic (POST HOC; symmetric {P['roi_margin_px']} px margin on predictions AND references)\n\n| set | method | refs in ROI | TP | FP | FN | F1 | mean err |\n|---|---|---|---|---|---|---|---|")
for ds in ("experimental", "synthetic_test"):
    b = P[ds]["border_roi_diagnostic"]
    for m, p in b["methods"].items():
        md.append(f"| {ds} | {m} | {b['references_in_roi']}/{b['references_total']} | {p['tp']} | {p['fp']} | {p['fn']} | {p['f1']:.4f} | {p['mean_error_px']:.4f} |")

md.append(f"\n## Replication failures (Gaussian-only, F1 < 0.8): {len(R['failures'])} of {R['n_images']}\n\n| image | noise | F1 | rank official_G | rank agreement | rank combined | rank raw_count |\n|---|---|---|---|---|---|---|")
for x in sorted(R["failures"], key=lambda x: x["f1"]):
    md.append(f"| {x['image_id'][-20:]} | {x['noise_level']} | {x['f1']:.3f} | {x['rank_official_gaussian']} | {x['rank_agreement']} | {x['rank_combined']} | {x['rank_raw_count']} |")
md.append(f"\nScene variation (final, replication): `{json.dumps(R['scene_variation_final'])}`; cross-view: `{R['cross_view_pooled']}`")
(ROOT / "outputs/supplementary_tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
