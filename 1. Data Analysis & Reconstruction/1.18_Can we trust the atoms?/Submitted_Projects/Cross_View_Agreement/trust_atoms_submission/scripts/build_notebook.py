"""Generate notebooks/submission.ipynb (nbformat) and execute it in place (nbclient).

    python -I -B scripts/build_notebook.py            # build + execute (Path A, cached results)
    python -I -B scripts/build_notebook.py --no-exec  # build only
    python -I -B scripts/build_notebook.py --nb-out review/submission_rerun.ipynb   # execute into a copy

The notebook reads cached results, re-checks hashes, re-applies the frozen selection rule to the
cached validation numbers, and regenerates figures into outputs/notebook_figures/ and
outputs/figures_supplementary/. It never overwrites the original figures or results.
Independent recomputation from NPZ data (Path B) is scripts/reproduce_all.py; the notebook can
call it when RECOMPUTE = True (off by default).
"""
import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks/submission.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Can we trust the atoms? — Raw/Gaussian cross-view agreement as a failure indicator

**ML for Microscopy Hackathon 3, challenge 1.18.** Starter: `DL4EM/michack3-trustworthy-atoms`
@ `cd3a286`.

**Question.** One fixed, classical atom-column finder (the official starter baseline) is run on two
views of the same image: the raw image and a Gaussian-smoothed copy (σ = 1 px). Does *disagreement*
between the two detection sets indicate when the measurement has failed, and does fusing the views
improve detection or localization? The primary contribution is a **reliability assessment** (which
images can be trusted), not a higher F1.

**What this notebook is.** *Path A — reproduction from cached results.* It verifies hashes, reads the
frozen-evaluation outputs, re-applies the frozen selection rule to the cached validation numbers,
prints the tables, and regenerates the figures into new directories. It does **not** re-run the
detector.

*Path B — independent recomputation* (`scripts/reproduce_all.py`) recomputes every detection,
fusion, score and official metric from the prepared NPZ data into a fresh directory (all except the descriptive post-hoc
analyses) and compares the result exactly with the cached outputs. Section 8 shows its report and can launch it
(`RECOMPUTE = True`).

**Order of work (enforced by hashes).** Validation-only selection → configuration frozen
(`config/frozen_config.json`) → one final evaluation on synthetic test + experimental → descriptive
post-hoc analyses → pre-registered held-out synthetic replication (`config/replication_protocol.json`).

*Chronology caveat.* **Prior exposure before the formal freeze (disclosed).** Exploratory analyses (the earlier
"Pampam" notes, 15 Dec 2026) had already been run on the same 10 experimental images:
* the official Raw and Gaussian baselines;
* an exploratory Raw+Gaussian union (F1 0.9457);
* the image-level Agreement and Combined (τ = 0.5 px) scores, with their Spearman correlations
  against F1 and localization error;
* an exploratory detector-threshold tuning (σ = 0.7, threshold 0.15, min_distance 5; F1 0.9569),
  which was not adopted.

These explorations informed the study design, including the choice of Combined with a fixed
τ = 0.5 px as the primary hypothesis and the filtered-union candidate grid. The aggregate Raw and
Gaussian synthetic-test metrics published in the starter documentation (`docs/baseline-results.md`)
had also been seen.

The subsequent frozen pipeline then worked as follows:
* the configuration was selected on synthetic validation only and frozen;
* every synthetic-test and experimental result was then computed reproducibly by the frozen pipeline;
* no per-image synthetic-test output, fusion candidate or reliability score on the synthetic test
  set was computed before the freeze.

The experimental results are therefore **not an independent confirmatory test**. The experimental
reliability correlations reported here are identical to the exploratory values. The experimental
set must not be regarded as unseen.
A technical regression check (`scripts/s01_regression_experimental.py`) also re-ran the official
baselines on the experimental images shortly before the freeze.
""")

code(r"""
import hashlib, json, subprocess, sys, platform
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd()
assert (ROOT / "config/frozen_config.json").exists(), "run the notebook with the michack3 directory as working directory"
sys.path.insert(0, str(ROOT / "src"))
from trust_atoms import core
from atoms_challenge.data import read_manifest

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
J = lambda p: json.loads((ROOT / p).read_text(encoding="utf-8"))
print(sys.executable); print(sys.version); print(platform.platform())
import scipy, matplotlib; print("numpy", np.__version__, "| scipy", scipy.__version__, "| pandas", pd.__version__, "| matplotlib", matplotlib.__version__)
""")

md("## 1. Integrity checks")
code(r"""
cfg = J("config/frozen_config.json")
checks = {
    "frozen_config sha256 matches recorded": sha(ROOT/"config/frozen_config.json") == (ROOT/"config/frozen_config.sha256").read_text().split()[0],
    "replication_protocol sha256 matches recorded": sha(ROOT/"config/replication_protocol.json") == (ROOT/"config/replication_protocol.sha256").read_text().split()[0],
    "selected method definition unchanged": cfg["selected_method"] in core.CANDIDATES,
    "fusion radius / tau unchanged": core.FUSION_RADIUS == cfg["fusion"]["radius_px"] and core.TAU == cfg["confidence"]["tau_px"],
    "dataset integrity log PASS": J("logs/dataset_integrity.json").get("status") == "PASS",
    "replication integrity log PASS": J("logs/replication_integrity.json").get("status") == "PASS",
}
for p, h in cfg["method_code_sha256"].items():
    checks[f"method code unchanged: {p}"] = sha(ROOT/p) == h
# original results/figures/tables unchanged since the post-hoc diagnostics recorded their hashes
recorded = J("outputs/post_hoc_diagnostics.json")["output_sha256"]
changed = [p for p, h in recorded.items() if sha(ROOT/p) != h]
checks[f"{len(recorded)} original outputs unchanged (figures, tables, results)"] = not changed
display(pd.Series(checks, name="pass").to_frame())
print("frozen_config sha256:", sha(ROOT/"config/frozen_config.json"))
print("frozen at (UTC):", cfg["frozen_at_utc"], "| starter commit:", cfg["source_version"]["starter_commit"])
assert all(checks.values()), changed
""")

md("## 2. Data")
code(r"""
rows = []
for name, d, split in [("synthetic validation", "ladder-30", "validation"), ("synthetic test", "ladder-30", "test"),
                       ("experimental", "experimental", "test"), ("replication (supplementary)", "ladder-replication", "replication")]:
    m = read_manifest(ROOT/"data/prepared"/d, split)
    rows.append({"set": name, "images": len(m), "base scenes": len({r["group_id"] for r in m}),
                 "noise levels": len({r["noise_level"] for r in m})})
display(pd.DataFrame(rows))
""")
md(r"""
Synthetic data: 12 noise variants of each base scene (`noise-00` least noisy … `noise-11`); the
validation/test split is by base scene (sha256 rule of the starter), so no scene appears in both.
Experimental: 10 images with *approximate* reference coordinates (official starter labels).
Replication: base scenes 30–499 of the same procedural generator, converted with a data-only
pickle parser (bit-exact gate against the 30 official scenes).
""")

md("## 3. Validation-only selection (frozen before any synthetic-test evaluation)")
code(r"""
V = J("outputs/validation/validation_results.json")
tab = pd.DataFrame(V["candidates_table"]).T[["tp","fp","fn","precision","recall","f1","mean_error_px","median_error_px","n_failures"]]
display(tab.astype({"tp":int,"fp":int,"fn":int,"n_failures":int}).round(4))
# Re-apply the frozen selection rule to the cached numbers
simp = {c["name"]: c["simplicity"] for c in core.CANDIDATES}
reps = V["selection_trace"]["representatives"]
selected, trace = core.select_candidate([{"name": n, "simplicity": simp[n], "f1": V["candidates_table"][n]["f1"],
                                          "mean_error_px": V["candidates_table"][n]["mean_error_px"]} for n in reps])
print("identical-policy groups:", V["selection_trace"]["identical_policy_groups"])
print("re-applied rule selects:", selected, "| frozen config:", cfg["selected_method"]["name"])
print("published starter baselines reproduced:", {k: v["match"] for k, v in V["published_baseline_check"].items()})
assert selected == cfg["selected_method"]["name"] == "gaussian_only"
""")
md(r"""
Rule: maximize pooled validation F1; candidates within 0.002 of the maximum are eligible; lowest
pooled mean matched error wins (errors within 0.001 px tied → simplest). Only Gaussian-only was
eligible. Filtered union keeps matched columns (Gaussian coordinate) and keeps unmatched columns
from *either* view only if that view's per-column confidence is ≥ t. Union and filtered union
(t = 0.5) produced identical outputs and were merged. The
pre-registered *primary hypothesis* for reliability was the **Combined** score
(agreement × exp(−median displacement / 0.5 px)); Agreement, the official confidences and random
ranking were comparators. Combined was fixed in the frozen configuration, but chosen after
exploratory analyses on the experimental images (chronology caveat, top).
""")

md("## 4. Final evaluation — detection and localization (official evaluator)")
code(r"""
R = J("outputs/final_results.json")
order = ["raw","gaussian_only","union","filtered_union_t0.5","filtered_union_t0.7","filtered_union_t0.85"]
def methods_df(ds):
    out = []
    for m in order:
        t = R[ds]["methods_table"][m]
        row = {"method": m, "TP": t["tp"], "FP": t["fp"], "FN": t["fn"], "F1": t["f1"], "mean err px": t["mean_error_px"],
               "median err px": t["median_error_px"], "failures (F1<0.8)": t["n_failures"]}
        if "grouped_bootstrap_ci" in t:
            ci = t["grouped_bootstrap_ci"]
            row["F1 95% CI"] = f"[{ci['f1_ci'][0]:.4f}, {ci['f1_ci'][1]:.4f}]"
            row["err 95% CI"] = f"[{ci['mean_error_ci'][0]:.4f}, {ci['mean_error_ci'][1]:.4f}]"
        out.append(row)
    return pd.DataFrame(out).set_index("method").round(4)
display(Markdown("**Synthetic test** (21 base scenes, 252 images; CI = base-scene bootstrap, 2000 resamples)")); display(methods_df("synthetic_test"))
display(Markdown("**Experimental** (10 images, approximate references)")); display(methods_df("experimental"))
""")
code(r"""
pn = R["synthetic_test"]["strata"]
noise = pd.DataFrame({m: {lv: v["f1"] for lv, v in pn[m]["by_noise"].items()} for m in ("raw","gaussian_only","union")})
noise_err = pd.DataFrame({m + " err": {lv: v["mean_error_px"] for lv, v in pn[m]["by_noise"].items()} for m in ("raw","gaussian_only","union")})
fails = pd.DataFrame({m + " fails": {lv: v["n_failures"] for lv, v in pn[m]["by_noise"].items()} for m in ("raw","gaussian_only","union")})
display(Markdown("**Synthetic test by nominal noise level** (pooled F1, mean error, failures; 21 images per level)"))
display(pd.concat([noise, noise_err, fails], axis=1).round(4))
""")

md("### Figures (regenerated from cached results into `outputs/notebook_figures/`)")
code(r"""
NBFIG = ROOT / "outputs/notebook_figures"
r = subprocess.run([sys.executable, "-I", "-B", "scripts/s05_figures.py", "--out", str(NBFIG)], cwd=ROOT, capture_output=True, text=True)
print(r.stdout[-500:], r.stderr[-2000:]); assert r.returncode == 0
same = {f: sha(NBFIG/f) == sha(ROOT/"outputs/figures"/f) for f in
        ["fig1_detection_localization_tradeoff.png", "fig2_reliability_vs_coverage.png", "fig3_spatial_reliability.png", "fig3_examples.json"]}
print("regenerated PNG/JSON byte-identical to the original figures:", same)
print("(PDFs embed a creation timestamp and are therefore not compared byte-wise.)")
""")
code(r"""display(Image(filename=str(NBFIG/"fig1_detection_localization_tradeoff.png"), width=900))""")
md(r"""
**Figure 1.** Gaussian-only gives the best synthetic F1 (few extra columns) at a cost in missed
columns; union/filtered union recover misses but import Raw false positives (filtered union also
discards low-confidence unmatched Gaussian detections, most of them correct). On the 10 experimental
images Union has the higher F1 (0.946 vs 0.927) — the full-set ranking of fusion vs Gaussian-only
differs between domains, and the experimental difference rests on 10 images with approximate labels.
""")

md("## 5. Reliability — does the ranking put failures last?")
code(r"""
def spearman_df(ds):
    out = {}
    for s in ("official_gaussian","official_raw","agreement","combined"):
        x = R[ds]["reliability"][s]
        out[s] = {"rho(score, F1)": x["spearman_f1"]["rho"], "F1 CI": f"[{x['spearman_f1']['ci_low']:+.3f}, {x['spearman_f1']['ci_high']:+.3f}]",
                  "rho(score, mean err)": x["spearman_mean_error"]["rho"], "err CI": f"[{x['spearman_mean_error']['ci_low']:+.3f}, {x['spearman_mean_error']['ci_high']:+.3f}]"}
    return pd.DataFrame(out).T
def coverage_df(ds):
    out = []
    for s in ("official_gaussian","official_raw","agreement","combined","random"):
        for p in R[ds]["reliability"][s]["official_curve"]:
            out.append({"score": s, "coverage": p["coverage"], "accepted": p["accepted_images"],
                        "failure rate": p["accepted_failure_rate"], "F1": p["f1"], "mean err px": p["mean_error_px"]})
    return pd.DataFrame(out).set_index(["score","coverage"]).round(4)
for ds in ("synthetic_test", "experimental"):
    display(Markdown(f"**{ds}: Spearman (base-scene bootstrap CI)**")); display(spearman_df(ds))
display(Markdown("**Synthetic test: selective curves (official coverages)**")); display(coverage_df("synthetic_test"))
""")
code(r"""display(Image(filename=str(NBFIG/"fig2_reliability_vs_coverage.png"), width=1000))""")
md(r"""
**Figure 2.** All rankings are applied to the *same* final (Gaussian-only) predictions. On the
synthetic test set there is only **one** official failure in 252 images, so failure-rate curves are
nearly uninformative there; Spearman correlations and the accepted-image error curves carry the
signal. Agreement and Combined track per-image F1 and error far better than the official
image confidence (which is nearly flat in F1 and is saturated on the failure image, see Section 6).
On the experimental images there are no failures. There the official confidences have the
strongest error correlations (ρ = −0.85 Gaussian view, −0.87 Raw view), Combined is weaker (−0.75), and Agreement's correlation is
in the wrong direction (+0.18) — n = 10 with approximate labels, so this is indicative only.
""")

md("## 6. Failure and spatial analysis")
code(r"""display(Image(filename=str(NBFIG/"fig3_spatial_reliability.png"), width=1000)); print(J("outputs/figures/fig3_examples.json"))""")
md(r"""
**Figure 3 caption note (post hoc).** In experimental image 00007 all 13 Gaussian false positives
lie within 2 px of the image border and are detected by both views. Across the experimental set all
51 Gaussian false positives are within 2 px of the border (1 of 651 true positives). This suggests a
boundary/annotation-convention effect for edge columns, **not** a confirmed annotation error.
""")
code(r"""
D = J("outputs/post_hoc_diagnostics.json"); P = J("outputs/posthoc/posthoc_results.json")
print("experimental border FPs:", D["experimental_border_fp"]["gaussian"], "| by image (total, border):", D["experimental_border_fp"]["gaussian_fp_by_image(total,border)"])
print("synthetic-test failure:", D["synthetic_failures"])
print("rank of that failure (1 = most confident):", D["failure_rank_1_is_most_confident"])
sat = P["synthetic_test"]["saturation"]
print("synthetic test images with official noise estimate exactly 0:", sat["n_noise_eq_0"], list(sat["images_noise_eq_0"]))
roi = P["experimental"]["border_roi_diagnostic"]
display(Markdown(f"**POST HOC border ROI** ({roi['rule']}; {roi['references_in_roi']}/{roi['references_total']} references kept)"))
display(pd.DataFrame(roi["methods"]).T[["tp","fp","fn","f1","mean_error_px"]].round(4))
""")
md(r"""
*Post hoc (mechanism).* The single synthetic-test failure (`ladder-00010-noise-11`) is a *saturation* case: the official
noise estimate (MAD of a high-pass residual) is exactly 0 because most pixels sit at the clipped
minimum, so the official per-column confidence becomes 1 and the official image confidence ranks
this failure as the **most** trustworthy image (rank 1/252). Agreement ranks it 243/252 and Combined
201/252. With a symmetric 4 px border region of interest (post hoc), the 51 experimental Gaussian
false positives disappear and Raw/Union exceed Gaussian-only in F1 because Gaussian smoothing misses
interior columns — on experimental data, disagreement mostly marks genuine columns suppressed by
smoothing, whereas on synthetic data it mostly marks spurious Raw detections.
""")

md("## 7. Supplementary: held-out synthetic replication (470 scenes) and post-hoc analyses")
md(r"""
Pre-registered in `config/replication_protocol.json` before any replication outcome existed; frozen
method, no tuning. Same procedural generator as the benchmark — this tests sampling variability of
the synthetic conclusions, **not** experimental validation or real-world generalization. The
`raw_count` comparator (−number of Raw detections) is post hoc; its direction was fixed in the
protocol before evaluation.
""")
code(r"""
RP = J("outputs/replication/replication_results.json")
rows = []
for m in ("raw","gaussian_only","union"):
    t = RP["methods_table"][m]; ci = t["grouped_bootstrap_ci"]
    rows.append({"method": m, "TP": t["tp"], "FP": t["fp"], "FN": t["fn"], "F1": t["f1"],
                 "F1 95% CI": f"[{ci['f1_ci'][0]:.4f}, {ci['f1_ci'][1]:.4f}]", "mean err": t["mean_error_px"],
                 "median err": t["median_error_px"], "failures": t["n_failures"]})
display(pd.DataFrame(rows).set_index("method").round(4))
print("scenes with >=1 failure:", RP["scene_variation_final"]["n_scenes_with_failure"], "of", RP["n_scenes"])
cmp = []
for s in ("official_gaussian","official_raw","agreement","combined","raw_count","random"):
    for name, res in (("original test", R["synthetic_test"]["reliability"] if s != "raw_count" else P["synthetic_test"]["ranking"]), ("replication", RP["reliability"])):
        x = res[s]; c25 = x["official_curve"][0]
        cmp.append({"score": s, "set": name, "rho F1": x.get("spearman_f1", {}).get("rho"), "rho err": x.get("spearman_mean_error", {}).get("rho"),
                    "fail rate @25%": c25["accepted_failure_rate"], "mean err @25%": c25["mean_error_px"]})
display(Markdown("**Rankings on the final predictions: original test vs replication**"))
display(pd.DataFrame(cmp).set_index(["score","set"]).round(4))
""")
code(r"""
r = subprocess.run([sys.executable, "-I", "-B", "scripts/s11_supplementary_figure.py"], cwd=ROOT, capture_output=True, text=True)
assert r.returncode == 0, r.stderr
display(Image(filename=str(ROOT/"outputs/figures_supplementary/figS1_replication_reliability.png"), width=1000))
""")
code(r"""
W = RP["within_noise_spearman"]
display(Markdown("**Within-noise-level Spearman ρ(score, F1), replication (470 images per level)**"))
display(pd.DataFrame({s: {lv: W[lv][s]["rho_f1"] for lv in W} for s in ("official_gaussian","agreement","combined","raw_count")}).round(3))
S = RP["saturation"]
print(f"replication images with official noise estimate == 0: {S['n_images_noise_eq_0']} (failures among them: {S['saturated_failures']})")
display(pd.DataFrame(S["saturated_images"])[["image_id","f1","official_gaussian","agreement","noise"]].round(3).head(20))
""")
code(r"""
col = {("original test", v): P["synthetic_test"]["column_level"][v] for v in ("raw","gaussian")}
col.update({("replication", v): RP["column_level"][v] for v in ("raw","gaussian")})
col.update({("experimental", v): P["experimental"]["column_level"][v] for v in ("raw","gaussian")})
keys = ["n","fp","fp_rate_single_view","single_view_flag_recall_of_fp","auroc_fp_single_view_flag","matched_tp_spearman_disp_vs_ref_error"]
display(Markdown("**POST HOC column level: does 'detected in one view only' flag false positives?**"))
display(pd.DataFrame(col).T[keys].round(3))
""")
md(r"""
*Post hoc, descriptive.* Column-level reading: the single-view flag is a strong false-positive detector **for the Raw view**
(most Raw-only columns are false positives), but it barely discriminates errors in the **final
Gaussian output** (AUROC ≈ 0.56–0.58 synthetic, ≈ 0.5 experimental). Cross-view disagreement is
therefore an image-level warning signal rather than a per-column error detector for the output.
""")

md("## 8. Independent recomputation (Path B)")
code(r"""
RECOMPUTE = False            # True: recompute everything from NPZ data (~40 s; ~5 min with replication)
INCLUDE_REPLICATION = False
if RECOMPUTE:
    import datetime
    out = ROOT / "reproduction" / ("notebook_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    cmd = [sys.executable, "-I", "-B", "scripts/reproduce_all.py", "--out", str(out)] + (["--include-replication"] if INCLUDE_REPLICATION else [])
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True); print(r.stdout[-3000:], r.stderr[-2000:])
    report_path = out / "reproduction_report.json"
else:
    report_path = ROOT / "reproduction/full_check/reproduction_report.json"
if report_path.exists():
    rep = json.loads(report_path.read_text())
    print("report:", report_path.relative_to(ROOT), "| verdict:", rep["verdict"], "| replication included:", rep["replication_included"])
    print("validation re-selects frozen method:", rep["checks"]["validation_reselects_frozen_method"], "| runtime s:", rep["runtime_s"])
    display(pd.DataFrame({k: {"exact match": v.get("identical", v.get("all_identical")),
                              "detail": f"{v['n_identical']}/{v['n_files']} files byte-identical" if "n_files" in v else f"{v['n_differences']} differences"}
                          for k, v in rep["comparisons"].items()}).T)
else:
    print("No reproduction report found; run: python -I -B scripts/reproduce_all.py --out reproduction/<new> [--include-replication]")
""")

md(r"""
## 9. Conclusions

1. **Fusion did not help on synthetic data.** Gaussian-only was selected on validation and remained
   best on the synthetic test set and in the 470-scene replication; union/filtered fusion imports
   Raw false positives. On the 10 experimental images Union had a higher F1 than Gaussian-only, and
   inside a border ROI (post hoc) Raw and Union both exceeded Gaussian-only — the detection ranking is
   domain dependent.
2. **Cross-view agreement is the most useful image-level failure indicator on synthetic data.**
   Agreement had the strongest correlation with per-image F1 on the original test set and in the
   replication, and the lowest replication failure rate among retained images at 25% coverage. The
   pre-registered primary, **Combined**, was supported for error ranking (lowest mean matched error
   at 25% coverage) but not as uniformly best: its F1 correlation and failure rate were worse than
   Agreement's. Agreement is not retrospectively redefined as primary.
3. **The official image confidence is unreliable as a failure ranking** on synthetic data: it
   correlates weakly or negatively with F1, and it saturates (noise estimate = 0) on heavily clipped
   images, all of which were failures, ranking them as most trustworthy.
4. **Meaning of disagreement differs by domain.** Synthetic: mostly spurious Raw detections.
   Experimental: mostly genuine columns suppressed by smoothing. Agreement also partly measures
   image difficulty through the Raw view.

## 10. Limitations

* Only 10 experimental images with approximate references; no experimental failures, so failure
  ranking cannot be assessed experimentally. Synthetic results (including the replication) do not
  resolve experimental domain shift.
* One official failure in the 252-image synthetic test set; the replication (145 failures) is the
  better-powered synthetic estimate but uses the same generator.
* Within-noise-level results show information beyond the *nominal* noise index, not independence
  from actual image noise characteristics.
* Agreement cannot detect common-mode failures, where both views are wrong. Six replication scenes
  fail even at `noise-00`, and Agreement places 2 of those 6 images among its 25% most-trusted
  (ranks 248 and 1366 of 5640).
* Border false positives are a hypothesis about annotation convention/boundary handling, not a
  confirmed label error. All Section 6–7 analyses marked post hoc are descriptive.
* The experimental images had been explored before the freeze: baselines, union, Agreement and
  Combined correlations, and threshold tuning (see the chronology caveat at the top). Experimental
  results are not an independent confirmatory test.
* Single classical detector, single smoothing scale, no learned models (by design of the scope).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                "language_info": {"name": "python"}})
ap = argparse.ArgumentParser(); ap.add_argument("--no-exec", action="store_true")
ap.add_argument("--nb-out", default=str(NB), help="where to write the notebook (default notebooks/submission.ipynb); "
                "reviewers should pass a different path so the frozen notebook is not rewritten")
a = ap.parse_args()
NB = Path(a.nb_out).resolve()
NB.parent.mkdir(parents=True, exist_ok=True)
if not a.no_exec:
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
nbf.write(nb, NB)
print("wrote", NB, "(executed)" if not a.no_exec else "(not executed)")
