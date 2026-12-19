"""Generate notebooks/trustworthy_atoms.ipynb (executed afterwards with nbclient)."""

import nbformat as nbf

from trustatoms.data import ROOT

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("""# Can we trust the atoms? — a raw-data trust layer for enhanced STEM column measurements

Microscopy Hackathon 3, challenge 1.18. This notebook is the executable deliverable. It

1. checks the frozen method (hashes of every artefact),
2. runs the frozen pipeline **live** on the 10 ParticleLocSeg experimental images and on a small
   synthetic subset, scoring with the starter's official evaluator,
3. shows the full results (synthetic test: 404 scenes x 12 noise levels; experimental: 10
   images) computed by `scripts/predict.py` + `scripts/evaluate.py`, and
4. demonstrates how the trust layer flags columns that enhancement **invents** or **erases**,
   with calibrated positional uncertainty and image-level confidence.

Set `RUN_FULL = True` to recompute every number from scratch (several hours on 14 CPU cores).
Synthetic and experimental results are always reported separately.

**Running on a fresh clone (Colab, Linux, macOS).** All stored results, tables and figures are in
the repository, so the notebook runs without the data and shows them. The *live* cells (re-running
the frozen pipeline) additionally need the starter package and the prepared data:
`pip install -r requirements.txt`, install the starter
(`pip install -e "external/starter/michack3-trustworthy-atoms[synthetic]"`), `pip install -e .`
and prepare the data as in the README; otherwise they are skipped with a message.""")

code("""import json, subprocess, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, display, Markdown

ROOT = Path.cwd().resolve()
while not (ROOT / "configs" / "frozen.json").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
from trustatoms.freeze import check_frozen
frozen = check_frozen()   # raises if any artefact differs from the frozen hashes
print("Frozen at", frozen["frozen_at"], "commit", frozen["git_commit"][:8], "| primary method:", frozen["primary_method"])
print("Tuning data:", frozen["tuning_data"])
RUN_FULL = False
try:
    import atoms_challenge  # noqa: F401  (starter package: needed for live scoring)
    HAVE_DATA = (ROOT / "data" / "prepared" / "experimental").exists()
except ImportError:
    HAVE_DATA = False
print("Live cells:", "enabled" if HAVE_DATA else "skipped (no starter package / prepared data) - showing stored results")""")

md("""## 1. The method in one paragraph

* **F\\*** — a label-free, physics-motivated column finder: local shot-noise map, matched Gaussian
  filter, CFAR threshold in local-noise units, lattice-scaled disk non-maximum suppression and
  Gaussian-weighted centroid refinement. Parameters tuned on the synthetic *validation* split only.
* **Direct atom model** — a 3-seed U-Net ensemble predicting column heatmaps, trained only on the
  10 000-image ParticleLocSeg *training archive*.
* **Trust layer** — every candidate column (from the enhanced/learned output, from F\\* on raw, and
  from a permissive raw finder) is re-tested **against the raw counts**: a joint weighted
  least-squares model `I = background + Σ A_k PSF(x − p_k)` with Poisson–Gaussian weights gives a
  conditional likelihood-ratio statistic `z_k = A_k/σ(A_k)` (does the raw data need this column,
  given its neighbours?), the Cramér–Rao bound on its position and a local χ² of the residual.
  A gradient-boosted classifier with isotonic calibration turns these into `P(true column)`.
  The **enhancer-agnostic** version uses raw evidence only and was trained on classical
  enhancers; it is then applied unchanged to unseen learned enhancers.
* **Outputs** — per column: calibrated probability, positional σ (px) = calibrated CRLB, flags
  *unsupported* (reported but not supported by raw data → invented?) and *erased*
  (raw-supported but not reported); per image: confidence = calibrated predicted F1.
* **Primary submission (`fused`)** — keep candidates with `P > 0.5`.""")

md("## 2. Live run of the frozen pipeline on the experimental images")
code("""if HAVE_DATA:
    from trustatoms import pipeline
    from trustatoms.data import load_split
    from atoms_challenge.metrics import localization_metrics, pooled
    pipeline.load_state()
    exp = load_split("experimental", "test")
    live = {}
    for m in ["starter-raw", "starter-gaussian", "fstar", "fused"]:
        rows = []
        for r, im, ref in exp:   # references are used only for scoring, after prediction
            out = pipeline.run_method(m, im)
            rows.append(localization_metrics(out["xy"], ref, 2.0))
        p = pooled(rows)
        live[m] = p
        print(f"{m:18s} F1 {p['f1']:.4f}  matched error {p['mean_error_px']:.3f} px  FP {p['fp']:3d}  FN {p['fn']:3d}")
else:
    print("skipped: no prepared data")""")

md("""The official scorer (`atoms_challenge.run.evaluate`) applied to the CSVs written by
`scripts/predict.py` gives the same numbers (table below).""")

code("""def table(ds, methods):
    rep = json.loads((ROOT / "outputs" / "scores" / ds / "report.json").read_text())
    lines = ["| method | F1 [95% CI] | mean matched error (px) | FP | FN | images F1<0.8 | AURC (oracle) |", "|---|---|---|---|---|---|---|"]
    for m in methods:
        if m not in rep: continue
        a, b = rep[m]["all_images"], rep[m]["bootstrap"]
        lines.append(f"| {m} | {a['f1']:.4f} [{b['f1_ci'][0]:.4f}, {b['f1_ci'][1]:.4f}] | {a['mean_error_px']:.3f} | {a['fp']} | {a['fn']} | {rep[m]['n_failures']} | {rep[m]['aurc']:.4f} ({rep[m]['aurc_oracle']:.4f}) |")
    display(Markdown("\\n".join(lines)))
    return rep

METHODS = ["starter-raw", "starter-gaussian", "fstar", "enh-gaussian", "enh-median", "enh-tv", "enh-wavelet", "enh-nlm",
           "enh-bm3d", "enh-unet_denoise", "enh-nlm_sigma1", "enh-wavelet_sigma1", "heatmap", "fused"]
display(Markdown("### Experimental (10 images; CI resamples images — small sample)"))
rep_exp = table("experimental-test", METHODS)""")

md("""**Where it fails (experimental).** Every false positive of the primary method lies within 4 px of
the image edge and ≥ 9 px from any reference: the experimental references do not annotate
columns cut by the image border (the synthetic references do). The raw data supports these
columns (only 1 of 52 is flagged). A *post-hoc* secondary score that ignores a 3 px border for
predictions and references alike (never replacing the official score):""")
code("""ph = json.loads((ROOT / "outputs/scores/experimental-test/posthoc_border3.json").read_text())["methods"]
for m in ["starter-raw", "starter-gaussian", "fstar", "heatmap", "fused", "enh-nlm_sigma1"]:
    print(f"{m:18s} F1 {ph[m]['f1']:.4f}  err {ph[m]['mean_error_px']:.3f}  FP {ph[m]['fp']}  FN {ph[m]['fn']}")""")
code("""display(Image(filename=str(ROOT / "figures/fig_overlay_experimental.png"), width=1100))""")

md("""## 3. Synthetic test split (404 scenes × 12 noise variants, never used for any choice)

Same fixed finder F\\* applied to the raw image and to each enhanced image (controlled enhancer
comparison), the starter finder for reference, and the learned direct atom model. CIs resample
whole base scenes (all noise variants together).""")
code("""rep_syn = table("ladder-all-test", METHODS)""")
code("""display(Image(filename=str(ROOT / "figures/fig_enhancers_synthetic.png"), width=1100))""")

md("""## 4. Can we tell when enhancement fails?

* **Invented columns**: AUROC with which the *raw-evidence* trust probability separates false
  (unmatched) columns reported after enhancement from true ones. Learned enhancers (pink) were
  never seen by the trust model.
* **Calibration** of the per-column probability and **coverage** of the positional σ on held-out
  synthetic data.""")
code("""display(Image(filename=str(ROOT / "figures/fig_audit.png"), width=1100))
for m in ["fused", "heatmap", "fstar", "enh-unet_denoise", "enh-nlm_sigma1", "enh-tv"]:
    a = rep_syn.get(m, {}).get("audit", {})
    print(f"{m:18s} invented-AUROC {a.get('invented_auroc', float('nan')):.3f}  erased flags {a.get('erased_flags')} "
          f"(precision {a.get('erased_flag_precision')})  σ coverage {a.get('sigma_coverage')}")""")

md("""**Erased columns on real data.** A denoiser with a misspecified noise level (σ = 1 in the
Anscombe domain, a common default that is only valid at high counts) removes the weak columns
of the particle. The trust layer recovers them as *raw-supported but not reported*: on the 10
experimental images ~91 % of these flags coincide with reference columns.""")
code("""for m in ["enh-nlm_sigma1", "enh-tv", "enh-unet_denoise", "fstar"]:
    a = rep_exp[m]["audit"]
    print(f"{m:18s} FN {rep_exp[m]['all_images']['fn']:3d} | erased flags {a['erased_flags']:3d}, precision {a['erased_flag_precision']}")
display(Image(filename=str(ROOT / "figures/fig_erasure_experimental.png"), width=1100))""")

md("""## 5. Reliability versus retained coverage

Images ranked by the image confidence (calibrated predicted F1). Left: accepted failure rate
(F1 < 0.8); middle: pooled F1; right: matched error of the retained images.""")
code("""display(Image(filename=str(ROOT / "figures/fig_selective.png"), width=1100))
for ds, rep in [("synthetic test", rep_syn), ("experimental", rep_exp)]:
    for m in ["starter-gaussian", "fused"]:
        sel = rep[m]["official_selective"]
        print(ds, m, [(round(s["coverage"], 2), round(s["accepted_failure_rate"], 4), round(s["reliable_yield"], 4)) for s in sel])""")

md("""## 6. Live check on a synthetic subset

Two test scenes, all 12 noise variants, scored live (pooled detection and matched error).""")
code("""if HAVE_DATA:
    syn = [d for d in load_split("ladder-all", "test", max_groups=2)]
    for m in ["starter-gaussian", "fstar", "fused"]:
        rows = [localization_metrics(pipeline.run_method(m, im)["xy"], ref, 2.0) for r, im, ref in syn]
        p = pooled(rows); print(f"{m:18s} F1 {p['f1']:.4f} err {p['mean_error_px']:.3f} ({len(rows)} images)")
else:
    print("skipped: no prepared data")""")

md("""## 6b. Post-freeze stress tests (declared deviations, no tuning)

**Experimental dose ladder.** Each experimental image is binomially thinned to 30, 10, 3, 1 and
0.3 % of its counts (`scripts/make_dose_ladder.py`); references are unchanged. This tests the
frozen pipeline at low dose on real column shapes. **Wei benchmark** (94 raw images, other
materials and magnifications): run with post-freeze scale normalisation (dominant lattice period
resampled to the training scale) and tiled raw evidence for large images.""")
code("""display(Markdown("### Experimental dose ladder (60 images; CI resamples source images)"))
rep_dose = table("experimental-dose-test", ["starter-raw", "starter-gaussian", "fstar", "enh-nlm", "enh-nlm_sigma1", "enh-unet_denoise", "heatmap", "fused"])
display(Markdown("### Wei benchmark (94 images / 64 groups)"))
rep_wei = table("wei-experimental-test", ["starter-raw", "starter-gaussian", "fstar", "heatmap", "fused"])
sd = ROOT / "outputs/scores/wei-experimental-test/scale_diagnostic.json"
if sd.exists():
    print("scale diagnostic (post hoc):", json.loads(sd.read_text())["summary"])""")
md("""On Wei, the trust layer is **not** better than F\\* in F1: the scale estimate locks onto the
wrong period for sublattice structures (GaN dumbbells, WS2, Cr2O3), which explains most failures,
and 95 % σ-coverage drops to 0.80. The image confidence still ranks failures better (lower AURC).""")

md("""## 6c. Post-hoc changes after the judge review (declared; frozen numbers above stay the headline)

1. **Tie-break of the image confidence.** The isotonic map is a step function: ~50 % of synthetic
   images share its top value, so the official selective curve ordered them by file name. The
   `-tb` variants rank inside a plateau by the mean predicted positional σ
   (`scripts/posthoc_tiebreak.py`; rule and scale chosen on validation only). Full-coverage
   metrics are identical by construction.
2. **Erased-flag recall.** Precision of the *erased* flags depends on how many columns a method
   misses (base rate), so we also report the fraction of missed reference columns recovered
   by the flags and the review burden (flags per image).""")
code("""def sel_row(rep, m):
    s = {round(float(x["requested_coverage"]), 2): x for x in rep[m]["official_selective"]}
    return " | ".join(f"{s[c]['accepted_failure_rate']:.4f} / {s[c]['mean_error_px']:.3f}" for c in (0.25, 0.5, 0.75, 1.0))
for ds in ["ladder-all-test", "experimental-dose-test", "wei-experimental-test", "experimental-test"]:
    rep = json.loads((ROOT / "outputs" / "scores" / ds / "report.json").read_text())
    lines = [f"**{ds}** — accepted failure rate / matched error at 25 / 50 / 75 / 100 % coverage", "",
             "| method | 25 % | 50 % | 75 % | 100 % | AURC |", "|---|---|---|---|---|---|"]
    for m in ["fused", "fused-tb", "heatmap", "heatmap-tb", "heatmap-simple", "fstar", "fstar-tb"]:
        if m in rep:
            lines.append(f"| {m} | {sel_row(rep, m)} | {rep[m]['aurc']:.4f} |")
    display(Markdown("\\n".join(lines)))
rep = json.loads((ROOT / "outputs/scores/ladder-all-test/report.json").read_text())
for m in ["fused", "heatmap", "fstar", "enh-tv", "enh-nlm_sigma1", "enh-unet_denoise"]:
    a = rep.get(m, {}).get("audit", {})
    print(f"{m:18s} erased flags/image {a.get('erased_flags_per_image')}  precision {a.get('erased_flag_precision')}  recall {a.get('erased_flag_recall')}")""")

md("""**3. Post-hoc Wei scale estimator.** Nearest-column spacing from the frozen F\\*'s strong
detections at native resolution (`scale.column_spacing_peaks`), developed on a procedural lattice
benchmark and ParticleLocSeg validation only (`scripts/scale_benchmark.py`), frozen in
`configs/scale_nn_frozen.json`, run once on Wei.""")
code("""bench = json.loads((ROOT / "outputs/scale_benchmark.json").read_text())
print("procedural benchmark, fraction with correct scale:", {k: (round(v["period"]["frac_ok"], 2), round(v["peaks"]["frac_ok"], 2)) for k, v in bench["procedural"].items()})
rep = json.loads((ROOT / "outputs/scores/wei-experimental-test/report.json").read_text())
for m in ["fstar", "fstar-nn", "heatmap", "heatmap-nn", "fused", "fused-nn"]:
    a = rep[m]["all_images"]
    print(f"{m:12s} F1 {a['f1']:.4f}  err {a['mean_error_px']:.3f}  failures {rep[m]['n_failures']}  AURC {rep[m]['aurc']:.4f}")""")

md("""## 7. Recompute everything (optional)""")
code("""if RUN_FULL and HAVE_DATA:
    py = sys.executable
    M = ",".join(METHODS)
    for args in [["scripts/predict.py", "--dataset", "experimental", "--split", "test", "--methods", M],
                 ["scripts/evaluate.py", "--dataset", "experimental", "--split", "test"],
                 ["scripts/predict.py", "--dataset", "ladder-all", "--split", "test", "--methods", M],
                 ["scripts/evaluate.py", "--dataset", "ladder-all", "--split", "test"],
                 ["scripts/make_figures.py"]]:
        subprocess.run([py, *args], cwd=ROOT, check=True)
else:
    print("RUN_FULL is False: showing the stored results.")""")

md("""## 8. What this does and does not establish

* It establishes agreement with **references**: procedural Gaussian-lattice synthetic data (exact
  coordinates, not a calibrated dose simulation) and approximate experimental annotations. No
  claim of physical accuracy in pm; pixel size is unknown.
* The experimental evaluation has 10 images of similar supported particles: a transfer
  demonstration, not a robustness guarantee. The border-convention analysis is post hoc.
* Image confidence is calibrated on synthetic validation; on experimental data all images had
  F1 ≥ 0.8, so selective failure rates there cannot discriminate methods.
* The trust layer assumes an isotropic Gaussian column profile and Poisson–Gaussian noise;
  elongated/aberrated columns (support of image 7) raise the local χ² and should be reviewed.""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "trustworthy_atoms.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(out)
