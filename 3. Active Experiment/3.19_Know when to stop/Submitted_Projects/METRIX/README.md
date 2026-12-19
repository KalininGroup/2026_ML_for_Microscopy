# METRIX — Reliability-Aware Microstructure Analysis

**dFRYX LAB · Microscopy Hackathon 3 · Challenge 3.19 — Know When to Stop**

Can an SEM workflow tell when a microstructure measurement is reliable — and when another image would actually help?

METRIX measures the **eutectic-carbide area fraction** in high-chromium cast iron from registered SEM views, then decides whether to **accept** the measurement from a cheap detector pair or **escalate** to a high-dwell view and possibly **abstain**. The contribution is a reliability-aware metrology loop with an explainable per-region decision trace, evaluated under specimen-held-out folds against fixed acquisitions and equal-cost random escalation.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dFRYXlab/METRIX/blob/main/notebooks/01_getting_started.ipynb)

## Start here (final state, 18 Dec 2026)

**What METRIX does.** METRIX is an offline, deterministic SEM metrology workflow for the official challenge [3.19 "Know when to stop"](https://github.com/DL4EM/michack3-reliable-sem). For each registered region it:
1. measures the eutectic-carbide area fraction from a cheap BSE-low + SE-low pair;
2. scores how much the two detectors' masks disagree (D = 1 − IoU);
3. then **ACCEPTs**, **REQUESTs** a high-dwell BSE view, or **ABSTAINs**.

It logs every acquisition and its dwell-based cost proxy. The Workbench (`workbench/`) runs this live on the real images. No API key is needed.

**Bottom line (honest).** The Workbench, decision traces, held-out benchmark and notebooks all work. Frozen METRIX v1 is **not better than equal-cost random upgrades** on all-region error (11.32 vs 11.27 ± 0.06 pp). Most of its acceptances are wrong at 5 pp, because detector agreement cannot see an error that both detectors share. All results are retrospective (n = 3 specimens; the outer test was exposed before the freeze).

### Deliverables

| Deliverable | Link |
|---|---|
| Project summary (2 pages) | [`docs/PROJECT-SUMMARY.pdf`](docs/PROJECT-SUMMARY.pdf) · [Markdown](docs/PROJECT-SUMMARY.md) |
| Scientific poster (A0) | [PDF](poster/METRIX-Poster-A0.pdf) · [PNG preview](poster/METRIX-Poster-A0.png) · [editable PPTX](poster/METRIX-Poster-A0.pptx) |
| Scientific contribution (verified numbers) | [`docs/SCIENTIFIC-CONTRIBUTION.md`](docs/SCIENTIFIC-CONTRIBUTION.md) |
| Expected Output assessment | [`docs/EXPECTED-OUTPUT-MATRIX-FINAL.md`](docs/EXPECTED-OUTPUT-MATRIX-FINAL.md): 15 requirements: 9 PASS, 5 PARTIAL, and R7 (PASS for comparison done, FAIL for superiority over random) |
| Executed notebooks (stored outputs, 0 errors) | [`01_getting_started.executed.ipynb`](notebooks/01_getting_started.executed.ipynb) · [`02_METRIX_v1_results.executed.ipynb`](notebooks/02_METRIX_v1_results.executed.ipynb) · [`03_METRIX_supplementary.ipynb`](notebooks/03_METRIX_supplementary.ipynb) |
| SEM results: scientific figures 1–8 | [`claude_u1/figures/`](claude_u1/figures/) · [captions](claude_u1/figures/CAPTIONS.md) · frozen tables [`docs/METRIX-v1-results.md`](docs/METRIX-v1-results.md) |
| Workbench screenshots (live, real server) | [`workbench/docs/screenshots/final-2026-12-18/`](workbench/docs/screenshots/final-2026-12-18/) |
| Uncertainty supplement U1 + corrections | [`claude_u1/METRIX-U1.md`](claude_u1/METRIX-U1.md) · [`METRIX-U1-CORRECTIONS-v1.0.1.md`](claude_u1/METRIX-U1-CORRECTIONS-v1.0.1.md) |
| METRIX-v2 pre-registered variants (negative result) | [`metrix_v2/RESULTS.md`](metrix_v2/RESULTS.md) · [pre-registration](metrix_v2/PREREGISTRATION.md) |

### Key images

| | |
|---|---|
| ![Workbench: REQUEST then ABSTAIN](workbench/docs/screenshots/final-2026-12-18/ui2_c_abstain_AsCast_Detail_Nital_1920x1080.png) **Workbench**, live on the real images: the gate catches the gross failure on `AsCast_Detail_Nital` (REQUEST BSE-high, then ABSTAIN) | [![Poster preview](poster/METRIX-Poster-A0.png)](poster/METRIX-Poster-A0.pdf) **A0 poster.** Click for the PDF |
| ![Fig 7 policy comparison](claude_u1/figures/fig7_policy_comparison.png) **Fig. 7** Error, coverage, wrong stops and cost: v1 against fixed acquisitions, equal-cost random, the training mean and U1 | |

### Main experimental results (12 held-out ROIs, 3 specimens, tolerance 5 pp)

| Policy | Coverage | All-region MAE (pp) | Accepted MAE (pp) | Wrong stops | Cost proxy (×10⁶) |
|---|---:|---:|---:|---:|---:|
| Training mean (sanity baseline) | 12/12 | 14.26 | 14.26 | 12 | 5.0 |
| Always BSE-low | 12/12 | 15.67 | 15.67 | 9 | 5.0 |
| Always BSE-high | 12/12 | 14.41 | 14.41 | 8 | 130.9 |
| Low-dwell pair BSE+SE (fused) | 12/12 | 11.30 | 11.30 | 8 | 10.1 |
| Equal-cost random upgrades (20 seeds) | 12/12 | 11.27 ± 0.06 | 11.27 ± 0.06 | 8 | 20.6 |
| **METRIX v1 adaptive (frozen, T = 0.70)** | **11/12** | **11.32** | **8.20** | **7** | **20.6** |
| METRIX-U1, τ = 5 pp (supplement) | 0/12 | 11.30 | — | 0 | 10.1 |
| METRIX-v2a (pre-registered, exploratory) | 11/12 | 13.06 | 10.27 | 9 | 10.1 |

- **Not better than random.** v1's accepted-MAE advantage comes mainly from abstaining on one gross failure (`AsCast_Detail_Nital`, 40.5 pp). 7 of its 11 acceptances miss by more than 5 pp, including all 4 Q980_9h_AC ROIs.
- **The extra BSE-high view** moved no ROI across the 5 pp line (retrospective).
- **U1** accepts nothing at τ = 5 pp, so its 0 wrong stops come at 0 coverage; this is *not* superior performance. U1 ranges are non-probabilistic, not confidence intervals.
- **Three pre-registered v2 variants** did not beat random either. All reach 13.06 pp all-region MAE.

### Scientific contribution

Full text and derivations: [`docs/SCIENTIFIC-CONTRIBUTION.md`](docs/SCIENTIFIC-CONTRIBUTION.md). All numbers were re-derived from the frozen rows and are retrospective.

1. **Detector agreement is not measurement accuracy.** All 7 wrong stops have D_low 0.54–0.68, inside the "agreement" region. In 6 of the 7, both detectors miss the reference in the same direction. Q980_9h_AC is 4/4 wrong. D measures only the error the detectors do *not* share.
2. **More acquisition of the same modality does not remove a shared error.** BSE-low and BSE-high training residuals correlate at r = 0.97. The BSE-high view changed the 5 pp status of 0/12 ROIs.
3. **Reliability, coverage and cost interact.** Abstention raises accepted accuracy only by lowering coverage.
   - Immediate abstention (same gate, no BSE-high purchase) gives the same decisions as v1 at half the cost.
   - Post-hoc threshold sweep: at T = 0.50, coverage 0.25, accepted MAE 2.07 pp, cost 135.9×10⁶. At T = 0.70, coverage 0.92, 8.20 pp, 20.6×10⁶.
4. **What METRIX demonstrates.** A working, traceable accept / request / abstain loop on recorded SEM views, with strict replay, a documented cost proxy and specimen-held-out evaluation against every control the challenge names. It reliably catches gross segmentation failures. The cheapest informative action was a complementary detector, not more dwell.
5. **What remains unresolved.** Knowing when to stop at 5 pp needs an independent reference signal (for example a phase map, a reference standard or a second annotator). More agreement or more dwell does not provide it.

### Scientific limitations

- n = 3 specimens and 12 ROIs. Statements are descriptive; there are no significance or confidence-interval claims.
- The outer labels were exposed before the freeze, so every result is retrospective. U1 and v2 were developed after the exposure.
- Reference annotations are approximate, so "error" means disagreement with the annotation.
- The cost is a dwell × pixels proxy, not acquisition time or electron dose.
- There is no verified pixel size.
- D and the U1 ranges are not calibrated probabilities or confidence intervals.
- Prospective acquisition was not tested. Colab was not tested; the notebooks were executed locally.

### Installation

Python 3.10 or newer (`pyproject.toml`: `requires-python >= 3.10`; verified on Python 3.14.4).

```bash
git clone https://github.com/dFRYXlab/METRIX.git
cd METRIX
pip install -r requirements.txt              # package + dev extras (pytest, jupyterlab)
pip install -r workbench/requirements.txt    # Workbench: fastapi, uvicorn, numpy, scipy, Pillow, httpx
python scripts/download_data.py              # the 48 starter images (~290 MiB) into data/
```

### Reproduction

```bash
# Workbench (open http://127.0.0.1:8765/ afterwards)
python workbench/serve.py --port 8765 --data-dir data/processed
python workbench/selfcheck.py --data-dir data/processed   # re-checks 12/12 ROIs against results/v1_outer/rows.csv

# Notebooks, executed with stored outputs
python scripts/execute_notebook_local.py notebooks/02_METRIX_v1_results.ipynb

# Frozen v1 outer evaluation (overwrites results/v1_outer; archive it first)
PYTHONPATH=src python scripts/run_outer.py --data data/processed --output results/v1_outer

# U1 corrections, figures, v2
python claude_u1/verify_u1_v101.py --data data/processed
python claude_u1/make_figures.py                # reads the data path set in DATA at the top of the script
python metrix_v2/run_v2.py --data data/processed

# Tests
python -m pytest tests claude_u1/test_u1.py -q
python -m pytest workbench/tests -q
```

The full frozen pipeline is described under [Reproduce](#reproduce) below.

### Claude contribution and attribution

Frozen METRIX v1 is a deterministic pipeline and uses no LLM at runtime. Claude did not change the frozen v1 method or its results (`git diff 651fac9..HEAD -- src results` is empty).

Claude (Anthropic, Opus 5.5, `claude-opus-5-5`, in Claude Code sessions on 17–18 Dec 2026, under owner direction) contributed:
- the U1 supplement and its corrections;
- the v2 experiment;
- figures 1–8;
- Workbench U1 integration and UI work;
- notebook execution;
- the Expected Output matrix and the scientific-contribution analysis;
- the poster, summary and video builds;
- this README section.

The monetary cost of Claude usage is not verified here.

## Figures and Workbench gallery

| | |
|---|---|
| ![Fig 1](claude_u1/figures/fig1_modalities.png) **Fig. 1** Same ROI under SE/BSE × low/high dwell, with the reference annotation | ![Fig 2](claude_u1/figures/fig2_segmentation.png) **Fig. 2** Segmentation, overlay, reference, FP/FN, fraction, error, IoU |
| ![Fig 3](claude_u1/figures/fig3_success.png) **Fig. 3** Acceptances within 5 pp | ![Fig 4](claude_u1/figures/fig4_failures.png) **Fig. 4** Wrong stops: agreement despite error, shared error, gross failure, per-specimen |
| ![Fig 5](claude_u1/figures/fig5_additional_acquisition.png) **Fig. 5** Low-dwell vs added BSE-high. Grey/hatched = retrospective, *not* acquired by the policy | ![Fig 6](claude_u1/figures/fig6_uncertainty.png) **Fig. 6** Non-probabilistic ranges (image-only and U1 envelope) vs reference |
| ![Fig 7](claude_u1/figures/fig7_policy_comparison.png) **Fig. 7** Error, coverage, wrong stops, cost: v1 vs fixed, random, training mean, U1 | ![Fig 8](claude_u1/figures/fig8_requirements.png) **Fig. 8** Expected Output → evidence |

**Workbench (final UI, `ui2_*` set), captured live on 2026-12-18 with headless Chrome against the real server.** Each view is also available at 1366×768 and 1024×768 in the same folder. Run it with `python workbench/serve.py --port 8765`; no API key is needed.

| | |
|---|---|
| ![request](workbench/docs/screenshots/final-2026-12-18/ui2_b_request_AsCast_Detail_Nital_1920x1080.png) Frozen v1 on `AsCast_Detail_Nital`: after BSE-low + SE-low, D_low = 0.92 > 0.70, so it REQUESTs BSE-high | ![abstain](workbench/docs/screenshots/final-2026-12-18/ui2_c_abstain_AsCast_Detail_Nital_1920x1080.png) After BSE-high, D_high = 0.92, so it ABSTAINs. Cost proxy 11,114,905.6 |
| ![accept](workbench/docs/screenshots/final-2026-12-18/ui2_a_accept_AsCast_Detail_Vilella_1920x1080.png) Correct acceptance on `AsCast_Detail_Vilella` (0.3 pp error) | ![wrong](workbench/docs/screenshots/final-2026-12-18/ui2_d_eval_wrong_stop_Q980_9h_AC_Detail_Vilella_1920x1080.png) Evaluation mode, retrospective: v1 wrong stop on `Q980_9h_AC_Detail_Vilella` (20.9 pp) |
| ![u1](workbench/docs/screenshots/final-2026-12-18/ui2_e_u1_eval_Q980_9h_AC_Detail_Vilella_1920x1080.png) U1 supplement tab: non-probabilistic envelope; shared bias marked NON-IDENTIFIABLE | ![bench](workbench/docs/screenshots/final-2026-12-18/ui2_f_benchmark_1920x1080.png) Benchmark tab, read from the frozen `results/v1_outer` |

**Supplementary METRIX-U1 (Claude, retrospective).** U1 is an uncertainty report that runs *next to* frozen v1. It does not replace v1. It shows that:
- detector agreement cannot reveal an error shared by both detectors;
- the training-observed specimen bias (11.6–14.6 pp) exceeds the 5 pp tolerance.

U1 therefore accepts 0/12 ROIs at τ = 5. That gives 0 wrong stops at **0 coverage**, which is *not* superior performance.

Several v1.0.0 claims were corrected or withdrawn after an independent re-check: the 2/3 bound, the physical reading of the common-mode share, "BSE-high cannot help", the containment of the sensitivity range, and the word "certify". See [`claude_u1/METRIX-U1-CORRECTIONS-v1.0.1.md`](claude_u1/METRIX-U1-CORRECTIONS-v1.0.1.md) and the note [`claude_u1/METRIX-U1.md`](claude_u1/METRIX-U1.md).

## Headline result (frozen METRIX v1, Standard Starter data)

Frozen protocol: [`docs/v1-freeze.md`](docs/v1-freeze.md). Full tables, traces and sensitivity: [`docs/METRIX-v1-results.md`](docs/METRIX-v1-results.md). **2-page project documentation:** [`docs/PROJECT-SUMMARY.pdf`](docs/PROJECT-SUMMARY.pdf) ([Markdown source](docs/PROJECT-SUMMARY.md)). Figures (all in `results/v1_outer/`): `error_cost_coverage.png`, `decision_trace.png`, `segmentation_overlays.png`, `risk_coverage.png`, `per_specimen_performance.png`, and `decision_trace_examples.png`.

| Policy | Coverage | All-region MAE (pp) | Accepted MAE (pp) | Accepted IoU | Wrong-stop / all | Wrong-stop / accepted | Total cost proxy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training mean (control) | 1.00 | 14.26 | 14.26 | — | 1.00 | 1.00 | 5,033,165 |
| Always low BSE | 1.00 | 15.67 | 15.67 | 0.480 | 0.75 | 0.75 | 5,033,165 |
| Always high BSE | 1.00 | 14.41 | 14.41 | 0.566 | 0.67 | 0.67 | 130,862,285 |
| METRIX pair (`bse_low + se_low`, fused) | 1.00 | 11.30 | 11.30 | 0.480 | 0.67 | 0.67 | 10,066,330 |
| Equal-cost random escalation (20 seeds; only 4 subsets in AsCast fold — see footnote) | 1.00 | 11.27 ± 0.06 | 11.27 ± 0.06 | 0.487 | 0.67 | 0.67 | 20,552,090 |
| **METRIX adaptive (frozen primary, T = 0.70)** | **0.92** | **11.32** | **8.20** | **0.521** | **0.58** | **0.61** | **20,552,090** |

- **Most consistent positive finding (2 of 3 held-out specimens):** adding the cheap complementary `se_low` view plus a single training-fitted additive SE offset is more cost-effective than escalating to high-dwell BSE: pair fusion 11.30 pp macro MAE at 7.7% of always-high cost, versus 15.67 pp always-low and 14.41 pp always-high. It improves 2 of 3 held-out specimens — AsCast 12.47, Q980_0h_WC 8.32, Q980_9h_AC 13.11 pp — and on Q980_9h_AC is **worse** than BSE-low (12.72) and BSE-high (9.40). The offset removes the pooled SE over-estimate (+22.26 pp → 0.0 pp, an **algebraic zero by fold-mean construction**, not a calibration result) but leaves per-specimen calibrated-SE bias of −11.27 / −2.23 / +13.50 pp (AsCast / Q980_0h_WC / Q980_9h_AC) — that spread is the calibration result.
- **Adaptive gate (frozen T = 0.70):** at equal cost proxy, adaptive has about the same **all-region MAE as random escalation (11.32 vs 11.27 pp mean)**; by abstaining on the single worst ROI (`AsCast_Detail_Nital`, D_low = 0.925 → D_high = 0.924) it reaches accepted MAE 8.20 pp at coverage **11/12 (0.9167)**. **Abstention avoids ACCEPTING the 40.55 pp error on that ROI; it does not remove the reported estimate/error** (reported 21.50% vs reference 62.05%; excluded only from accepted MAE). Pooled/micro across the 11 accepted ROIs: accepted MAE 8.6579 pp and wrong-stop/accepted 7/11 = 0.6364, vs macro 8.2005 / 0.6111. Against the 144 cost- and coverage-matched enumerations (a 12×12 grid, not independent draws), 7 have lower accepted MAE — mainly because the gate abstained on the single worst ROI (1/12 possible abstentions; **not a significance test and not evidence the gate adds value over random**); 96/144 have lower all-region MAE. Frozen seeds 0–19 accept all 12 ROIs (coverage 1.00, not matched coverage) and sample only 4 distinct subsets in the AsCast fold, so the seed SD overstates information; exact enumeration of all 12 single-ROI escalations gives 11.232 ± 0.187 pp. A post-hoc comparator that abstains immediately on `D_low > 0.70` without buying `bse_high` (`pair_gate_immediate_abstain_no_upgrade`) reduces the cumulative cost proxy from 20,552,089.6 to 10,066,329.6 — a **51.02% reduction at T = 0.70 under replay** ((20,552,089.6−10,066,329.6)/20,552,089.6 = 0.51018; 15.7% → 7.7% of always-high) — with unchanged accepted MAE 8.2005 pp, coverage 11/12 (0.9167), accepted IoU 0.5209, wrong-stop/all 0.5833 and wrong-stop/accepted 0.6111 (all-region MAE 11.3020 vs 11.3152 pp). The saving is the identity of one `bse_high` view on the single escalated ROI; escalation changes decisions at other thresholds (T-grid 0.50–0.95 in the supplement; differences at T=0.50/0.60/0.65), so this is **not evidence high-dwell imaging is never useful**. Limitations: wrong-stop remains high (7 accepted errors >5 pp among 11 accepted; macro definitions per specimen); coverage is 11/12, not all; cost proxy is `dwell_s × 1e6 × pixel_count`, not real acquisition time or electron dose; retrospective/post-hoc on an already-exposed outer test with effective n ≈ 3 specimens; not a free or unconditional improvement.
- **Negative / weak-gate finding:** the gate misses systematic specimen-level bias. On `Q980_9h_AC` all four accepted regions exceed the 5 pp tolerance (accepted MAE 13.11 pp); wrong-stop remains 0.61 of accepted regions (macro; 0.6364 pooled). D_low AUROC is 0.875, but the nominal ROI-level permutation p-values (one-sided p=0.0242, two-sided 0.0485) are **exploratory/unclustered** and ignore ROI clustering within 3 specimens; specimen-cluster-aware review is descriptive with effective n ≈ 3 specimens (per-specimen AUROC 1.0 / 1.0 / undefined — only 2 of 3 specimens have both classes, and within-specimen discrimination is confounded with ROI type/etchant/magnification; within-specimen stratified permutation p=0.0278 descriptive only; LOSO range 0.833–1.0), and D_low is fragile: AUROC 0.667 excluding the three Nital ROIs, Spearman permutation p=0.109. Cannot claim specimen-generalizable significance. This is **not** a solved reliability model; it is an honest mixed result with a transparent negative result included.
- **No LLM in the results:** METRIX v1 is deterministic, API-key-free, and spent **$0** on Claude or any paid API. See [`docs/AGENT-EXECUTION-LOG.md`](docs/AGENT-EXECUTION-LOG.md). (This applies to the v1 pipeline only; the later Claude-assisted work of 17–18 Dec is listed under [Claude contribution and attribution](#claude-contribution-and-attribution).)

Supplement (17 Dec 2026, all post-hoc/retrospective, frozen v1 unchanged): [`docs/METRIX-SUPPLEMENTARY-RESULTS.md`](docs/METRIX-SUPPLEMENTARY-RESULTS.md) · [`docs/EXPECTED-OUTPUT-CHECKLIST.md`](docs/EXPECTED-OUTPUT-CHECKLIST.md) · [`docs/VERIFICATION-REPORT.md`](docs/VERIFICATION-REPORT.md) · [`docs/AMENDMENTS.md`](docs/AMENDMENTS.md) · notebook [`notebooks/03_METRIX_supplementary.ipynb`](notebooks/03_METRIX_supplementary.ipynb) · Figure Source Package `deliverables/METRIX-Figure-Source-Package.zip` (303 files, 303 manifest rows). An improved label-overlap-fixed copy of the error–cost–coverage figure is at `results/supplementary/figures/error_cost_coverage_v2.png`; the canonical frozen `results/v1_outer/error_cost_coverage.png` was not modified. Extended Dataset status: **HOLD / CONDITIONAL GO, not used** (criteria only in `docs/AMENDMENTS.md`; no download/extraction/processing/training/tuning).

> **Outer-test exposure disclosure.** An earlier evaluator-only diagnostic (`scripts/diagnose_views.py`) printed outer-test view predictions and labels for all 12 ROIs. The outer test is therefore **not pristine**. The design was frozen on training-only inner validation **after** that earlier evaluator-only diagnostic had exposed outer predictions and labels; the frozen outer evaluation was then run once. All outer numbers are retrospective/post-hoc, not pristine held-out confirmation; exact provenance chronology (date-only/self-attested where git timestamps are unavailable) is recorded in [`docs/VERIFICATION-REPORT.md`](docs/VERIFICATION-REPORT.md).

## Method in one minute

1. **Image-only normalization + Otsu segmentation** per view; bright/dark polarity is fitted on training masks only (all views select dark carbide).
2. **Calibration:** `bse_low` and `bse_high` fractions are used raw; `se_low` gets a single additive offset fitted on training-specimen records only (outer-fold offsets: −26.0 / −23.0 / −17.8 pp). Because Otsu is image-only with fixed polarity, the training-only cross-fit reduces to the mean training-ROI residual; the pooled zero bias is an algebraic identity by construction, and the per-specimen calibrated bias is −11.27 / −2.23 / +13.50 pp.
3. **Stage 1 — cheap pair:** always acquire `bse_low` + `se_low`, fuse their fractions by the mean, and compute cross-detector mask disagreement `D = 1 − IoU(mask_bse, mask_se)`.
4. **Decision:** if `D ≤ T` (T = 0.70), stop and accept. Otherwise acquire `bse_high`, fuse `bse_high` with calibrated `se_low`, accept only if `D_high ≤ T`; otherwise **abstain**. The decision uses no labels; the evaluator reads labels only after the decision. **Design deviation:** the Revised Plan flowchart allowed accepting from `bse_low` alone; v1 always buys `se_low` (BSE-low-only is retained only as a comparator, 15.67 pp). T = 0.70–0.90 give identical decisions because no ROI has D_low between 0.684 and 0.925 (data sparsity, not robustness).
5. **Controls:** training mean, fixed low/high BSE, starter fitted/quality-gate/abstention baselines, equal-cost random escalation over seeds 0–19 (frozen protocol; only 4 possible subsets in AsCast fold, so exact 12-ROI enumeration is also reported), budget sweep, full threshold sensitivity 0.50–0.95 including immediate-abstain vs upgrade T-grid.

## Reproduce

Requirements: Python 3.10+, `numpy`, `scipy`, `Pillow`, `openpyxl`, `matplotlib`; `pytest` for tests. The commands below use bash syntax for `PYTHONPATH`; in PowerShell set `$env:PYTHONPATH = "src"` once instead.

```bash
git clone https://github.com/dFRYXlab/METRIX.git
cd METRIX
pip install -r requirements.txt    # installs package + dev extras (pytest, jupyterlab)
export PYTHONPATH=src

# 1) Download and check only the 48 starter images (HTTP Range, ~290 MiB)
python scripts/download_data.py

# 2) Frozen METRIX v1: training-only inner validation, then one frozen outer run
python scripts/run_v1_inner.py --data data/processed --output results/v1_inner
python scripts/run_outer.py --data data/processed --output results/v1_outer

# 3) Figures
# plot_v1_results.py uses frozen tables only; plot_v1_scientific.py re-derives the frozen
# training-only fold models to draw real-crop masks and asserts every prediction/decision
# against rows.csv (no refit of methodology, no new choices, frozen outputs not modified).
python scripts/plot_v1_results.py
python scripts/plot_v1_scientific.py

# 4) Supplementary / post-hoc analyses (17 Dec 2026; frozen results read-only, SHA256 checked before/after)
python scripts/supp_run_all.py                # -> results/supplementary/** (verifies 72/72 frozen rows + replay + provenance audit)
python scripts/supp_plot_fixes.py             # -> results/supplementary/figures/*.png
python scripts/run_notebook_03.py             # rebuilds + executes notebooks/03_METRIX_supplementary.ipynb with real outputs
python scripts/supp_build_figure_package.py   # -> deliverables/METRIX-Figure-Source-Package/ + ZIP

# 5) Starter controls (optional; frozen copies are included under results/public*)
python scripts/run_baseline.py --data data/processed --output results/public --abstain --method otsu
```

Test suite: the frozen v1 baseline was **33 passed** (11 METRIX tests + 22 starter tests); the final full suite adds **17 supplementary tests** in `tests/test_supp.py` (including specimen-cluster-aware reliability, immediate-abstain T-grid, and `decide_final` branch logic) for **50 passed** total — exact command/time and clean-clone evidence are recorded in [`docs/VERIFICATION-REPORT.md`](docs/VERIFICATION-REPORT.md). Locally pytest lives in the untracked `.tools` directory: `PYTHONPATH="src;.tools" python -m pytest tests -q`.

**Clean-clone verification:** an earlier fresh clone at commit `c13031b` passed all 33 baseline tests and reproduced the frozen outer/inner results exactly from local starter data (data are not tracked). The final clean-clone verification of the closure commit (current full test count, notebook 03 execution, frozen SHA256 and package ZIP/manifest checks) is recorded in [`docs/VERIFICATION-REPORT.md`](docs/VERIFICATION-REPORT.md).

> Outputs in `results/` are frozen artifacts included for transparency; `results/` and raw/processed data are git-ignored by the starter `.gitignore`. Re-running `run_outer.py` overwrites the frozen outputs, so archive them first if you need an audit copy.

## Repository map

| Path | Contents |
|---|---|
| `src/reliable_sem/v1_final.py` | Frozen METRIX v1 estimator, calibration, evidence, policies (`FinalConfig`, `fit_final_v1`, `decide_final`) |
| `scripts/run_outer.py` | Frozen outer evaluation: fixed/pair/adaptive policies, threshold sensitivity, random equal-cost comparator, budget sweep |
| `scripts/run_v1_inner.py` | Training-only inner validation used for design selection |
| `scripts/plot_v1_results.py` | Error–cost–coverage and decision-trace figures from frozen tables |
| `scripts/plot_v1_scientific.py` | Real-crop segmentation overlays, risk–coverage curve, per-specimen performance, success/failure decision traces |
| `src/reliable_sem/supp_*.py`, `scripts/supp_*.py` | Supplementary/post-hoc analyses (a)–(h), label-fixed figure copy, Figure Source Package builder, notebook harness |
| `notebooks/03_METRIX_supplementary.ipynb` | Executable supplementary analyses with real executed outputs |
| `docs/METRIX-SUPPLEMENTARY-RESULTS.md` | Post-hoc results (a)–(h), negative results, limitations, exact denominators |
| `docs/EXPECTED-OUTPUT-CHECKLIST.md` | Official Expected Output traceability matrix (earlier version; final: `docs/EXPECTED-OUTPUT-MATRIX-FINAL.md`) |
| `docs/VERIFICATION-REPORT.md`, `docs/AMENDMENTS.md` | Verification evidence; scientific amendments + Extended Dataset conditional-go criteria |
| `deliverables/METRIX-Figure-Source-Package.zip` | Canonical figure source package (303 files, 303 manifest rows, real SEM panels + masks + labels + plot-ready CSVs) |
| `docs/v1-freeze.md` | Pre-outer-run freeze record and disclosure |
| `docs/METRIX-v1-results.md` | Full results tables, per-ROI decision traces, sensitivity, limitations |
| `docs/PROJECT-SUMMARY.pdf` / `.md` | Rendered 2-page project documentation and Markdown source |
| `scripts/build_presentation.py`, `scripts/build_project_summary.py` | Reproducible builders for the presentation and 2-page PDF |
| `docs/FULL-DATASET-FEASIBILITY.md` | 8-part Extended Track feasibility assessment (not adopted) |
| `docs/AGENT-EXECUTION-LOG.md` | Free-model/subagent record and Claude $0 ledger (frozen v1 and 17 Dec supplement only) |
| `docs/LOCAL-DATASET-AUDIT.md`, `docs/baseline-results.md`, `docs/evaluation.md` | Starter dataset audit, reproduced baseline controls, evaluation protocol |
| `notebooks/01_getting_started.ipynb` | Starter walkthrough (unchanged mechanics; METRIX branding note added) |
| `notebooks/02_METRIX_v1_results.ipynb` | Frozen results summary + independent metric recomputation from rows + optional live replay |
| `data/selection.csv` | The 48 starter image IDs (3 specimens × 4 ROIs × 4 views) |

## Data, provenance and rights

- Starter code and challenge materials: MIT license (see `LICENSE`); original starter repository `DL4EM/michack3-reliable-sem`. METRIX builds on that starter in this repository under dFRYX LAB; no pre-hackathon METRIX work is claimed.
- Dataset: **CC BY 4.0**, Bachmann, Stiefel, Müller and Mücklich, *A Systematically Designed Open-Access SEM Dataset and Robustness Benchmark for Machine Learning-Based Microstructure Segmentation: A High-Chromium Cast Iron Case Study*, Zenodo v1, DOI [10.5281/zenodo.21931379](https://doi.org/10.5281/zenodo.21931379). Subsetting/cropping/derived annotations are changes; dataset rights are separate from the code license.
- **Standard Starter Evaluation only:** METRIX v1 and all supplementary analyses use exactly the 48 starter images and 12 starter anchors. The 774-image Full Dataset was inspected read-only earlier for feasibility only; nothing from it was extracted, trained on, or tuned on. **Extended Dataset status is HOLD / CONDITIONAL GO** (per 17 Dec 2026 coordinator delta); it remains **not used**, no download/processing was performed, and conditional-go criteria are listed in [`docs/AMENDMENTS.md`](docs/AMENDMENTS.md) §4. Full Dataset assessment: [`docs/FULL-DATASET-FEASIBILITY.md`](docs/FULL-DATASET-FEASIBILITY.md).
- **Cost proxy:** `dwell_seconds × 1e6 × pixel_count` summed over distinct requested views on the 1024×1024 crop. This is a dwell-based replay cost, **not** instrument time or electron dose.
- **Limitations:** effective n ≈ 3 specimens (12 ROIs), approximate annotations, one target class (magenta `EutecticCarbides_all`), single frozen run, outer test previously exposed (retrospective), one ROI changes coverage by 8.3 pp, macro metrics primary (pooled/micro footnoted: adaptive accepted MAE 8.6579 pp, wrong-stop/accepted 7/11 = 0.6364), within-specimen D_low confounded with ROI type/etchant/magnification; results are a controlled proof of concept on recorded views, not a clinical/industrial metrology system.
