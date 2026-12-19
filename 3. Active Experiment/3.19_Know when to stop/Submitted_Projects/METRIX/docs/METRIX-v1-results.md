# METRIX v1 — Outer Evaluation Results and Decision Traces

- Project: **METRIX — Reliability-Aware Microstructure Analysis** (3.19 Know When to Stop, dFRYX LAB)
- Design frozen in `docs/v1-freeze.md` on training-only inner validation after an earlier evaluator-only diagnostic had exposed outer predictions/labels; the frozen outer evaluation was then run once (`scripts/run_outer.py`; single seed for deterministic policies + 20 seeds for the equal-cost random comparator per protocol).
- Outputs: `results/v1_outer/{rows.csv,random_rows.csv,threshold_sensitivity_rows.csv,policies_summary.csv,budget_sweep.csv,summary.json}`.
- **Outer-test exposure disclosure:** `scripts/diagnose_views.py` earlier printed evaluator-only outer-test view predictions and labels for all 12 ROIs. The outer test is **not pristine**. No outer outcome was used to fit parameters or select T=0.70 (chosen on training-only inner validation), but the team had seen outer predictions/labels before the design was frozen. All outer numbers are retrospective/exploratory validation, not pristine held-out confirmation; provenance chronology (date-only/self-attested where git timestamps are unavailable) is in `docs/VERIFICATION-REPORT.md`.

## 1. Method in one paragraph

Each image is normalized by its own 1st/99th percentiles (image-only). Each view gets an Otsu threshold with bright/dark polarity fitted on training ROI masks only (all four views selected dark = carbide below threshold in every outer fold). `bse_low` and `bse_high` fractions are used raw; `se_low` receives a single additive offset fitted on specimen-held-out training records (outer-fold offsets: -26.01 pp when AsCast held out, -23.00 pp when Q980_0h_WC held out, -17.76 pp when Q980_9h_AC held out). Because Otsu with fixed polarity is image-only and has no fitted threshold parameter depending on other ROIs, the training-only "cross-fit" reduces algebraically to the mean residual over the 8 training ROIs. METRIX always acquires the cheap pair `bse_low + se_low`, fuses the two fractions by their mean, and measures cross-detector mask disagreement `D = 1 - IoU(mask_bse, mask_se)`. If `D <= 0.70`, it stops and accepts the paired low+SE fraction; otherwise it acquires `bse_high`, fuses high+SE, and accepts only if `D_high <= 0.70`, else abstains. **Design deviation:** the Revised Plan flowchart allowed accepting from `bse_low` alone; v1 always buys `se_low`, keeping BSE-low-only as a comparator (15.67 pp). No label enters evidence or decisions; labels are read only after decisions by the evaluator. Code note: frozen `FinalV1Model.evidence` extracts evidence for all views including `bse_high` for every ROI before `decide_final` branches (outcomes unaffected; sequential access is demonstrated by the poisoned-label replay audit and workbench stage-1 adapter). No LLM/Claude was used ($0); the pipeline is API-key-free and deterministic.

## 2. Main outer results (3 specimen-held-out folds, 12 ROIs, tolerance 5 pp)

Metrics follow `docs/evaluation.md`: fraction MAE in percentage points over accepted ROIs (and all-region MAE including every ROI at its final reported estimate), macro-averaged after averaging within each specimen; coverage = accepted / all ROIs; wrong-stop reported as fraction of all ROIs and fraction of accepted ROIs (macro over specimens); cost proxy total = sum over all 12 ROIs of `dwell_s * 1e6 * pixel_count` over distinct requested views. All deterministic rows have coverage 1.0 except `METRIX_adaptive`; **all-region MAE is the primary error comparison across unequal coverage**. Macro is primary; pooled/micro across accepted ROIs for adaptive is accepted MAE 8.6579 pp and wrong-stop/accepted 7/11 = 0.6364 (vs macro 8.2005 / 0.6111), accepted IoU 0.5121 vs macro 0.5209.

| Policy | Coverage | All-region MAE (pp) | Accepted MAE (pp) | Accepted IoU | Wrong-stop / all | Wrong-stop / accepted | Total cost proxy | Cost vs always-high |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training mean (starter control) | 1.00 | 14.26 | 14.26 | null | 1.00 | 1.00 | 5,033,165 | 3.8% |
| Always low BSE (Otsu) / `METRIX_fixed_low` | 1.00 | 15.67 | 15.67 | 0.480 | 0.75 | 0.75 | 5,033,165 | 3.8% |
| Always high BSE (Otsu) / `METRIX_fixed_high` | 1.00 | 14.41 | 14.41 | 0.566 | 0.67 | 0.67 | 130,862,285 | 100% |
| Starter quality gate (batch, 50% upgrades) | 1.00 | 15.09 | 15.09 | 0.525 | 0.75 | 0.75 | 67,947,725 | 51.9% |
| Starter quality gate + abstain | 0.33 | 35.33 | 35.33 | 0.297 | 0.33 | 1.00 | 67,947,725 | 51.9% |
| Starter random upgrade, seed 17 | 1.00 | 14.43 | 14.43 | 0.552 | 0.58 | 0.58 | 67,947,725 | 51.9% |
| `METRIX_se_calibrated` (SE offset only, low+SE charged) | 1.00 | 10.19 | **10.19** | 0.361 | 0.67 | 0.67 | 10,066,330 | 7.7% |
| `METRIX_pair` (BSE low + SE calibrated fused, stop) | 1.00 | 11.30 | 11.30 | 0.480 | 0.67 | 0.67 | 10,066,330 | 7.7% |
| `METRIX_high_pair` (adds high BSE, high+SE fused) | 1.00 | 10.46 | 10.46 | 0.566 | 0.67 | 0.67 | 135,895,450 | 103.8% |
| **`METRIX_adaptive` (T=0.70, frozen primary)** | **0.92** | **11.32** | **8.20** | **0.521** | **0.58** | **0.61** | **20,552,090** | **15.7%** |
| Equal-cost random escalation to METRIX_adaptive (seeds 0-19 mean +/- sd; only 4 subsets in AsCast fold) | 1.00 | 11.27 +/- 0.06 (range 11.19-11.34) | 11.27 +/- 0.06 | 0.487 +/- 0.004 | 0.67 | 0.67 | 20,552,090 (identical per seed) | 15.7% |

Footnote: the frozen equal-cost random comparator samples only 4 possible single-ROI subsets in the AsCast fold (only fold with escalation count 1), so its seed SD overstates information; exact enumeration of all 12 single-ROI escalations gives all-region/accepted MAE 11.232 ± 0.187 pp (range 10.678–11.364), coverage 1.00. At equal cost proxy, adaptive's all-region MAE 11.315 is about the same as the random mean 11.266 (and worse than 8/12 exact single-escalation controls).

Key facts:
- **Most consistent positive result (2 of 3 held-out specimens):** the cheap cross-detector pair (`bse_low + se_low`, cost 7.7% of always-high) reduces macro MAE from 15.67 pp (always low BSE) to 11.30 pp (paired fusion), with calibrated SE fraction alone 10.19 pp (lower IoU 0.361). It improves 2 of 3 held-out specimens (AsCast 11.27–12.47, Q980_0h_WC 5.81–8.32); on **Q980_9h_AC it is worse than BSE alone**: pair 13.11 pp vs BSE-low 12.72 pp and BSE-high 9.40 pp (calibrated SE 13.50 pp). It is not a universal improvement. The additive SE offset removes the pooled SE over-estimate (+22.26 pp → 0.0 pp, an **algebraic identity / zero by fold-mean construction**, not a calibration result: e.g. AsCast offset −26.01 = −(20.77+31.26)/2) but leaves per-specimen calibrated-SE bias of −11.27 / −2.23 / +13.50 pp (AsCast / Q980_0h_WC / Q980_9h_AC) — that spread is the calibration result.
- `METRIX_adaptive` accepts 11/12 ROIs at 8.20 pp accepted MAE, 0.583 wrong-stop of all ROIs (0.611 of accepted), at total cost 20.55M = 15.7% of always-high. **All-region MAE is 11.32 pp** (11.3152 pp; every ROI included at its final reported estimate), essentially equal to the always-accept `METRIX_pair` 11.30 pp (11.3020 pp) and to the equal-cost random mean **11.266 pp** (11.27 ± 0.06 seeds 0–19; exact 12-ROI enumeration 11.232 ± 0.187 pp). **At equal cost proxy, adaptive is not better than random on all-region MAE**; its accepted-MAE 8.20 advantage comes from abstaining on the single worst ROI at coverage 11/12 (0.9167 vs 1.00). **Abstention avoids ACCEPTING the 40.55 pp error on that ROI; it does not remove the reported estimate/error** (reported 21.50% vs reference 62.05%, error 40.55 pp, included in all-region MAE, excluded only from accepted MAE). Pooled/micro across 11 accepted ROIs: accepted MAE 8.6579 pp, wrong-stop/accepted 7/11 = 0.6364, accepted IoU 0.5121 (vs macro 8.2005 / 0.6111 / 0.5209). **Matched-control interpretation:** among 144 cost+coverage-matched enumerations (a 12 × 12 escalation × abstention grid, not independent draws), 7 have lower accepted MAE, 1 ties, 136 are worse; this mainly reflects that the gate abstained on the single worst ROI (1 of 12 possible abstentions; 1/12 ≈ 8.3% under random abstention), **not a significance test and not evidence the gate adds value over random**. All-region MAE: 96/144 grid points lower, 12 equal, 36 higher. **Immediate-abstention comparator at T=0.70 only (post-hoc):** abstaining immediately on D_low > 0.70 without buying `bse_high` reduces the cumulative cost proxy from 20,552,089.6 to 10,066,329.6 — a **51.02% reduction under replay** ((20,552,089.6−10,066,329.6)/20,552,089.6 = 0.51018; 15.7% → 7.7% of always-high), the cost identity of one `bse_high` view on the single escalated ROI — with unchanged accepted MAE 8.2005 pp, coverage 11/12 (0.9167), accepted IoU 0.5209, wrong-stop/all 0.5833 and wrong-stop/accepted 0.6111, and all-region MAE 11.3020 vs 11.3152 pp. At T=0.70 the upgrade changed no accept/abstain decision and yielded no tolerance-status flip (0/12 ROIs); **escalation does change decisions at other thresholds** (T-grid 0.50–0.95 in `docs/METRIX-SUPPLEMENTARY-RESULTS.md` §7 and `d_immediate_abstain_tgrid.csv`: 3/2/2 decision differences at T=0.50/0.60/0.65), so this is **not evidence high-dwell imaging is never useful**. Limitations: wrong-stop remains high (7 accepted errors >5 pp among 11 accepted; macro definitions per specimen); coverage is 11/12, not all; the cost proxy is `dwell_s × 1e6 × pixel_count`, not real acquisition time or electron dose; retrospective/post-hoc comparison on an already-exposed outer test with effective n ≈ 3 specimens; not a free or unconditional improvement.
- **Honest limits:** the gate is still weak and the evidence base is tiny (**effective n ≈ 3 specimens**, 12 ROIs). It catches only the single gross AsCast failure; it misses all 4 accepted ROIs of Q980_9h_AC (all >5 pp wrong, MAE 13.11 pp) and 2/4 of Q980_0h_WC. Accepted wrong-stop remains 0.611 macro (0.6364 pooled). The mask-disagreement signal D_low has AUROC 0.875, but its nominal ROI-level permutation p-values (one-sided p=0.0242, two-sided p=0.0485) are **exploratory/unclustered** and ignore specimen clustering; specimen-cluster-aware review is descriptive with effective n ≈ 3 specimens (per-specimen AUROC 1.0 / 1.0 / undefined — only 2 of 3 specimens have both classes; within-specimen stratified permutation p=0.0278, descriptive only; LOSO range 0.833–1.0; jackknife SE 0.100, descriptive interval 0.444–1.306), and within-specimen discrimination is **confounded with ROI type/etchant/magnification** (AsCast positives both Nital, negatives both Vilella; Q980_0h_WC positives both Overview, negatives both Detail; Q980_9h_AC all positive). It drops to 0.667 when the three Nital-etched ROIs are excluded and Spearman permutation p=0.109; its benefit appears only because one ROI had extreme disagreement (D=0.925). No specimen-generalizable significance claim is made; with only 12 outer ROIs in 3 specimens the interval is wide and this is not a reliable uncertainty estimate.
- `METRIX_se_calibrated` has lower MAE than `METRIX_pair` (10.19 vs 11.30) but much lower segmentation IoU (0.361 vs 0.480), because its mask is the SE mask; the pair keeps the BSE mask and fusion fraction. Both are reported; BSE mask is preferred for segmentation quality.

### Per-specimen results for the primary policies (beside every headline MAE)

| Specimen | Policy | Coverage | All-region MAE (pp) | Accepted MAE (pp) | Accepted IoU | Wrong/all | Wrong/accepted |
|---|---|---:|---:|---:|---:|---:|---:|
| AsCast | `METRIX_adaptive` | 0.75 | 12.51 | 3.17 | 0.618 | 0.25 | 0.33 |
| AsCast | `METRIX_pair` | 1.00 | 12.47 | 12.47 | 0.495 | 0.50 | 0.50 |
| AsCast | `METRIX_se_calibrated` | 1.00 | 11.27 | 11.27 | 0.413 | 0.50 | 0.50 |
| AsCast | `METRIX_fixed_low` (always-low) | 1.00 | 15.41 | 15.41 | 0.495 | 0.25 | 0.25 |
| AsCast | `METRIX_fixed_high` (always-high) | 1.00 | 15.28 | 15.28 | 0.556 | 0.50 | 0.50 |
| Q980_0h_WC | `METRIX_adaptive` | 1.00 | 8.32 | 8.32 | 0.487 | 0.50 | 0.50 |
| Q980_0h_WC | `METRIX_pair` | 1.00 | 8.32 | 8.32 | 0.487 | 0.50 | 0.50 |
| Q980_0h_WC | `METRIX_se_calibrated` | 1.00 | 5.81 | 5.81 | 0.375 | 0.50 | 0.50 |
| Q980_0h_WC | `METRIX_fixed_low` (always-low) | 1.00 | 18.87 | 18.87 | 0.487 | 1.00 | 1.00 |
| Q980_0h_WC | `METRIX_fixed_high` (always-high) | 1.00 | 18.54 | 18.54 | 0.558 | 1.00 | 1.00 |
| Q980_9h_AC | `METRIX_adaptive` | 1.00 | 13.11 | 13.11 | 0.458 | 1.00 | 1.00 |
| Q980_9h_AC | `METRIX_pair` | 1.00 | 13.11 | 13.11 | 0.458 | 1.00 | 1.00 |
| Q980_9h_AC | `METRIX_se_calibrated` | 1.00 | 13.50 | 13.50 | 0.294 | 1.00 | 1.00 |
| Q980_9h_AC | `METRIX_fixed_low` (always-low) | 1.00 | 12.72 | 12.72 | 0.458 | 1.00 | 1.00 |
| Q980_9h_AC | `METRIX_fixed_high` (always-high) | 1.00 | 9.40 | 9.40 | 0.585 | 0.50 | 0.50 |

## 3. Decision traces for all 12 ROIs (`METRIX_adaptive`, T=0.70)

`low` = raw Otsu BSE-low fraction; `SE raw` = raw Otsu SE-low fraction; `SE cal` = offset-calibrated SE; `high` = raw Otsu BSE-high; `ref` = reference magenta fraction; `pred` = reported fraction (fused low+SE when accepted at low stage, fused high+SE when escalated/abstained); `Dlow` = 1 - IoU(BSE-low mask, SE mask); `Dhigh` = 1 - IoU(BSE-high mask, SE mask); errors > 5 pp in accepted stages are marked **wrong stop**.

| Specimen | ROI | low % | SE raw % | SE cal % | high % | ref % | pred % | err pp | Dlow | Dhigh | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| AsCast | Detail_Nital | 11.0 | 58.3 | 32.3 | 10.7 | 62.0 | 21.5 | 40.5 | 0.925 | 0.924 | escalate -> **abstain** (high-se disagree) |
| AsCast | Detail_Vilella | 49.1 | 68.0 | 42.0 | 51.2 | 45.8 | 45.5 | 0.3 | 0.514 | 0.489 | accept low+SE |
| AsCast | Overview_Nital | 37.8 | 55.8 | 29.8 | 40.4 | 41.1 | 33.8 | 7.3 | 0.681 | 0.599 | accept low+SE (**wrong stop**) |
| AsCast | Overview_Vilella | 36.6 | 58.4 | 32.3 | 36.2 | 32.5 | 34.5 | 1.9 | 0.659 | 0.635 | accept low+SE |
| Q980_0h_WC | Detail_Nital | 53.8 | 60.6 | 37.6 | 55.3 | 41.7 | 45.7 | 4.0 | 0.522 | 0.482 | accept low+SE |
| Q980_0h_WC | Detail_Vilella | 57.0 | 53.2 | 30.2 | 53.9 | 40.0 | 43.6 | 3.6 | 0.501 | 0.499 | accept low+SE |
| Q980_0h_WC | Overview_Nital | 48.8 | 52.0 | 29.0 | 48.8 | 21.8 | 38.9 | 17.1 | 0.623 | 0.609 | accept low+SE (**wrong stop**) |
| Q980_0h_WC | Overview_Vilella | 46.0 | 47.4 | 24.4 | 46.3 | 26.5 | 35.2 | 8.6 | 0.619 | 0.592 | accept low+SE (**wrong stop**) |
| Q980_9h_AC | Detail_Nital | 33.5 | 53.4 | 35.7 | 30.6 | 27.8 | 34.6 | 6.8 | 0.674 | 0.676 | accept low+SE (**wrong stop**) |
| Q980_9h_AC | Detail_Vilella | 39.9 | 58.2 | 40.4 | 41.4 | 19.3 | 40.2 | 20.9 | 0.539 | 0.518 | accept low+SE (**wrong stop**) |
| Q980_9h_AC | Overview_Nital | 33.9 | 55.2 | 37.4 | 18.9 | 20.9 | 35.7 | 14.8 | 0.684 | 0.769 | accept low+SE (**wrong stop**) |
| Q980_9h_AC | Overview_Vilella | 33.1 | 47.9 | 30.1 | 32.4 | 21.6 | 31.6 | 10.0 | 0.618 | 0.612 | accept low+SE (**wrong stop**) |

Observations from traces:
- The calibrated SE fraction is much closer to the reference than raw SE on average, but both BSE and SE still over-estimate on Q980_9h_AC (all four ROIs; systematic specimen-level bias not visible in mask disagreement). Calibrated-SE mean signed bias per specimen: AsCast −11.27 pp, Q980_0h_WC −2.23 pp, Q980_9h_AC +13.50 pp (raw SE: +14.74 / +20.77 / +31.26 pp). The pooled calibrated bias of 0.0 pp across the 12 ROIs is zero by construction of fold-mean offsets and is not evidence of unbiasedness (see `docs/METRIX-SUPPLEMENTARY-RESULTS.md` §3).
- Dlow for the accepted Q980_9h_Overview_Nital (0.684) is close to the 0.70 threshold, yet its high-stage disagreement is worse (0.769); escalating at T=0.65 would have abstained there too (sensitivity below).
- Only AsCast_Detail_Nital has D > 0.70 at the low stage; it is also the largest error (40.5 pp). The one escalation/abstention happens to target the worst case, but a single case cannot establish a calibrated reliability score.

## 4. Threshold sensitivity (outer, all thresholds reported; T=0.70 frozen before outer run)

| Threshold T | Coverage | Accepted MAE (pp) | IoU | Wrong/all | Wrong/accepted | Escalated ROIs | Total cost proxy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.25 | 2.07 | 0.649 | 0.00 | 0.00 | 12 | 135,895,450 |
| 0.55 | 0.33 | 8.31 | 0.526 | 0.08 | 0.33 | 8 | 93,952,410 |
| 0.60 | 0.50 | 9.82 | 0.555 | 0.25 | 0.61 | 8 | 93,952,410 |
| 0.65 | 0.75 | 8.81 | 0.528 | 0.42 | 0.61 | 5 | 62,495,130 |
| **0.70** | **0.92** | **8.20** | **0.521** | **0.58** | **0.61** | **1** | **20,552,090** |
| 0.75-0.90 | 0.92 | 8.20 | 0.521 | 0.58 | 0.61 | 1 | 20,552,090 |
| 0.95 | 1.00 | 11.30 | 0.480 | 0.67 | 0.67 | 0 | 10,066,330 |

At very strict T=0.50 all 12 ROIs escalate and only 3 are accepted, giving very low accepted MAE 2.07 at near always-high cost (135.9M) — this is not a useful operating point. T=0.70–0.90 give identical decisions because no ROI has D_low between 0.684 and 0.925 — this is **data sparsity**, not evidence that the threshold is robust (a single new ROI with D_low ≈ 0.8 would split the interval). T=0.65 has lower coverage (0.75 vs 0.92), higher accepted MAE (8.81 vs 8.20) and triple the cost (62.5M vs 20.55M), so it is dominated by the frozen T=0.70 on these data; thresholds below 0.65 cost far more for limited error gain. At T=0.65 escalation changes decisions compared with immediate abstention (5 ROIs escalate; coverage 0.75 vs 0.5833), so "the upgrade changed no decision" is scoped to **T=0.70 only**; full T-grid 0.50–0.95 immediate-abstain vs upgrade is in `docs/METRIX-SUPPLEMENTARY-RESULTS.md` §7 and `results/supplementary/d_immediate_abstain_tgrid.csv`.

### Scientific figures (all under `results/v1_outer/`)

| Figure | What it shows |
|---|---|
| `error_cost_coverage.png` | Error–cost–coverage trade-off: fixed controls, pair/calibrated/high pair, adaptive threshold sweep, equal-cost random and starter controls |
| `decision_trace.png` | Per-ROI adaptive errors and the weak relation between `D_low` and error |
| `segmentation_overlays.png` | Real SEM crops for four cases (accurate stop, two wrong stops, correct abstention), detector masks and disagreement map, reference annotations (evaluation only) |
| `risk_coverage.png` | Post-hoc threshold sensitivity as a risk–coverage operating curve with policy reference points |
| `per_specimen_performance.png` | Accepted MAE and coverage by held-out specimen for key policies |
| `decision_trace_examples.png` | Step-by-step success, wrong-stop failure, and escalation/abstention traces with actual fractions and costs |

## 5. Budget sweep: random escalation vs adaptive

Random escalation of k ROIs per specimen fold (20 seeds each; total 3k escalated ROIs across 12; predictions are Stage-1 fusion for non-escalated, Stage-2 fusion for escalated; always accept), mean over seeds:

| Random upgrades per fold k | Escalated ROIs (of 12) | Coverage | Accepted MAE (pp) | IoU | Wrong/all | Wrong/accepted | Total cost proxy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 1.00 | 11.30 | 0.480 | 0.67 | 0.67 | 10,066,330 |
| 1 | 3 | 1.00 | 11.03 | 0.502 | 0.67 | 0.67 | 41,523,610 |
| 2 | 6 | 1.00 | 10.74 | 0.525 | 0.67 | 0.67 | 72,980,890 |
| 3 | 9 | 1.00 | 10.59 | 0.545 | 0.67 | 0.67 | 104,438,170 |
| 4 | 12 | 1.00 | 10.46 | 0.566 | 0.67 | 0.67 | 135,895,450 |

The equal-cost random comparator in the main table is different from k-per-fold: it chooses the same fold-specific escalation count as METRIX_adaptive (1 escalation total, in the AsCast fold) at seeds 0-19; its total cost is exactly 20,552,090 every seed, macro all-region MAE 11.27 +/- 0.06, coverage 1.0, wrong-stop 0.67. Only 4 possible single-ROI subsets exist in the AsCast fold, so the seed SD overstates information; exact enumeration of all 12 single-ROI escalations gives 11.232 ± 0.187 pp (range 10.678–11.364). **At equal cost proxy, adaptive's all-region MAE 11.32 is about the same as random 11.27 (and worse than 8/12 exact single-escalation controls)**; it reaches lower accepted MAE (8.20) only at lower coverage (0.92 vs 1.0) because it abstains on the single worst ROI (`AsCast_Detail_Nital`), which is exactly what the gate was built to do once. Random k-per-fold upgrading never reaches 8.20 pp accepted MAE even at always-high cost (best 10.46 pp), because fused high+SE remains biased on Q980 specimens.

## 6. Inner-validation findings that motivated the frozen design (training-only)

From `results/v1_inner` (24 fold-context rows; 3 outer contexts x 2 inner specimens x 4 ROIs; inner model trains on one specimen):

| Candidate / pooled inner metric | MAE (pp) | Notes |
|---|---:|---|
| Otsu BSE raw `bse_low` / `bse_high` | 15.67 / 14.41 | matches outer fixed baselines |
| Otsu SE raw `se_low` | 22.87 | large positive bias (+22.26 pp mean on 24 rows) |
| Otsu SE + additive offset, `se_low` | 11.68 | improves every specimen |
| Mean(BSE low raw, SE calibrated) on inner rows | 11.61 | cost ~2x always-low, 7.7% of always-high |
| Mean(BSE high raw, SE calibrated) on inner rows | 10.87 | cost near always-high |
| Inner mask-disagreement gate (T=0.70) | 11.63 all / 9.00 accepted at cov 0.92 | cost 41.1M, worse cost-effectiveness than pair fusion on inner |
| Fitted-threshold candidates | worse than Otsu on inner (e.g. fitted base 22.8-36.3 pp across configs) | rejected; Otsu retained |

The original v1 ridge risk heads (4 training ROIs in inner loop) overfit and were often inverted (e.g. risk_low 0.0 on an ROI with 51.1 pp error; stage-2 AUROC mostly poor). v1 was redesigned to use only one calibration parameter (SE offset) and one interpretable reliability signal (cross-detector mask disagreement). This negative history is part of the scientific result: small-n reliability learning is fragile; simple cross-detector measurement + fusion is more trustworthy.

## 7. Limitations and honest interpretation

- **Tiny benchmark / effective n ≈ 3 specimens:** 3 specimens, 12 ROIs, 4 starter views each; ROIs are nested in specimens. One ROI changes coverage by 8.3 pp and macro MAE materially; cluster-jackknife descriptive SE for adaptive accepted MAE is 2.87 pp (LOSO range 5.75–10.72 pp); no confidence intervals or significance claims are warranted (`docs/METRIX-SUPPLEMENTARY-RESULTS.md` §5).
- **Previously exposed outer test:** see top disclosure. This is not a pristine hidden test; the frozen procedure was followed after exposure, and all thresholds/seeds are reported. All supplementary analyses are post-hoc and retrospective.
- **Wrong-stop remains high:** 0.611 of accepted predictions exceed the 5 pp tolerance (macro; 7/11 = 0.6364 pooled/micro), mostly due to Q980_9h_AC where every ROI is over-estimated. Mask disagreement is not a calibrated uncertainty measure and does not detect systematic specimen-level bias. D_low AUROC is 0.875, but nominal ROI-level permutation p-values (p=0.0242 one-sided, 0.0485 two-sided) are exploratory/unclustered; cluster-aware descriptives (effective n ≈ 3 specimens) and fragility checks (AUROC 0.667 excluding the three Nital ROIs; Spearman permutation p=0.109) mean no specimen-generalizable significance claim is warranted — real but fragile and driven partly by one outlier; within-specimen discrimination is confounded with ROI type/etchant/magnification (AsCast positives both Nital, negatives both Vilella; Q980_0h_WC positives both Overview, negatives both Detail; Q980_9h_AC all positive).
- **Accepted vs all-region error:** the headline 8.20 pp is accepted-only MAE at coverage 0.9167 (11/12), macro (pooled/micro 8.6579 pp; wrong-stop/accepted 0.6111 macro vs 7/11=0.6364 pooled). All-region MAE is 11.32 pp (11.3152), about the same as the always-accept pair 11.30 pp and equal-cost random mean 11.27 pp (11.266); at equal cost proxy adaptive is not better than random on all-region MAE. Abstention avoids accepting the 40.55 pp error on `AsCast_Detail_Nital`; it does not remove that reported estimate/error. Equal-cost random seeds 0–19 accept all 12 ROIs (coverage 1.00) and are not a matched-coverage comparator; the 144 cost+coverage-matched controls are a 12×12 enumeration grid (not independent draws): 7/144 lower accepted MAE mainly because the gate abstained on the single worst ROI (1/12 possible abstentions), not a significance test and not evidence the gate adds value over random; 96/144 lower all-region MAE. The frozen seed SD arises from only 4 distinct subsets in the AsCast fold; exact enumeration of all 12 single-ROI escalations gives 11.232 ± 0.187 pp.
- **High-dwell upgrade value is not established at T=0.70:** a post-hoc immediate-abstention policy (`pair_gate_immediate_abstain_no_upgrade`) on the same frozen T=0.70 and pair predictions reduces the cumulative cost proxy by **51.02% under replay** (20,552,089.6 → 10,066,329.6; 15.7% → 7.7% of always-high) while matching adaptive's accepted MAE 8.2005 pp, coverage 11/12, accepted IoU 0.5209 and wrong-stop 0.5833/0.6111 (all-region MAE 11.3020 vs 11.3152 pp); at T=0.70 the stage-2 upgrade flipped 0/12 tolerance statuses and changed no accept/abstain decision. The saving is the cost identity of one `bse_high` view on the single escalated ROI. **Scope:** escalation changes decisions at other thresholds (T-grid 0.50–0.95 in supplement; differences at T=0.50/0.60/0.65), so this is not evidence high-dwell imaging is never useful. Limitations: high wrong-stop (7 of 11 accepted exceed 5 pp; macro per specimen), coverage 11/12 not all, cost proxy not time/dose, retrospective/post-hoc on an exposed outer test with effective n ≈ 3 specimens — not a free or unconditional improvement.
- **Cost is a proxy:** dwell seconds x pixels, not microscope time or electron dose. `se_low` cost equals `bse_low` for the standard crop; high BSE costs ~20-33x low depending on dwell. `METRIX_adaptive` cost is dominated by the one high-view escalation.
- **Masks approximate:** starter masks are approximate annotations; only the magenta `EutecticCarbides_all` class is the target. Otsu segmentation IoU is modest (0.46-0.57 for BSE masks). Under a ±2 px reference-band partition, only 4.8–12.3% of XOR error pixels lie in the boundary band; most error is bulk exterior FP / interior FN. ±1–2 px reference perturbation moves adaptive accepted MAE between 7.51 and 9.66 pp without changing coverage.
- **Extended Dataset — HOLD / CONDITIONAL GO, not used:** all numbers are on the 48 starter images; Full Dataset feasibility is separate (`docs/FULL-DATASET-FEASIBILITY.md`); conditional-go criteria are in `docs/AMENDMENTS.md` §4. No download/extraction/processing/training/tuning was performed for this repository.
- **No Claude/LLM contribution:** $0 spent; METRIX v1 is fully deterministic and reproducible without an API key. Any future Agentic Decision Layer must be an additive, logged layer that never gates these core results.

## 8. Reproduce

```powershell
$env:PYTHONPATH='src;.tools'   # .tools holds pytest locally (not tracked)
python scripts/run_v1_inner.py --data data/processed --output results/v1_inner
python scripts/run_outer.py --data data/processed --output results/v1_outer
# Supplementary / post-hoc (new 17 Dec 2026; does NOT modify frozen results; SHA256 checked before/after):
python scripts/supp_run_all.py                # -> results/supplementary/ (verifies 72/72 frozen rows, replay, provenance)
python scripts/supp_plot_fixes.py             # -> results/supplementary/figures/*.png (incl. label-fixed error-cost-coverage copy)
python scripts/run_notebook_03.py             # rebuilds + executes notebooks/03_METRIX_supplementary.ipynb (real captured outputs)
python scripts/supp_build_figure_package.py   # -> deliverables/METRIX-Figure-Source-Package/ + ZIP
```

`run_v1_inner.py` guards against reading outer-test labels; `run_outer.py` guards every fitting/evidence call to training ROIs only. Both use only numpy/scipy/Pillow already in the starter environment, plus pytest for tests. Exact current full-suite and clean-clone verification evidence (including the 13 new supplementary tests) is recorded in `docs/VERIFICATION-REPORT.md`; the frozen v1 baseline suite was 33 passed (11 METRIX + 22 starter).

**Clean-clone verification (17 Dec 2026):** a fresh clone of the public repository `https://github.com/dFRYXlab/METRIX` (commit `c13031b`, frozen pipeline code identical to current) passed all 33 tests and reproduced both frozen evaluations exactly: `summary.json`, `policies_summary.csv`, `rows.csv`, `threshold_sensitivity_rows.csv`, `budget_sweep.csv`, `random_rows.csv` for outer, and `summary.json`, `rows.csv`, `view_metrics.csv` for inner were equal to the frozen outputs. Notebooks 01 and 02 were executed cell-by-cell in the local verification harness (not a Colab cloud run): notebook 01 ran real segmentation and policy evaluation on both synthetic demo and public starter data; notebook 02 recomputed all policy metrics and the 20-seed random distribution from the per-ROI rows and matched `summary.json`. `scripts/plot_v1_scientific.py` re-derived the four training-only fold models, asserted every selected prediction/decision against `rows.csv`, and produced the four additional figures. See `docs/VERIFICATION-REPORT.md` and `docs/EXPECTED-OUTPUT-CHECKLIST.md`.

## 9. Deliverables and companion files

- `docs/PROJECT-SUMMARY.pdf` and `docs/PROJECT-SUMMARY.md` — rendered 2-page project documentation and editable source
- `docs/FULL-DATASET-FEASIBILITY.md` — Extended Track assessment (not adopted; alignment UNCONFIRMED)
- `docs/AGENT-EXECUTION-LOG.md` — free-model/subagent record and Claude $0 ledger
- `docs/METRIX-SUPPLEMENTARY-RESULTS.md` — supplementary/post-hoc results (a)–(h): measurement checks, bias/calibration, boundary decomposition, reliability/loso/jackknife, view effects, policy comparison, exact matched controls, replay trace, provenance audit, annotation-boundary sensitivity
- `docs/EXPECTED-OUTPUT-CHECKLIST.md` — item-by-item 3.19 Official Expected Output traceability matrix + organizer baseline comparison
- `docs/VERIFICATION-REPORT.md` — full-suite tests, supplementary verification, replay/provenance, notebook 03 execution, figure package, clean-clone evidence
- `docs/AMENDMENTS.md` — Scientific Amendments (17 Dec 2026): approved supplementary scope, wording corrections, Extended Dataset HOLD/CONDITIONAL GO criteria (no data used)
- `scripts/plot_v1_results.py`, `scripts/plot_v1_scientific.py`, `scripts/supp_plot_fixes.py` — frozen figures and supplementary figures (incl. `results/supplementary/figures/error_cost_coverage_v2.png`; canonical frozen figure untouched)
- `scripts/supp_run_all.py`, `scripts/supp_build_figure_package.py`, `scripts/run_notebook_03.py` — supplementary pipeline, figure package builder, notebook 03 execution harness
- `notebooks/02_METRIX_v1_results.ipynb` — frozen results summary, independent metric recomputation, and optional live replay into a temporary directory
- `notebooks/03_METRIX_supplementary.ipynb` — executable supplementary analyses (a)–(h) with real executed outputs
- `deliverables/METRIX-Figure-Source-Package/` and `deliverables/METRIX-Figure-Source-Package.zip` — canonical figure source package (303 files, 303 manifest rows: raw results, plot-ready CSVs, real SEM panels/masks/labels/disagreement/boundary maps, scripts, manifest, data dictionary)
- `docs/AGENT-EXECUTION-LOG.md` — free-model/subagent record and Claude $0 ledger; no pending Claude proposal file exists (no Claude call authorized or made)
- `tests/test_supp.py` — 17 tests for supplementary modules (determinism, guards, matched controls, cluster-aware reliability, immediate-abstain T-grid, `decide_final` branch logic, sensitivity)
