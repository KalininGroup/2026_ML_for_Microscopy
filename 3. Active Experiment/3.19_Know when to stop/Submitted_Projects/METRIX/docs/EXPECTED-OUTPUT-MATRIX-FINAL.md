# METRIX — Final Expected Output requirement matrix (evidence-backed)

**Date:** 2026-12-18, about 08:45 ICT.
**Prepared by:** Claude (Opus 5.5, `claude-opus-5-5`).
**Base:** `main` at `651fac9` plus the uncommitted completion work, recorded in the commit that adds this file.
**What this file adds:** it re-checks `docs/EXPECTED-OUTPUT-CHECKLIST.md` against the official text and does not replace it. That checklist holds the full per-row numbers.
**Status rule:** PASS needs an executed and verified artefact. Existing documentation alone does not count.

## Status vocabulary

Each requirement row is placed on a maturity ladder:

| Code | Meaning |
|---|---|
| Impl | implemented |
| Exec | executed |
| Ver | numerically verified |
| Sci | scientifically supported |
| UI | integrated into the Workbench |
| Pres | presentation-ready |

## Official text (verbatim, from the challenge page provided by the owner)

> **Challenge.** … Build a workflow that estimates eutectic-carbide area fraction, reports uncertainty, and decides whether to accept the measurement, request another available observation or flag an unreliable result. Use registered images of the same regions under low/high-dwell and SE/BSE settings. Begin with robust measurement and acceptance/rejection; extend to acquisition decisions through replay of recorded views.
>
> **Expected output.** A useful result is an executable notebook and decision trace showing when extra observations help and when they do not. Compare measurement error, accepted-region coverage, wrong-stop rate and cumulative observation cost against fixed acquisitions and random upgrades. Evaluate on held-out specimens and include the training-average fraction as a sanity baseline. This is a controlled proof of concept using recorded data; cost is a documented dwell-based proxy.

## Matrix

Notation:
- "v1" = frozen METRIX v1 (`METRIX_adaptive`, T = 0.70).
- "U1" = the supplementary METRIX-U1 report.
- Figure paths are under `claude_u1/figures/`.

| # | Exact requirement | Implementation | Experimental evidence | Visual evidence | Verification procedure | Result | Status | Maturity reached | Remaining limitation | Corrective action |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 | "estimates eutectic-carbide area fraction" | `src/reliable_sem/v1_final.py` (Otsu + SE offset + BSE/SE fusion) | `results/v1_outer/rows.csv`, 12 ROIs × policies | fig2, fig3, fig4 | Workbench start re-checks all 12 ROIs against `rows.csv` (12/12, 0 mismatch); fig2 recomputed masks against `rows.csv` | Fraction in [0, 1] for 12/12 ROIs. All-region MAE 11.32 pp (v1). **Accuracy is poor:** 0 of 3 specimens below 5 pp all-region MAE | **PARTIAL**: it executes and is verified, but is not accurate at the 5 pp tolerance | Impl, Exec, Ver, UI, Pres | specimen bias 8–13 pp; approximate references | none possible before the deadline; disclosed |
| R2 | "reports uncertainty" | v1: mask disagreement D and `reliability_score = 1 − D` (not a probability). U1: u_sens, u_det, B_train and a non-identifiability status | `claude_u1/results/u1_decision_traces.csv`; `results_v101/` | fig6; Workbench U1 panel | v1.0.1 verification script; terminology audit | Uncertainty is reported but is **non-probabilistic**. The reference falls inside the U1 envelope for 10/12 ROIs (mean half-width 21.6 pp). The image-only range covers 6/12. f ± u_sens covers the threshold-perturbed estimates for 0/12 (corrected in v1.0.1) | **PARTIAL**: reported, but not calibrated | Impl, Exec, Ver, UI | n = 3 specimens; the envelope is a heuristic | terminology corrected (`METRIX-U1-CORRECTIONS-v1.0.1.md`) |
| R3 | "decides whether to accept …, request another available observation or flag an unreliable result" | `decide_final` returns ACCEPT, REQUEST BSE-high or ABSTAIN | `rows.csv`, `f_replay_trace.csv` | Workbench replay (screenshots); fig4, fig5 | Workbench replay of `AsCast_Detail_Nital`: REQUEST then ABSTAIN; 32+ Workbench tests | All three actions occur: 11 ACCEPT, 1 REQUEST then ABSTAIN | **PASS** (functional) | Impl, Exec, Ver, UI, Pres | decision quality covered in R7 | — |
| R4 | "executable notebook" | `notebooks/01`, `02`, `03`; local harness `scripts/execute_notebook_local.py` (`nbclient` is not installed) | Run on 2026-12-18 09:17 ICT, outputs stored in `*.executed.ipynb`:<br>• **01** (starter walkthrough, synthetic demo data): 7/7 cells, 0 errors, 3 figures. Its setup-cell `pip install -e .` was intercepted and logged in the notebook metadata, so no environment change.<br>• **02** (frozen v1 results): 6/6 cells, 0 errors. It recomputes all 7 policies from `rows.csv` and matches `summary.json` within relative tolerance 1e-9.<br>• **03** (supplementary): 11/11 cells, 0 errors | 02 embeds the frozen figures; 01 shows demo views, masks and the trade-off plot | `nbformat` JSON check; harness exit code 0 | All three notebooks execute with stored outputs | **PASS** (local). Colab: **NOT TESTED** | Impl, Exec, Ver | harness rather than a Jupyter kernel; no Colab cloud run | owner: optional Colab run |
| R5 | "decision trace" | `rows.csv` per ROI; `f_replay_trace.csv` (37 steps); Workbench decision-trace table; U1 `access_log` | files listed | Workbench trace panel (screenshots); fig3, fig4 | trace re-derived in the Workbench (12/12 match) | Per-step trace with view, cost and decision | **PASS** | Impl, Exec, Ver, UI, Pres | — | — |
| R6 | "showing when extra observations help and when they do not" | v1 escalation (1 ROI); U1 retrospective value-of-information analysis; supplementary T-grid | `u1_voi_retrospective.csv`; `results/supplementary/c_per_roi_view_effects.csv`, `d_immediate_abstain_tgrid.csv` | **fig5** | `verify_u1_v101.py` section 5.3 | BSE-high: mean +0.84 pp, median +0.09 pp, 7/12 improved, best +7.49, worst −0.75 pp. 5 pp status changed for 0/12 ROIs at 12.5× per-ROI cost. **Retrospective only:** at T = 0.70, v1 acquired BSE-high for just 1 ROI, and it did not help (−0.16 pp) | **PARTIAL**: well documented, but mostly retrospective; in practice the extra observation rarely helps | Impl, Exec, Ver, Pres (UI for v1 only) | 1 policy-acquired escalation; no prospective test | disclosed in the fig5 labels |
| R7 | "Compare measurement error, accepted-region coverage, wrong-stop rate and cumulative observation cost against fixed acquisitions and random upgrades" | `run_outer.py` policies; 20-seed random; exact enumeration controls | `policies_summary.csv`; `e_matched_*` | **fig7**; Workbench Benchmark tab | numbers re-read from the CSVs | **v1 vs always-low:** 11.32 vs 15.67 pp all-region MAE, cost 20.6 M vs 5.0 M. **vs always-high:** 14.41 pp, 130.9 M. **vs random equal-cost:** 11.27 ± 0.06 pp all-region MAE, coverage 1.0, 8 wrong stops; v1 has 11/12 coverage and 7 wrong stops. **Not better than random on all-region MAE.** v1's accepted-MAE advantage (8.20) comes mainly from abstaining on the one gross failure. **Immediate abstention** (same gate, no BSE-high purchase) gives identical decisions at half the cost (10.07 M). **METRIX-v2** (3 variants, pre-registered at 09:15 and fitted on training data only; `metrix_v2/RESULTS.md`) beats neither equal-cost random nor a matched-coverage random gate; its all-region MAE is 13.06 pp | **PASS** that the comparison was done. **FAIL** for "demonstrably useful trade-off vs random" | Impl, Exec, Ver, UI, Pres | effective n = 3; outer data exposed | reported honestly; no superiority claim |
| R8 | "Evaluate on held-out specimens" | 3 specimen-held-out folds; guarded label loaders | `summary.json` folds; `g_provenance_audit.json` | fig2 and fig4 show per-specimen results | U1 `AccessViolation` tests; the poisoned-label replay | Held out per specimen. **The outer test was exposed before the freeze**, so the results are retrospective | **PARTIAL**: the protocol PASSes, but the evaluation is not pristine | Impl, Exec, Ver | exposure | disclosed everywhere |
| R9 | "include the training-average fraction as a sanity baseline" | `training_mean` policy | `policies_summary.csv`: 14.26 pp, 12/12 wrong stops | fig7 | numbers match the organiser baseline (14.26) | included | **PASS** | Impl, Exec, Ver, UI, Pres | — | — |
| R10 | "cost is a documented dwell-based proxy" | `view_cost` = dwell_s × 10⁶ × pixels | `rows.csv` `cost_proxy` | fig5, fig7; Workbench | Workbench checks cost against frozen rows (exact) | documented and labelled "proxy, not time or dose" | **PASS** | all six | — | — |
| R11 | "Use registered images of the same regions under low/high-dwell and SE/BSE settings" | 4 views per ROI loaded | `index.json`, 48 `.npy` files | **fig1** | figure uses the real `.npy` files | All 4 views are shown. v1 uses BSE-low, SE-low and BSE-high; **SE-high is not used by v1** | **PASS** | Impl, Exec, UI (3 views), Pres | SE-high unused | — |
| R12 | "Begin with robust measurement and acceptance/rejection" | v1 gate on D | `rows.csv` | fig3, fig4 | — | The gate rejects the gross failure (`AsCast_Detail_Nital`, 40.5 pp). It accepts all 4 Q980_9h_AC ROIs, and all 4 are wrong (> 5 pp) | **PARTIAL**: robust to gross failures, blind to shared bias | Impl, Exec, Ver, UI, Pres | shared bias cannot be identified from the acquired views (U1, Proposition 1) | U1 reports this explicitly |
| R13 | "extend to acquisition decisions through replay of recorded views" | `core.Replay`; Workbench replay state machine | `f_replay_trace.csv` | Workbench screenshots | Workbench tests; U1 `SequentialStore` tests | replay works; unacquired views return 403 | **PASS** | all six | — | — |
| R14 | "controlled proof of concept using recorded data" | — | — | — | — | Claims kept retrospective throughout | **PASS** (scope respected) | — | — | — |
| R15 | Official `docs/evaluation.md` §8–10: "Aggregate … macro-average across specimens. Keep per-specimen outcomes visible. Report accepted coverage and both wrong-stop denominators … Repeat the random comparator with several fixed seeds (e.g. 0–19) … Evaluate all methods at several declared budgets to show the tradeoff" | `run_outer.py` macro aggregation; both wrong-stop denominators; 20 seeds (0–19); budget sweep (`random_budget` k = 0–4 per fold × 20 seeds; adaptive T = 0.50–0.95) | `results/v1_outer/budget_sweep.csv` (110 rows), `policies_summary.csv`, `summary.json` per-specimen blocks. Random, all ROIs accepted, all-region MAE: k=0: 11.30 pp at 10.1×10⁶; k=1: 11.03 ± 0.31 pp at 41.5×10⁶; k=2: 10.74 ± 0.31 pp at 73.0×10⁶; k=3: 10.59 ± 0.20 pp at 104.4×10⁶; k=4: 10.46 pp at 135.9×10⁶. Adaptive threshold sweep (accepted MAE / coverage / cost): T=0.50: 2.07 pp / 0.25 / 135.9×10⁶ … T=0.70: 8.20 pp / 0.92 / 20.6×10⁶ | fig7 (single budget); `docs/SCIENTIFIC-CONTRIBUTION.md` §3; Workbench Benchmark tab | Read back from the CSVs on 2026-12-18 at 10:20 | Done at several budgets, with per-specimen results and both denominators. Coverages differ, so there is no single-scalar winner | **PASS** (protocol) | Impl, Exec, Ver, UI | adaptive and random are not compared at matched coverage except through the post-hoc 144-point grid | — |

## Summary

| Status | Count | Rows |
|---|---|---|
| PASS | 9 | R3, R4 (notebooks 01–03, local), R5, R9, R10, R11, R13, R14, R15 |
| PASS (comparison done) / FAIL (superiority over random) | 1 | R7 |
| PARTIAL | 5 | R1, R2, R6, R8, R12 |
| NOT TESTED | 0 | — |

Prospective acquisition usefulness is not tested. No dataset for it exists.

**Bottom line.** The deliverable *form* required by the Expected Output is met (trace, comparison, held-out folds, baseline, cost proxy). All three notebooks execute locally with stored outputs; Colab was not tested. The *scientific outcome* is a well-documented negative or partial result:
- METRIX v1 does not beat equal-cost random upgrades on all-region MAE.
- v1 accepts systematically biased measurements; 7 of its 11 acceptances are wrong at 5 pp.
- The extra observation rarely helps.

These are legitimate findings for a "know when to stop" proof of concept, provided they are presented as such. They do not support any claim of a reliable measurement system.
