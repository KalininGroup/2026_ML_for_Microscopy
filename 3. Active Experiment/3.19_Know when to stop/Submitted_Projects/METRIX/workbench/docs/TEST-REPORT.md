# METRIX Workbench — Test Report

- Date: 17 Dec 2026 (Asia/Bangkok). Machine: local Windows, `C:\Python314\python.exe` (Python 3.14.4).
- Clone: `G:\michack3-wb`, branch `workbench/metriex`, commit: see `git -C G:\michack3-wb log -1 --format=%H` (`workbench/` commit).
- Raw logs committed next to this file: [`test-output.txt`](test-output.txt) (pytest) and [`selfcheck-output.txt`](selfcheck-output.txt) (engine/benchmark self-check).

## 1. Commands and actual results

```powershell
cd G:\michack3-wb
C:\Python314\python.exe workbench\selfcheck.py
C:\Python314\python.exe -m pytest workbench\tests -q -p no:cacheprovider
```

| Command | Result | Time | Evidence |
|---|---|---|---|
| `workbench\selfcheck.py` | **PASS** — exit code 0; `engine verification vs rows.csv: checked=12 matched=12 mismatches=0`; `SELF-CHECK: PASS` | ~10 s on cache hit | `selfcheck-output.txt` |
| `pytest workbench\tests -q -p no:cacheprovider` | **32 passed, 1 warning**, exit code 0. Final run on the committed code: **99.34 s (0:01:39)**, wall `ELAPSED_SECONDS=104`; an earlier run of the same suite: 82.31 s, wall 86.9 s | 82–104 s on cache hit (first cold run additionally fits the 3 fold models with `fit_final_v1`, ~1 min) | `test-output.txt` |

Warning: only `anyio`'s `PytestRemovedIn10Warning` from the installed FastAPI/pytest plugin stack; no test warning.

Environment packages: fastapi 0.136.1, starlette 1.0.0, uvicorn 0.47.0, numpy, scipy, Pillow, httpx 0.28.1 (already present), pytest 9.2.0 (+ iniconfig 2.3.1, pluggy 1.7.0 — installed via pip for tests only).

## 2. Self-check output summary (`workbench/selfcheck.py`)

- Fold SE offsets recomputed live: held-out AsCast `-26.0145 pp` (`-0.26014459133148193`), held-out Q980_0h_WC `-22.9985 pp` (`-0.22998547554016113`), held-out Q980_9h_AC `-17.7568 pp` (`-0.17756831645965576`).
- All 12 ROIs: step-by-step replay final decision (action, reason, requested, cost proxy, prediction, risk/reliability, stop stage) equals frozen `results/v1_outer/rows.csv`; fresh-session determinism holds; accepted ROIs expose the accepted fraction, the ABSTAINED ROI exposes no candidate.
- Evaluation-only payload vs `rows.csv`: `error_pp`, `iou`, `wrong_stop` equal for all 12 ROIs.
- Benchmark primary (from frozen artefacts): coverage `0.9167` (11 accepted), accepted-only macro MAE `8.2005 pp`, pooled accepted MAE `8.6579 pp`, all-region candidate MAE `11.3152 pp`, total cost proxy `20,552,089.6`; cross-checks `policies_summary_vs_rows=True (0 mismatches)`, `summary_json_vs_rows=True (0 mismatches)`, `threshold=True`.

| ROI | Final action | Engine reason | D_low | D_high | Cost proxy | Eval \|error\| pp | Wrong stop (eval only) |
|---|---|---|---:|---:|---:|---:|---|
| AsCast_Detail_Nital | ABSTAIN | abstain_high_se_mask_disagree | 0.9249 | 0.9241 | 11,114,905.6 | 40.546 (withheld candidate, counterfactual) | no (not accepted; candidate would be wrong) |
| AsCast_Detail_Vilella | ACCEPT | accept_low_se_mask_agree | 0.5136 | N/A | 1,048,576.0 | 0.282 | no |
| AsCast_Overview_Nital | ACCEPT | accept_low_se_mask_agree | 0.6807 | N/A | 629,145.6 | 7.310 | yes |
| AsCast_Overview_Vilella | ACCEPT | accept_low_se_mask_agree | 0.6592 | N/A | 1,048,576.0 | 1.915 | no |
| Q980_0h_WC_Detail_Nital | ACCEPT | accept_low_se_mask_agree | 0.5222 | N/A | 629,145.6 | 4.006 | no |
| Q980_0h_WC_Detail_Vilella | ACCEPT | accept_low_se_mask_agree | 0.5007 | N/A | 1,048,576.0 | 3.566 | no |
| Q980_0h_WC_Overview_Nital | ACCEPT | accept_low_se_mask_agree | 0.6227 | N/A | 629,145.6 | 17.081 | yes |
| Q980_0h_WC_Overview_Vilella | ACCEPT | accept_low_se_mask_agree | 0.6185 | N/A | 1,048,576.0 | 8.643 | yes |
| Q980_9h_AC_Detail_Nital | ACCEPT | accept_low_se_mask_agree | 0.6738 | N/A | 629,145.6 | 6.759 | yes |
| Q980_9h_AC_Detail_Vilella | ACCEPT | accept_low_se_mask_agree | 0.5387 | N/A | 1,048,576.0 | 20.861 | yes |
| Q980_9h_AC_Overview_Nital | ACCEPT | accept_low_se_mask_agree | 0.6844 | N/A | 629,145.6 | 14.818 | yes |
| Q980_9h_AC_Overview_Vilella | ACCEPT | accept_low_se_mask_agree | 0.6179 | N/A | 1,048,576.0 | 9.995 | yes |

Tolerance for `rows.csv` comparison (same as `engine_adapter._verify_against_frozen_rows`): booleans/strings exact; `cost_proxy` `|Δ| ≤ 1e-6` (recomputed in memory); all other floats `|Δ| ≤ 1e-9`. Observed differences were 0 for all fields.

## 3. Test suite (32 tests, `workbench/tests/test_workbench.py`)

| Group | Test(s) | What is verified |
|---|---|---|
| Meta / folds / engine version | `test_meta_dataset_folds_and_versions` | 12 ROIs, 3 specimens × 4, frozen config, fold training sets, exact SE offsets, 12/12 live engine verification, `se_high` flagged not in frozen v1, dwell/cost formula, engine version in `/api/meta`, `synthetic=false`, no physical scale |
| Observation viewer | `test_observation_viewer_acquired_only_and_se_high_unavailable`, `test_unknown_session_returns_404` | Acquired-only PNGs; 403 for unacquired views and `se_high` (image/mask/overlay); 409 for manual `se_high`/out-of-order request; step-after-decision is a no-op; unknown session 404 |
| 12-ROI replay vs frozen rows.csv | `test_all_rois_replay_matches_frozen_rows_csv[12 params]` | For every ROI: final action/accepted/reason/requested/stage, exact cost, D_low/D_high/IoU/score/risk indicators, accepted measurement == frozen prediction, mask source & mask-area vs fused distinction, withheld state for abstain, trace costs reconcile, no evaluation leakage |
| Withheld candidates | `test_withheld_candidate_never_appears_for_abstained_roi` | Observation payload of `AsCast_Detail_Nital` contains none of the candidate values (prediction, fused_low, high, low, se_raw, se_pred); only D_low/D_high explain the decision |
| Escalation → abstention | `test_escalation_to_abstention_trace` | BSE-low → SE-low → REQUEST (`D_low=0.9249 > 0.70`, Stage-1 fractions withheld) → BSE-high → ABSTAIN (`D_high=0.9241`), step costs 314,572.8 / 314,572.8 / 10,485,760.0 = 11,114,905.6, BSE-high blocked before acquisition, evaluation 409 before decision, evaluation after: withheld candidate 21.50 % vs reference 62.05 % = 40.55 pp, avoided wrong acceptance; counterfactual METRIX_pair equals frozen rows |
| Wrong acceptance only in evaluation | `test_wrong_acceptance_visible_only_in_evaluation_mode` | `Q980_9h_AC_Detail_Vilella`: ACCEPT 40.18 % in observation mode with zero reference/error fields; evaluation shows reference 19.32 %, error 20.86 pp > 5 pp, `wrong_accept`, consistent with session; observation state unchanged after evaluation access |
| Access isolation | `test_future_view_pixels_and_labels_are_never_read_before_acquisition` | GuardedDataset raises on any unacquired/future view read and on any label access: replay reads only BSE-low after start, adds SE-low at the gate step, BSE-high pixels untouched until the BSE-high step, `se_high` never read, 0 label calls, decision equals rows.csv |
| Evaluation hidden | `test_hiding_evaluation_data_does_not_change_any_decision` | NoLabelDataset (every `label()` raises) + evaluation layer disabled: all 12 decisions, measurements, reliability, traces, costs identical to the normal server; `/api/evaluation/*` and evaluation-inclusive export return 403; normal export still contains no evaluation data |
| Reset / determinism | `test_reset_and_replay_determinism`, `test_sessions_are_isolated_per_roi` | Reset clears acquired/history/decision/cost and increments epoch; replay after reset is identical field-by-field (per step and final); sequential stepping equals `/api/replay/full`; mid-replay reset removes stale REQUEST state; sessions isolated per ROI and sid collision starts a new session |
| Evaluation consistency | `test_evaluation_payload_matches_frozen_controls_and_thresholds`, `test_evaluation_reference_mask_is_real_and_matches_rows` | All 12 ROIs: actual values, 5 frozen counterfactual controls and all 10 threshold-sweep points equal frozen `rows.csv` / `threshold_sensitivity_rows.csv`; primary T=0.70 equals actual decision; reference mask PNG is 1024×1024 binary with pixel fraction equal to frozen `reference_fraction` |
| Benchmark | `test_benchmark_numbers_and_crosschecks`, `test_benchmark_isolated_from_undecided_replay_session` | Independent recomputation from rows.csv: accepted-only macro MAE 8.20 pp, pooled accepted 8.66 pp, all-region candidate 11.32 pp, coverage 11/12, wrong-stop 0.583/0.611, cost 20,552,089.6; per-specimen (AsCast 0.75, 3.17 pp, all-region 12.51 pp, cost 13,841,203.2; etc.); equal-cost random mean 11.27 ± 0.06 at coverage 1.00, `matched_coverage_with_adaptive=False`; threshold sweep and budget sweep; cross-check consistency booleans; source file downloads and traversal guard. W3: `/api/benchmark` flagged `retrospective/evaluation_only/contains_reference_annotations`; undecided replay payload has no reference/error fields, is unchanged by benchmark access, and benchmark data never enters replay state |
| Export | `test_export_reflects_actual_selected_state`, `test_export_of_abstained_roi_withholds_candidate` | Mid-replay export has only BSE-low assets and blank reported fraction; decided accepted export has 2 observations + 2 masks + 2 overlays + trace/roi_summary/manifest, provenance & engine verification; evaluation files only with `include_evaluation=1` after decision; JSON mirrors state; ABSTAIN export contains 3 acquired views, no `__se_high`, no candidate values in observation-mode files, no `evaluation/`; evaluation-inclusive export keeps observation files identical and puts counterfactuals under `evaluation/` only |
| Errors & static UI | `test_missing_data_is_reported_explicitly`, `test_static_ui_and_health_are_served`, `test_static_ui_result_values_are_bound_to_api_not_hardcoded` | 503 + explicit message for missing processed data, benchmark still loads; UI assets served; no mockup literals; **W1 guard:** no benchmark/result literals in `static/app.js` / `index.html`, values bound via `benchFacts()`/`thresholdText()` from `/api/benchmark`/`/api/meta`; **W2 guard:** error–coverage chart contains accepted-only + all-region adaptive MAE, equal-cost random mean, controls and explicit `UNEQUAL COVERAGE` label; bindings resolve to frozen 8.20 / 11.32 / 8.66 / 0.9167 / 11.27 |
| Slow full refit | `test_full_refit_matches_frozen_rows_and_stage1_equivalence` | Fresh engine with `use_cache=False`, `fit_final_v1` refit all folds (~60 s): offsets exact, verification 12/12, 0 mismatches; Stage-1 partial evidence (BSE-low + SE-low only) equals engine's full `evidence()` fields and masks for every ROI while high-stage fields are NaN/None; replay equals rows.csv |

## 4. Claude B Round 1 findings W1–W4 — closure evidence

| ID | Disposition | Evidence |
|---|---|---|
| W1 | **Closed** | All benchmark/result literals removed from `static/app.js` and `static/index.html`; chart/table/KPI/disclosure/About strings are derived from `/api/benchmark` via `benchFacts(b)` (and policy threshold via `/api/meta`/replay state via `thresholdText()`). Enforced by `test_static_ui_result_values_are_bound_to_api_not_hardcoded` (forbidden literal list + required bindings + live resolution check). `node --check workbench/static/app.js` passes. |
| W2 | **Closed** | `svgCoverageChart` now plots, at adaptive coverage 0.9167, both accepted-only macro MAE (8.20 pp, green circle) and all-region candidate MAE (11.32 pp, teal diamond, withheld Stage-2 candidate for the abstained ROI), shows equal-cost random mean 11.27 pp at coverage 1.00 and controls at coverage 1.00, and states `UNEQUAL COVERAGE: METRIX_adaptive 0.9167 (11/12) vs full-coverage controls / equal-cost random 1.00 (12/12)` plus a footnote that accepted-only MAE is not comparable across coverages. Same contrast is repeated in the error–cost chart and HTML subtitle. Screenshot `08_benchmark_charts.png` refreshed after the fix. Guarded by test. |
| W3 | **Verified / labelled** | `/api/benchmark` does contain retrospective per-ROI reference/error rows (`primary_roi_rows`, 12 rows) because the Benchmark tab displays them. They are now explicitly flagged in the payload (`retrospective: true`, `evaluation_only: true`, `contains_reference_annotations: true`, `replay_isolation_note`) and in the UI (amber "evaluation only" badge, panel subtitle "retrospective evaluation-only data", per-row `reference_note: evaluation-only reference annotation`, counterfactual label for the abstained ROI). Replay/observation endpoints never call or merge this payload: `test_benchmark_isolated_from_undecided_replay_session` shows an undecided session payload contains no reference/error/wrong-stop keys or values, is unchanged by benchmark access, evaluation endpoints return 409 until decided, and the final decision matches `rows.csv`. `test_hiding_evaluation_data_does_not_change_any_decision` confirms all 12 decisions are identical with all labels inaccessible and the evaluation layer disabled. |
| W4 | **Closed by this commit/test run** (MTC independent validation pending) | `workbench/` committed on branch `workbench/metriex` and pushed to `origin workbench/metriex` only; this report + raw logs + 14 screenshots + README/feature checklist/demo script/trace committed. MTC should independently re-run the two commands in §1. |

## 5. Browser / live-server checks

- Live server: `C:\Python314\python.exe workbench\serve.py --port 8765`; `/api/health` → `{"status":"ok","engine_ready":true,"evaluation_enabled":true,"benchmark_available":true,...}`; `/api/meta` → `engine_version: metrix-reliable-sem v0.1.0 · frozen METRIX v1 (policy METRIX_adaptive, method otsu, T = 0.70)`, `result_version: v1_outer (frozen 2026-12-16/17)`.
- 14 real screenshots in `workbench/docs/screenshots/` captured from the running app with headless Chrome (URLs/sizes in `screenshots/README.md`); benchmark sections 08/09/10/14 are pixel-exact crops of `11_benchmark_full.png`.
- Node syntax check `node --check workbench/static/app.js` → exit 0.
- Not covered by automated tests: actual pixel-level visual regression / cross-browser layout (only headless Chrome screenshots were reviewed); zoom/pan are pointer-event handlers verified by code review and live DOM presence, not by an automated pointer test.

## 6. Known limitations / unresolved items

- Supplementary S01/post-hoc analyses are **not exposed** (pending MTC/S01 validation confirmation). No unstable supplementary files are read.
- `anyio` deprecation warning from third-party test stack (cosmetic).
- Headless Chrome scrolled-viewport screenshots produced blank frames; section screenshots are PIL crops of the full-page capture (no pixel edits).
- `workbench/.cache/fold_models_v1.pkl` is a local, git-ignored cache of fitted fold parameters; a clean clone refits on first launch (~1 min) and verifies against `rows.csv`.
