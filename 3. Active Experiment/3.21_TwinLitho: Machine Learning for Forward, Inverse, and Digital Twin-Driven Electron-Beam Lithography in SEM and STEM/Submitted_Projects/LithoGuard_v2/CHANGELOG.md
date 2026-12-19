# Changelog and audit record

## v2.0 (2026-12-17): AI-assisted revision (Claude Code), to be reviewed by the team

### Audit findings on v1 (verified, with evidence)
| # | Finding | Evidence | Action |
|---|---|---|---|
| 1 | The live Claude agent used `max_tokens=600`. On claude-opus-5-5, thinking is always on and counts toward this cap, so the final turn of the recorded run ended at exactly 600 output tokens. | `claude_run.json` usage[4].output_tokens = 600 | Raised to 4096. `stop_reason` is now recorded, and the loop stops on `max_tokens`/`refusal` (`claude_agent.py`). |
| 2 | Tool errors were returned without `is_error`. | code review | Errors are now flagged (both agents). |
| 3 | `make_dashboard.py` wrote `LithoGuard_Experiment_Explorer.html` two levels up, outside the project, under a name the README does not use. | path `R.parent.parent` | Now writes `Experiment_Explorer.html` in the project folder, UTF-8. |
| 4 | `make_outputs.py` and `make_adaptive_outputs.py` wrote the PDFs and frames outside the project (`ROOT.parent`), so the shipped folder had no summary PDF. | path `ROOT.parent` | Now write to `outputs_v1/`. |
| 5 | v1 calibration does not fit the halo fraction, which biases gain on the "Mismatched halo" condition. | noiseless test: gain 0.861 vs true 0.92 | v2 calibration (`calibration_v2.py`). |
| 6 | The live run's text says the diagnosis showed "a large proximity halo", but the v1 diagnose tool never estimates the halo (it returned the prior 13 nm / 0.18). This is an unsupported model statement. | `claude_run.json` | v2 diagnose reports fraction and uncertainty. Documented. |
| 7 | Re-running v1 here does not reproduce the shipped L-BFGS-B scores bit-for-bit: 12/224 and 30/240 per-case IoUs differ, with a maximum aggregate change of 0.0014. Physics baselines are identical. | `results_v2/v1_reproduction/` | Documented as BLAS/floating-point sensitivity. The original `results/` are kept unchanged. |

The v1 offline agent output is unchanged after the fixes (byte-identical to `offline_test.json`), and the refactored planner is bit-identical to the backed-up v1 module (`test_v2.py`).

### Added
- Proximity-aware calibration with sub-pixel drift, model-free noise and misfit ratio, bootstrap posterior and D-optimal coupon design.
- Autonomous two-diagnostic policy with a drift-change test, forecasting and expected-IoU plan selection.
- A five-family reproducible benchmark (192 layouts, 52 hidden processes) with ablations, cluster-bootstrap CIs, paired tests and uncertainty-quality metrics.
- Claude agent v2 (time-stepped drifting experiment; thinking blocks preserved; server-side refusal fallback; call and token caps; cost estimate).
- 13 new tests, including gradient checks and mocked API loops.
- An interactive offline dashboard v2, a 2-page PDF summary and a 2-minute demo script.

### Negative and neutral results (kept in the report)
- Ensemble-robust planning did not improve IoU (-0.013 out-of-model, -0.014 drifting, relative to nominal).
- High-noise improvement is not significant.
- The misfit-based inflation never triggered (misfit ratio 0.90-1.02).
- v2 risk maps are over-confident under misspecification (error recall 0.73 vs 0.95 for v1 out-of-model).

### Live Claude v2 run (added 2026-12-17)
- The team ran one live experiment on their own credentials: `results_v2/agent_v2_live_seed11.json` (claude-opus-5-5, 7 calls, 18,901 input / 2,091 output tokens, about $0.12). The credentials were never read or stored by the assistant, and the file contains none.
- Verified by deterministic replay (10/10 tool results reproduced exactly) and evaluator-side checks: `results_v2/agent_v2_live_seed11_verification.txt`.
- Measured simulated IoU 0.948 in one trial. Claude correctly rejected a plan whose predicted IoU (0.942) ignored detected drift; that plan would have scored 0.687 (counterfactual, not a trial).
- Issue found and **not** fixed, to keep the replay exact: the `plan(mode="calibrated")` tool's predicted IoU does not account for detected drift, so it is over-confident on drifting beams. Suggested fix: inflate its drift sigma by the forecast velocity × elapsed steps when a forecast is available.
