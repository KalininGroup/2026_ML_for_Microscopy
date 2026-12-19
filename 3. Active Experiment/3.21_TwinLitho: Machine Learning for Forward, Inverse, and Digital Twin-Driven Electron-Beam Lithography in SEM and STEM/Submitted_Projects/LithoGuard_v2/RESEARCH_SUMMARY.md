# LithoGuard v2: calibration-first, uncertainty-aware autonomous planning for e-beam lithography digital twins

Microscopy Hackathon 3 · Challenge 3.21 (TwinLitho) · Research prototype · **Synthetic simulation only. No physical exposure or microscope data.**

## 1. Problem and starting point
Electron-beam lithography (EBL) fidelity at the 1-5 nm scale is limited by forward/back-scattering, dose gain errors and beam drift. LithoGuard v1 coupled a threshold-margin inverse dose planner (L-BFGS-B, exact adjoint) with a calibration step that fitted integer drift, gain and core width from one noisy diagnostic exposure. That raised mean IoU from 0.25 (calibrated conventional physics) to 0.90 over four shifted processes. Our audit of v1 found three limits. (i) The halo (backscatter) fraction is not estimated: on the "mismatched halo" case, v1 biases gain to 0.86 against a true 0.92, even without noise. (ii) Drift is integer-only. (iii) The risk map is a fixed, hand-set perturbation set rather than a quantity derived from the data. We also found and fixed bugs: output scripts wrote the PDF and dashboard outside the project folder, and the live Claude agent capped responses at 600 tokens. Because thinking is always on for claude-opus-5-5, the final turn of the recorded run was cut off at exactly 600 tokens.

## 2. What is new in v2
- **Proximity-aware calibration.** For fixed widths and drift, exposure is linear in gain·(1-f) and gain·f. We solve gain and halo fraction f by bounded 2×2 least squares, with a 1-D search over core width. Several diagnostics, including a new proximity coupon, can be fitted jointly.
- **Sub-pixel drift twin.** Fractional drift is modelled as bilinear interpolation of integer shifts. The twin stays linear with an exact adjoint (verified by a dot-product test and finite-difference gradients), so the v1 planner uses it unchanged.
- **Uncertainty quantification.** A model-free noise estimate (MAD of the image Laplacian) is compared with the fit residual to give a misfit ratio. A parametric-bootstrap posterior gives parameter spread. Predictive risk maps and the **expected IoU of a plan** come from this ensemble, without ground truth.
- **Autonomous experiment policy** (two diagnostics, one write). It (1) diagnoses; (2) picks the second coupon by a D-optimal Fisher-information score; (3) runs a drift-change z-test, so drifting beams are extrapolated with propagated uncertainty and static ones are fitted jointly; (4) plans nominal and ensemble-robust candidates and commits the one with the higher predicted IoU.
- **Claude agent v2.** Five tools (diagnose, forecast, plan-and-predict, trial, status) on a time-stepped drifting-beam experiment. Thinking blocks are passed back unchanged, `stop_reason` is checked, tool errors carry `is_error`, server-side refusal fallback is enabled, and there are hard caps of 12 calls and 120 k tokens.

## 3. Benchmark design (reproducible: `python run_v2_benchmark.py`, 325 s on 10 workers)
There are five predeclared scenario families, with 4 + 4×12 = 52 hidden processes and 192 held-out layouts (lines, dots, rings and bowties; seeds disjoint from training and v1 test sets).
1. The four v1 conditions, with v1's 12 layouts each.
2. In-model random processes, noise σ 0.03-0.10.
3. High noise, σ 0.15-0.30.
4. Out-of-model: sub-pixel drift is simulated by cubic-spline shifting, which differs from the twin's bilinear model, and halo width is off-prior (9.5-17.5 nm).
5. Drifting beam: velocity 0.4-1.2 px/step plus a 0.15 px random walk, with the write at t = 2.

Every method sees identical simulated observations, and ground truth is used only by the evaluator. Statistics: 95% CIs come from a cluster bootstrap over hidden processes; paired tests against v1 use the Wilcoxon signed-rank test.

## 4. Results (mean IoU; Δ = paired change versus v1 adaptive)
| Scenario family | Organizer open-loop | Calibrated physics | LithoGuard v1 | **LithoGuard v2 autonomous** | Δ [95% CI], W/L |
|---|---|---|---|---|---|
| v1 conditions (n=48) | 0.117 | 0.252 | 0.906 | **0.919** | +0.012 [-0.000, 0.036], 20/7 |
| In-model random (36) | 0.285 | 0.482 | 0.931 | **0.946** | +0.016 [0.006, 0.027], 20/4 |
| High noise (36) | 0.236 | 0.457 | 0.944 | **0.946** | +0.002 [-0.003, 0.008], 17/12 (n.s.) |
| Out-of-model (36) | 0.305 | 0.445 | 0.898 | **0.944** | +0.046 [0.025, 0.069], 32/4 |
| Drifting beam (36) | 0.265 | 0.404 | 0.635 | **0.923** | +0.288 [0.215, 0.360], 36/0 |

![Mean IoU with 95% CI](results_v2/figures/v2_scores.png)

**Where the gain comes from (ablations).** Single-diagnostic v2 calibration alone accounts for the gains in the static families (+0.016 in-model, +0.046 out-of-model). In the drifting family, simply re-diagnosing just before the write with the same two-diagnostic budget gives +0.157. Drift forecasting adds a further +0.131. The drift-change test classified all 192 cases correctly: 36/36 drifting beams were detected, with 0 false alarms in 156 static cases. **Ensemble-robust planning did not help:** "robust only" is 0.013-0.014 worse than "nominal only" in the out-of-model and drifting families. The expected-IoU selection chose the nominal plan in 149 of 192 cases, which is why the full policy matches the nominal-only ablation.

**Uncertainty quality.** The twin's predicted IoU of its own plan (made without ground truth) had a mean absolute error of 0.003-0.021 for v2, against 0.007-0.315 for v1's point-estimate twin. v1 over-predicted by 0.31 on drifting beams. The v2 risk maps are much sharper: edge-band Brier 0.0014-0.016 against 0.030-0.138, and they flag 0.6-4% of the field against 13-18%. However, they catch fewer actual errors in the high-noise (0.91 vs 0.98) and out-of-model (0.73 vs 0.95) families, so they are **over-confident under misspecification**. Calibration error is also lower with v2: mean |gain| error 0.002-0.021 against 0.016-0.039, and |core| 0.003-0.013 nm against 0.017-0.035 nm. Mean halo-fraction error is ≤ 0.018.

## 5. Limitations (measured or by design)
- This is entirely a synthetic twin. A real implementation needs a quantitative exposure proxy for the diagnostics (for example SEM contrast calibrated to dose). No physical validation is claimed.
- **We designed the drifting-beam family and the policy's constant-velocity assumption together.** The +0.288 shows what forecasting is worth *if* drift is locally linear; it is not evidence that real drift is.
- The misfit ratio stayed between 0.90 and 1.02 in every family: halo-width mismatch was absorbed by the fraction and core parameters. The discrepancy inflation therefore never triggered, and the bootstrap under-covers model error.
- When drift is truly an integer, v2 reports a 0.01-0.06 px sub-pixel error where v1 was exact. This made no measurable IoU difference.
- Cost: the autonomous policy uses two diagnostic exposures (v1 uses one) and 5-10 s of compute per layout (v1: about 0.6 s). High-noise gains are not significant.
- Reproducibility: re-running v1 on this machine changed 12/224 and 30/240 per-case L-BFGS-B IoUs (maximum aggregate change 0.0014). Physics baselines matched bit-for-bit. We attribute this to BLAS/floating-point differences; the logs are in `results_v2/v1_reproduction/`.

## 6. Claude API integration: live v2 run and AI assistance
**Live v2 run** (`results_v2/agent_v2_live_seed11.json`: claude-opus-5-5, effort medium, drifting-beam scenario seed 11, dots target of 495 px). It used 7 API calls, 18,901 input and 2,091 output tokens, and about $0.12 at list price. The run ended normally, with no truncation and no fallback model. **Verification:** replaying the 10 logged tool calls through the deterministic simulator reproduced every tool result exactly (`agent_v2_live_seed11_verification.txt`). Claude made two fiducial diagnostics and detected drift of (0.757, 0.740) px/step (z = 10.6, 10.4). It compared extrapolated and calibrated plans and wrote one trial at t = 2, with a **measured (simulated) IoU of 0.948** against a predicted 0.930. It then stopped, judging that further trials were unlikely to improve on that. It rejected the calibrated plan P2 despite its higher predicted IoU (0.942), reasoning that the prediction ignored the drift. An evaluator-side counterfactual, which is not a trial and was not visible to the agent, shows P2 would have scored 0.687. That confirms Claude's judgment and exposes a flaw in our "calibrated" tool: its predicted IoU does not account for detected drift. Every number in Claude's final report matches a tool output. For reference, on the same seed the scripted offline policy measured 0.925 and a v1-style control 0.697. Those runs drew different diagnostic observations, and **a single run is anecdotal, not a benchmark.** The preserved v1 live run (5 calls) contained an unsupported claim ("a large proximity halo") that the v1 tools could not have produced. **AI assistance:** the audit, code, benchmarks, figures, dashboard and this text were produced with Claude Code (Anthropic) under the team's direction. The team must review it and confirm eligibility and their own contributions. Upstream: TwinLitho by Kenan Elibol (MIT), commit 4c700eb.

**Scope statement:** every result here is a simulation on a reduced-order digital twin. Nothing was fabricated, exposed or measured on an instrument, and no physical validation is claimed.
