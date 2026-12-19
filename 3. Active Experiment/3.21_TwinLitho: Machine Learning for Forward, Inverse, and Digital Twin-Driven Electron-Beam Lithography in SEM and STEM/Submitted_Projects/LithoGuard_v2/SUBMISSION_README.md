# Submission details (v2)
Project: LithoGuard v2. Calibration-first, uncertainty-aware autonomous inverse electron-beam lithography.
Challenge: 3.21 TwinLitho.
Summary: LithoGuard estimates drift (including sub-pixel drift), gain, core blur and backscatter fraction from simulated noisy diagnostic exposures, with bootstrap uncertainty. It decides autonomously whether the beam is drifting, forecasts drift to write time, and predicts the quality of each candidate dose plan before committing. Across 192 held-out layouts in five predeclared synthetic scenario families, it matched or exceeded LithoGuard v1 in every family. The improvement was +0.046 IoU in out-of-model conditions and +0.288 on drifting beams (0.635 to 0.923, 36/36 wins), and was not significant under high noise. No physical fabrication or real microscope data were used.

Materials: LithoGuard_v2_Research_Summary.pdf, DEMO_SCRIPT_v2.txt, LithoGuard_Explorer_v2.html, this repository. AI assistance (Claude Code) was used for the audit, implementation, benchmarking and writing. The team must review the work, state its own contributions and confirm eligibility.

## v2 judges' questions
- Does any estimator or policy see ground truth? No. They access the truth only through `acquire(t, coupon)`, which returns noisy simulated exposure (enforced by a test). Truth is used only to score.
- Is the drifting-beam gain realistic? It holds if drift is locally linear over the diagnostic-to-write window. We designed that family and the policy's assumption together, so it is not evidence about real drift.
- Is the uncertainty calibrated? Predicted IoU error is small (MAE ≤ 0.021). Pixel risk maps are sharp but over-confident under model misspecification; see the summary, section 4.
- Did Claude produce the v2 results? The 192-layout benchmark comes from the deterministic policy, not from Claude. Separately, one live Claude (claude-opus-5-5) experiment on drifting-beam seed 11 measured a simulated IoU of 0.948 in one trial for about $0.12. Its transcript was verified by exact replay. It is a single run and is not used as benchmark evidence.

---
# Submission details
Project: LithoGuard — Adaptive inverse electron-beam lithography
Challenge: 3.21 TwinLitho
Summary: A calibrated digital-twin feedback loop estimates drift, gain and scattering width from a separate noisy diagnostic exposure, optimizes dose with a threshold-aware physics objective, and highlights sensitivity through scenario disagreement. Across four simulated conditions, average IoU was 0.904 on 12 repeated evaluation geometries per condition, compared with 0.251 for calibrated conventional physics and 0.237 for the open-loop robust planner. No physical fabrication or real microscope data were used.

The code and benchmark results are open and reproducible. The original TwinLitho simulator is distributed with its MIT license. The implementation and materials were developed with AI assistance; reviewers should confirm participant contributions and eligibility.

Official submission materials: two-page research summary, 112-second captioned demo, source-code repository or shared drive and participant details. Confirm the team's names and submission procedure before publishing.

## Judges' questions
- Is this machine learning? The calibration is data-driven parameter estimation and the inverse planner is physics-informed optimization, not a neural network.
- Does the estimator see ground truth? No. Ground truth is stored for evaluator-side scoring; the estimator takes a prior, diagnostic dose, and noisy exposure image.
- Why is improvement so large? The original shifted test has a strong spatial mismatch. Calibration corrects this mismatch, and the margin loss avoids threshold-related errors. Calibrated physics is included to isolate the improvement.
- Is this physically validated? No. A real quantitative exposure proxy, fractional drift and calibration of halo changes are needed.
- Why is the risk map not a probability? It shows the fraction of five prescribed scenarios predicting exposed material; they are not statistically calibrated samples.
- Can it be reproduced? Run the included checks and benchmark scripts. Full CSV results and parameter estimates are included.
