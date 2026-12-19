# Lab notebook (public, curated)

Challenge 1.10 "Sample, instrument or beam?" (MicHackathon 3). This is the curated record for the jury: decisions, pre-registration, results and dead ends. Every number comes from a command listed here.

## 1. Harness
- Official metric reproduced: `python eval/score_dev.py --baseline` → public baseline on dev: all 50.0, contested 52.4, **final 51.2**. Stratified bootstrap 95% CI of the final: [30.3, 70.3]. With 30 dev cases one case moves the score by 3-7 points.

## 2. What the simulator taught us (checked with TEM-view itself)
- Frames are 2×2-binned 224-px TEM-view renders at the default field of view per specimen.
- Crystals moved by integer pixels translate exactly; sub-pixel moves of the aliased lattice images cannot be undone by any interpolation (χ²/px 3-160 on dev crystal `sample` cases). The Poisson null test must therefore be calibrated per specimen on synthetic sample-only series.
- Every bio series in the challenge (dev and test, all classes) changes at step 1→2 (high-k power ×2-10, then flat; the change follows the specimen). We exclude that step from bio step statistics (declared nuisance; a real change at exactly that step in bio is invisible to us).
- A simple per-frame statistic, unrelated to the microscopy, separates one instrument subtype on dev: a data-generation artifact (a possible label leak). We keep it **out** of all models (ablation only) and share the details only privately with the organizers (issue 2).
- The stage-log residuals on dev (0.025-0.033 nm per axis for amorphous specimens) match a 0.02 nm error on every absolute reading with the log relative to frame 0.

## 3. Digital-twin training data
`sim/generate.py`: 7000 labelled series (v1: 3000 at TEM-view default thickness/defocus; v2: 4000 with thickness and defocus randomised to match dev frame contrast). Graphene kV is 80 or 200 for every class; metadata ranges are the dev ranges widened; instrument subtypes: focus step, astigmatism step, unlogged drift, detector defect (our own model); beam: beam on between frames.

## 4. Results on dev
Dev has 30 labelled cases (10 per class). Synthetic-trained models never see dev, so for them dev is an external test. **One dev case moves the final score by 3-7 points; every CI below is wide.** All numbers: `python eval/scoreboard.py` (→ `results/scoreboard_dev.csv`), figure `figures/scoreboard_dev.png`.

| Model | all | contested | final [95% CI] |
|---|---|---|---|
| Public baseline (kit) | 50.0 | 52.4 | 51.2 [30, 70] |
| Synthetic-trained gradient boosting, 20 features | 64.0 | 63.9 | 63.9 [42, 81] |
| Synthetic-trained logistic, 20 features | 79.9 | 77.5 | 78.7 [58, 94] |
| Dev-only logistic, repeated CV 5×20 | 80.4 | 63.1 | 71.8 [58, 86] (repeat range) |
| Rules, null test first, q = 0.99 (**before the dose principle**) | 73.5 | 65.8 | **69.6** [49, 86] |
| **Rules, physics first, q = 0.99 (submitted)** | 86.5 | 91.5 | **89.0** [72, 98] |
| Claude agent, prompt v0 (blind), Sonnet 5.5 | 72.6 | 71.9 | 72.2 [52, 88] |
| Claude agent, prompt v1 (+ dose principle), Sonnet 5.5, 3 runs identical | 82.2 | 91.5 | 86.9 [69, 97] |
| Claude agent, prompt v1, Opus 5.5, 3 runs identical | 78.0 | 91.5 | 84.8 [66, 95] |
| Hybrid rules + Opus agent (pre-registered v2) | 78.0 | 91.5 | 84.8 [66, 95] |

**How to read the 89.0.** The physics-first rules and the agent prompt v1 add one declared principle (a beam-sensitive specimen that received at least half its critical dose, or graphene above the knock-on threshold, is called `beam` unless an instrument signature is found). It was added **after seeing the dev errors** of the null-test-first rules (pre-registration v1 amendment). So 89.0 is optimistic; the same rules without the principle score **69.6** (78.9 when calibrated on v1 synthetic only). The principle itself comes from the literature (cryo-EM critical dose ~15-20 e⁻/Å², graphene knock-on threshold ~86 kV; see `docs/literature.md`), not from fitting; its thresholds are not tuned on dev.

Remaining dev errors of the submitted rules: three crystal `sample` cases called instrument (au case-009, sto case-070/077: sub-pixel registration of aliased lattices leaves a χ² floor that varies more than our synthetic calibration) and one unlogged drift on graphene called sample (case-011; 3.4 px ≈ 3σ of the stage readout error at 0.27 Å/px).

## 5. Claude agent (`agent/`)
- Manual tool-use loop on the Messages API, adaptive thinking, effort medium, prompt caching, a strict `submit_verdict` tool (label, confidence, onset frame, artifact kind, rationale), server-side refusal fallback. Tools wrap the same features as the rules: get_metadata, register_to_stage, null_test, frame_of_reference_test, spectral_summary, temporal_model, physics_prior, literature, look (PNG panel for vision). Reference numbers given to the agent are per-specimen quantiles of synthetic sample-only series (`agent/reference_stats.json`); no dev labels, no few-shot examples. Full JSON traces per case in `results/agent_traces/`.
- Ablations (Sonnet v1, 1 run each, dev final): full 86.9; no `look` 86.9; no literature 84.8; **no physics priors 70.3**. The agent almost never asks to look at the images; the priors carry the beam class.
- Agreement with the rules on dev 25/30. Agent right where rules wrong: case-011 (drift), case-077 (sto). Rules right where agent wrong: case-004, case-014, case-076.
- Cost: Sonnet $0.25-0.61 per 30 dev cases; Opus $0.67-1.37 per 30 dev cases; Opus on the 60 test cases ×3: $5.63. Opus is not better than Sonnet here (one case worse, within noise).
- On test, the Opus majority agrees with the submitted rules on 56/60 cases (`submission/alt_predictions_agent_opus.csv`; not the submission).
- **Verdict: the agent does not beat the rules on dev (86.9 vs 89.0, CIs overlapping almost entirely).** Its value is an explanation in words per case and a second opinion that disagrees on 5/30 cases.
- `agent/literature_cache.json` is seeded from `docs/literature.md`; the Valency refresh is pending.

## 6. Hybrid rules + agent (pre-registered, negative)
Rule committed and pushed (027ce57) before evaluation: if the rules' margin (minimum |log ratio| of any statistic to its threshold) is below log 1.5, use the Opus majority of 3. On dev it defers 24/30 cases and scores 84.8 (= agent alone) vs 89.0 for the rules; τ = log 1.25 → 83.1, log 2 → 84.8. The margin does not separate the rules' errors from their correct calls. Under the selection rule the rules stay the candidate. A useful deferral signal would need calibration on synthetic; not pursued to avoid tuning on dev.

## 7. Honest "not sure": conformal prediction sets
Split-conformal on synthetic (train ½ / calibrate ¼ / held-out ¼) with the synthetic-trained logistic (`python eval/conformal.py` → `results/conformal.json`). At α = 0.1: synthetic held-out coverage 0.895 (mean set size 1.22); **dev coverage 0.900, set size 1.27, 27% of cases "not sure" (more than one label), accuracy 0.86 when the set is a single label.** α = 0.05: dev 0.933 / 1.50 / 43%. α = 0.2: dev 0.767 / 1.00. Coverage transfers from synthetic to dev within the ±0.06 resolution of 30 cases.

## 8. How many frames does a decision need?
Features re-extracted on the first n frames, rules recalibrated per n on synthetic (`python eval/frames_needed.py` → `results/frames_needed.csv`, `figures/frames_needed.png`).

| frames (dose saved) | rules physics-first, dev | logistic, dev | rules physics-first, synthetic | logistic, synthetic |
|---|---|---|---|---|
| 2 (75%) | 63.9 [54, 73] | 52.1 | 45.2 | 46.9 |
| 3 (50%) | 58.2 [44, 70] | 43.0 | 52.8 | 53.2 |
| 4 (25%) | 67.3 [49, 84] | 72.0 | 60.1 | 64.6 |
| 5 (0%) | 89.0 [73, 98] | 78.7 | 67.2 | 71.8 |

**There is no early decision to be had on this data, except where the physics prior decides.** Instrument and beam events start at a random step; with n frames a later change does not exist yet (instrument accuracy on synthetic 0.24 at 2 frames, 0.80 at 5). Two frames already settle the dose-critical cases (beam accuracy 1.00 on dev at n = 2), because the prior uses the planned dose. Caveat: the prior uses the planned 5-frame dose, as a microscope that knows its exposure plan would. A sequential test (SPRT) cannot beat the arrival time of the event, so we did not build it.

## 9. Dead ends (time-boxed)
- Overlap-restricted spectra to remove crystal false alarms: no gain on dev.
- Gradient boosting on synthetic: overfits the simulator (63.9 on dev vs 78.7 for logistic on the same features).
- Hybrid deferral on the raw rules margin (section 6).
- The per-frame data-generation statistic (section 2) separates one instrument subtype on dev, but it is not physics; kept out of every model (ablation only).

## 10. Feature ablations (synthetic-trained models, dev final)
`python eval/evaluate.py --sim results/raw/feat_v1.csv --sim results/raw/feat_v2.csv --out results/eval_v1v2.json`

| features | logistic | gradient boosting |
|---|---|---|
| all 20 | 78.7 | 63.9 |
| without dose priors (knock-on p, radiolysis q, dose rate) | 78.7 | 63.9 |
| without detector test | 78.0 | 70.1 |
| without spectral features | 58.6 | 71.7 |
| without registration / χ² | 68.0 | 54.3 |

Removing the dose priors changes nothing: the synthetic-trained models give them no weight, because our generator turns the beam on at any dose, so on synthetic data dose does not predict damage. The dose physics enters only through the rules and the agent prompt (declared). Registration/χ² and spectral features carry the image evidence for the logistic. Gradient boosting moves by ±8 points between ablations: it is unstable on the domain gap, so we draw no conclusion from it.

## 11. Generator v3: dose-dependent damage (additional analysis; submission unchanged)
`sim/generate.py --version v3`: the beam is on in every class. A series is labelled `beam` when TEM-view's own damage (damaged vs fresh specimen at the same position and optics, at the case's counts) reaches visibility ≥ 0.25. That threshold was fixed a priori as a 5σ whole-image χ² excess (vis² ≥ 5·√(2/112²)). An intended-instrument series with visible damage is dropped (mixed cause). 3540 series (seed 400000). `python eval/v3_eval.py` → `results/v3_eval.json`.
- The classifier learns dose: |standardised weight| of radiolysis q 2.45 and knock-on p 1.36 on v3, against 0.05 / 0.05 on v1+v2.
- The boundary it learns is wrong for the labels. In v3, the fraction of apoferritin series labelled beam is 0.15 at 0.2-0.4 e⁻/Å²/s, 0.64 at 0.4-0.6, 0.93 at 0.6-0.9 and 1.0 above. The dev labels are non-beam at ≤ 0.9 and beam at ≥ 1.5. So the v3 logistic calls cases 031, 085 and 055 beam, and scores 71.7 without the principle and 90.7 with it. **The labels follow the critical-dose convention (dose ≥ Dc/2 = 1.25 e⁻/Å²/s at 300 kV, cold), not statistical detectability** (`figures/dose_boundary.png`).
- Rules calibrated on v3: 72.9 null-first and 92.4 physics-first. The latter fixes the two sto false alarms: with the beam on, the simulated crystal series vary more between frames, so the thresholds rise. We did not identify the cause within the time box. This is post-hoc and not submitted.

## 12. Robustness of the submitted rules to the physics constants
`python eval/sensitivity.py` → `results/sensitivity.csv` (thresholds unchanged; prior features recomputed on dev).

| Dc factor \ knock-on threshold | 78 kV | 82-94 kV |
|---|---|---|
| 0.5-0.6 | 70.5 | 83.4 |
| **0.75-1.0** (literature 15-20 e⁻/Å²) | 78.0 | **89.0** |
| 1.25 | 73.4 | 84.5 |
| 1.5-2.0 | 69.0 | 79.9 |

The 89.0 holds over the whole literature range of each constant. It drops by 5-9 points when Dc moves 25-50% outside that range, and by 11 points when the knock-on threshold falls to 78 kV (graphene at 80 kV would then be called beam). The critical dose (5 e⁻/Å² × cryo factor 4) comes from TEM-view's public `physics.js` and the literature, not from dev. We did, however, know the dev boundary (entry 0) when we wrote the principle.

## 13. P4b: Claude agent with digital-twin experiments (negative)
`agent/simulate_tool.py` simulates the series under a hypothesis (sample, focus step, astigmatism step, unlogged drift, beam damage) in TEM-view, using the case's metadata and logged stage moves. Thickness is matched to the real frame contrast, and every call uses fresh seeds (no seed search). The tool runs the same feature extraction and returns per-step real-vs-simulated statistics with a mismatch score. Prompt `agent/prompts/v2sim.txt`, budget 4 simulations per case. Dev, Sonnet 5.5, 3 runs: **84.8 / 86.9 / 88.8** (agent without the simulator: 86.9; rules: 89.0); $0.46-0.82 per 30 cases.
`python eval/sim_agent_diag.py`: in the 43 case-runs where two classes were simulated, the lowest-mismatch hypothesis is right in 49% (agent verdict on the same cases: 72%). True samples are matched best by an instrument hypothesis in 12 of 19. The twin misses real-series differences (the apoferritin step, crystal aliasing, unknown optics), so adding a change always fits better. A useful version needs a calibrated likelihood: the mismatch distribution under each hypothesis, from ~10× more simulations.

## 14. P3b: teacher-student on v3 (positive, with caveats)
Teacher: logistic on the 20 features, trained on v3. Pool: 3537 new v3 series (seed 600000), soft-labelled by the teacher (accuracy on pool truth 0.874). Student: a 3-layer CNN on 5×56×56 registered stacks (4 Poisson z-maps of consecutive registered differences + frame-0 contrast), plus 7 prior scalars, trained with KL loss for 25 epochs. The ensemble of seeds 0-2 is the pre-specified result. Deterministic GPU training: the first run was not deterministic, and we fixed it. No test series was used. `python eval/teacher_student.py --teacher-sets v3 --pool v3pool --epochs 25 --extra-seeds 7`.

| model | dev final |
|---|---|
| teacher | 71.7 [52, 90] |
| **student (soft labels), 3-seed ensemble** | **82.1 [62, 98]** |
| student single seeds 0-9 | median 81.9, range 67.5-87.8; 9/10 above the teacher |
| control student (true simulated labels), ensemble | 66.7 [43, 85] |
| student + dose principle (post-hoc) | 98.3 [95, 100] |

The student is right on all 6 dev crystal `sample` cases, where the rules miss 3. Its errors are the 3 apoferritin dose-boundary cases (section 11) and sto case-017. The 98.3 is post-hoc (one of ~40 configurations seen on dev) and is not a candidate.

## 15. Is the agent's confidence an honest "not sure"?
`python eval/agent_confidence.py` → `results/agent_confidence.csv`. AUROC of the stated confidence for correctness is 0.65-0.84 across 13 dev runs. With confidence ≥ 0.8 (11-20 of 30 cases), accuracy is 0.75-1.00 (0.88-0.94 for prompt v1); below 0.8 it is 0.56-0.83. Mean confidence (0.71-0.78) is slightly below accuracy (0.70-0.87), so the agent is mildly under-confident.

## 16. Self-review as a demanding judge: the three biggest weaknesses
**1. The headline number is selected on the same 30 cases it is reported on.** We added the dose principle after seeing dev errors, and over the project ~70 configurations were scored on dev: 6 rule variants, 12 classifier ablations, 2 dev-CV models, 13 agent runs in 7 configurations, 3 hybrid thresholds, 28 v3 configurations and 8 teacher-student variants. The best post-hoc number (98.3) is certainly optimistic, and so, less obviously, is 89.0.
*What we did about it:* (a) the blind figure (69.6) is quoted next to 89.0 everywhere; (b) the pre-registration was committed before each evaluation and the selection is closed; (c) the dose principle is independently supported by the v3 experiment, which shows a simulator-detectability rule gets the boundary wrong and the literature convention gets it right; (d) the 89.0 is flat across the literature range of both constants (section 12), so it is not a tuned optimum; (e) the submission reproduces bit-exactly from the raw data with the current code (features re-extracted, max difference 0.0; predictions identical on all 90 cases). *What we cannot fix:* only new labelled data, or the hidden test, can measure the optimism.

**2. The submitted rules have a known blind spot: crystal `sample` series with sub-pixel moves** (3 of their 4 dev errors), and the deliverable had no per-case uncertainty.
*What we did:* a per-case `not_sure` flag, pre-registered before evaluation (pre-registration v3: conformal set at α = 0.1 not equal to the rules' label, or the Opus agent disagrees; `python scripts/flag_uncertain.py`). On dev it flags 12/30 cases and catches 2 of the 4 rule errors. Accuracy is 0.83 on flagged cases against 0.89 on the rest: **only weakly informative, and we report it as such.** It is shipped as `not_sure` / `flags` columns in `submission/predictions_explained.csv` (22/60 test cases flagged); the labels are unchanged. The distilled CNN fixes the crystal cases (6/6), but it was not pre-registered, so it is not submitted.

**3. The Claude agent does not add accuracy** (86.9 vs 89.0), and the digital-twin version (P4b) did not help either.
*What we did:* measured what the agent does add. Its confidence separates right from wrong answers (AUROC 0.65-0.84; 0.88-0.94 accuracy at confidence ≥ 0.8 with prompt v1), and every case gets a rationale with a trace. We also diagnosed why P4b fails (the twin's per-step statistics are not a calibrated likelihood: the lowest-mismatch hypothesis is right only 49% of the time) and what would fix it. *Still open:* the literature cache for the agent is seeded from our review but has not been refreshed with Valency (no connector in these sessions).

Also fixed in this review: unit tests for registration and the null test (`tests/`, 8 pass), a README code-fence error, and the GPU non-determinism of the student (seeds now reproduce exactly).

## 17. Corrections after an outside review (17 Dec 2026; predictions unchanged)
The entries above are kept as written. These statements are corrected:
1. **"The beam class is set by the dose, not by anything visible" is withdrawn.** Section 11 shows the opposite for apoferritin: simulated damage is detectable at 5σ in every series above ~0.9 e⁻/Å²/s, and the labelled beam cases lie at 1.5 and above. What we can say is that specimen, voltage and dose alone identify all 10 labelled beam cases with no false alarm, and that our image statistics do not recover the damage reliably.
2. **"The labels follow the literature convention" is not proven.** No public apoferritin case lies between 0.91 and 1.505 e⁻/Å²/s, and graphene occurs only at 80 or 200 kV. Any threshold in the gap gives the same labels. The flat sensitivity (section 12) has the same cause and is not evidence of robustness; point 1(c) and 1(d) of section 16 should be read with this in mind.
3. **"No dose prior" was wrong for three rows of the results table.** The student CNN receives the dose rate and the radiolysis prior among its 7 scalars; the logistic receives them too (78.7 with or without them); the null-test-first rules use the damaging-dose flag after the null test.
4. **Agent vs rules:** "does not beat" is replaced by "indistinguishable" (they differ on 5 of 30 cases, 2 vs 3).
5. **Student vs teacher:** three cases gained, one lost. Promising, not proven.
6. **Slide 4 said 14,000 series for the thresholds.** The submitted rules use v1+v2, 7000 series.

`python eval/metadata_only.py` → `results/metadata_only.json` (post hoc, not a candidate): metadata-only rule 55.6 [50, 59]; correct on the 20 sample/instrument cases: submitted rules 16, student 16, Sonnet agent 15, Opus agent 14, v3 teacher 14. The `--with-baseline` option adds the kit baseline combined with the metadata rule (`python eval/metadata_only.py --with-baseline`): kit baseline alone 51.2 [30, 70], 9/20 sample/instrument; kit baseline + metadata beam rule 62.4 [47, 78], 10/20. So with the same dose rule, our image measurements add about 27 points over the public baseline's image tests (89.0 vs 62.4), all of it on sample vs instrument (16/20 vs 10/20). In `figures/dose_boundary.png` only the title was changed; the plotted data are the same.

## 18. Video material, and one more correction (17 Dec 2026; predictions unchanged)
The narration called the forty-fold jump in the graphene panel of `figures/chi2_per_step.png` a focus step. It is a **detector defect** (dev case-073: from frame 3 on, detector column 95 is far off and some pixels are saturated; the rules and the agent both name it correctly). Narration and figure now say so. The final video material is `docs/slides.md` and `docs/narration.md`, read by a synthetic voice. It uses a shorter scoreboard (`figures/scoreboard_video.png`, same numbers).
