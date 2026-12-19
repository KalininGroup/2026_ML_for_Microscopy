# Phase 3A.1 — Physical audit of instrument classification failures

## Scope and conclusion

This audit examines all ten labeled development cases whose ground-truth origin is `instrument`, using the frozen
Phase 2 registration and detector diagnostics plus seven fixed sample/beam controls. It does not fit a classifier,
implement any proposed feature, access hidden test labels, or generate competition predictions.

The Phase 2 repeated-stratified out-of-fold (OOF) LDA-with-specimen model correctly identifies 3/10
instrument cases. Five are assigned to sample (case-011, case-017, case-020, case-021, case-079) and two to beam
(case-045, case-055). The failures do not have one common cause. The audit supports three
measurement gaps:

1. **Optical change points:** abrupt global radial and/or directional Fourier redistribution is not represented by an
   explicit contrast-transfer-function (CTF) or two-fold astigmatism trajectory.
2. **Trajectory shape:** the existing endpoint, slope and monotonicity summaries do not cleanly distinguish a persistent
   step, a reversible switch, coherent drift and a cumulative dose response.
3. **Soft coordinate evidence:** detector pixel/column counts are useful when strong, but near-threshold evidence should
   be compared probabilistically in detector and specimen coordinates.

The exact instrument mechanism is not provided by the labels. Accordingly, observations, physical interpretations and
mechanism hypotheses are separated below. Defocus and two-fold astigmatism are not claimed as ground truth.

## Data provenance and frozen analysis choices

- Development labels and five-frame sequences come from the pinned official checkout recorded at the Phase 2 checkpoint.
- Instrument census: `011, 017, 020, 021, 045, 048, 055, 067, 073, 079`.
- Fixed controls: sample `003, 004, 009, 031, 070`; beam `001, 051`.
- Phase 2 predictions are aggregated repeated-stratified OOF predictions for `lda_with_specimen`, not fitted-development
  predictions.
- Images are analyzed in raw counts and after the Phase 2 Anscombe transform and stage-constrained registration.
- All registered comparisons use the valid common-overlap mask; spatial frequency is reported in inverse ångström from
  the supplied pixel-size calibration.

## Diagnostic methodology

For raw counts \(I_t(x)\), Poisson variance is stabilized as

\[
A_t(x)=2\sqrt{\max(I_t(x),0)+3/8}.
\]

The logged-stage displacement supplies the registration prior. Phase-correlation refinement yields the total shift;
the residual displacement shown in the figures is the refined shift minus the logged-stage prediction. Registered
difference maps are \(D_t=A_t^{reg}-A_1^{reg}\) on the pairwise valid overlap only.

A Hann-windowed, mean-subtracted registered frame gives power

\[
P_t(q_x,q_y)=|\mathcal{F}\{w(x)[A_t^{reg}(x)-\bar A_t]\}|^2,
\]

normalized by total power. Radial profiles average \(P_t\) in physical \(|q|\) bins; directional profiles average it in
angle modulo 180 degrees. Detector persistence compares robust Poisson-corrected outlier tracks before registration
(detector coordinates) with the same analysis after specimen alignment.

These diagnostics validate candidate measurements; they are not new model inputs in this phase.

## Case-by-case audit

### case-011 — gr — Phase 2 OOF: sample

**Observation.** Frames 1-3 and 4-5 form two contrast/position regimes; the largest registered change appears at frame 4. No detector-fixed pixel or column evidence; a coherent residual displacement remains after logged-stage registration. The temporal behavior is abrupt at frame 4 and persistent through frame 5. The spatial extent is predominantly global over the valid overlap.

**Measured evidence.** Residual-shift RMS is 1.66 px; endpoint radial/directional profile distances are 0.28/0.26; high-frequency change is -1.0%. Radial and directional power change at frame 4, while high-q power is non-monotonic. 0 detector-fixed hot pixels and 0 detector columns.

**Interpretation.** The behavior is more consistent with an unlogged rigid displacement plus a global transfer-function change than with a localized specimen event.

**Hypothesis (moderate confidence).** Unlogged drift or stage-readout error; an accompanying optical step is possible but not identified.

**Why the 20 features can fail / next measurement.** Phase 2 retained residual RMS but not the direction, persistence, or change-point structure of the residual trajectory. Prioritize robust residual-velocity/step evidence combined with radial optical-step evidence.

### case-017 — sto — Phase 2 OOF: sample

**Observation.** A modest global contrast/spectral change develops across the sequence; geometric residuals remain small. One outlier persists in detector coordinates and none persists after specimen alignment. The temporal behavior is weak progressive/global component with a persistent point defect. The spatial extent is global weak change plus one localized detector-fixed pixel.

**Measured evidence.** Residual-shift RMS is 0.23 px; endpoint radial/directional profile distances are 0.09/0.05; high-frequency change is -0.4%. Small radial and directional redistribution, with no large high-q loss. 1 detector-fixed hot pixel, detector/specimen excess log evidence 2.18; no column.

**Interpretation.** The detector-coordinate comparison supplies direct instrument evidence even though the image-wide signature is subtle.

**Hypothesis (moderate for the pixel; low for the global mechanism confidence).** Persistent hot pixel with an additional weak optical or gain evolution.

**Why the 20 features can fail / next measurement.** A single modest defect can be diluted by global texture and specimen metadata when represented only by thresholded counts. Prioritize detector-versus-specimen coordinate log-likelihood ratio rather than a hard defect count.

### case-020 — si — Phase 2 OOF: sample

**Observation.** The crystalline contrast changes globally between frames 2 and 3, with a pronounced change in apparent lattice orientation/transfer. No detector-fixed defect evidence; residual registration is sizable but not a clean monotone drift trajectory. The temporal behavior is abrupt near frame 3 and persistent. The spatial extent is global across the registered field.

**Measured evidence.** Residual-shift RMS is 1.14 px; endpoint radial/directional profile distances are 0.47/0.38; high-frequency change is -0.6%. Large radial redistribution and the largest directional/orientation change among the misclassified sample-like instrument cases. 0 detector-fixed hot pixels and 0 detector columns.

**Interpretation.** A global optical transfer change explains the simultaneous real-space and Fourier redistribution without detector-fixed defects.

**Hypothesis (moderate confidence).** Defocus and/or two-fold astigmatism step; the five images do not uniquely separate them.

**Why the 20 features can fail / next measurement.** Phase 2 summarized Fourier endpoints and anisotropy range but did not encode a persistent radial or quadrupolar change point. Prioritize radial ctf-step score plus complex second angular fourier harmonic step.

### case-021 — sto — Phase 2 OOF: sample

**Observation.** Lattice contrast changes throughout the field and the residual displacement changes sign over the sequence. Candidate bright outliers are more specimen-following than detector-fixed; no detector column is selected. The temporal behavior is early abrupt spectral change followed by non-monotone evolution. The spatial extent is global periodic contrast rather than isolated damage.

**Measured evidence.** Residual-shift RMS is 0.73 px; endpoint radial/directional profile distances are 0.18/0.32; high-frequency change is +0.1%. Radial onset occurs at frame 2 and directional onset at frame 3; high-q power is nearly conserved overall. 0 detector-fixed versus 9 specimen-coordinate hot candidates; no column.

**Interpretation.** The evidence favors a global imaging/registration change over a detector defect, but the exact optical mechanism is underdetermined.

**Hypothesis (low to moderate confidence).** Optical step with periodic registration ambiguity or an unlogged displacement.

**Why the 20 features can fail / next measurement.** Periodic-lattice ambiguity and endpoint summaries obscure the onset ordering and sign-changing residual trajectory. Prioritize stage-constrained trajectory evidence with uncertainty plus radial/directional change-point timing.

### case-045 — au — Phase 2 OOF: beam

**Observation.** Gold contrast and spatial-frequency content evolve across several frames without a large rigid residual. No detector-fixed defect; many specimen-coordinate bright candidates follow atomic contrast. The temporal behavior is mostly progressive, which resembles dose response. The spatial extent is global to broadly distributed.

**Measured evidence.** Residual-shift RMS is 0.21 px; endpoint radial/directional profile distances are 0.55/0.38; high-frequency change is +6.2%. Strong radial/directional redistribution and a roughly 6% high-q increase rather than monotone high-q loss. 0 detector-fixed versus 122 specimen-coordinate hot candidates; no column.

**Interpretation.** The change is specimen-following but globally modifies transfer; progression alone is insufficient evidence for beam damage.

**Hypothesis (low to moderate confidence).** Slow defocus/astigmatism drift or another instrument transfer evolution.

**Why the 20 features can fail / next measurement.** Phase 2 temporal monotonicity can map any progressive structural trajectory to beam even when the spectral sign is inconsistent with degradation. Prioritize competing optical-drift versus monotone-dose trajectory evidence using signed band-power changes.

### case-048 — si — Phase 2 OOF: instrument

**Observation.** Frames 4-5 show a large abrupt, persistent global contrast change relative to frames 1-3. No persistent hot pixel; one strong detector-coordinate column is absent in specimen coordinates. The temporal behavior is abrupt at frame 4 and persistent. The spatial extent is global optical contrast plus a full detector column.

**Measured evidence.** Residual-shift RMS is 0.65 px; endpoint radial/directional profile distances are 0.25/0.33; high-frequency change is +1.8%. Large radial and directional steps at frame 4 with increased high-q power. 1 detector column with detector score 31.39 and specimen score 0; no persistent pixel.

**Interpretation.** Independent detector-column and global spectral evidence make the instrument origin comparatively unambiguous.

**Hypothesis (high for column; moderate for accompanying global change confidence).** Column gain artifact accompanied by a global optical or gain step.

**Why the 20 features can fail / next measurement.** This case was correctly classified; it illustrates the value of explicit detector-coordinate column evidence and abruptness. Prioritize detector-coordinate column likelihood plus global gain/ctf step decomposition.

### case-055 — bio — Phase 2 OOF: beam

**Observation.** Biological contrast changes globally near frame 3 and remains altered, with little residual rigid motion. No detector-fixed pixels or columns. The temporal behavior is abrupt persistent step that appears progressive under coarse five-frame summaries. The spatial extent is global across nearly the full valid overlap.

**Measured evidence.** Residual-shift RMS is 0.11 px; endpoint radial/directional profile distances are 0.39/0.75; high-frequency change is -1.1%. Very large directional redistribution and anisotropy change, without monotone high-q loss. 0 detector-fixed hot pixels and 0 detector columns.

**Interpretation.** The abrupt global anisotropy change is stronger evidence for an imaging-condition change than progressive structural loss.

**Hypothesis (moderate confidence).** Two-fold astigmatism and/or defocus step.

**Why the 20 features can fail / next measurement.** Endpoint and monotonicity features conflate an early persistent optical step with cumulative beam damage. Prioritize complex quadrupole change point and explicit step-versus-dose model evidence.

### case-067 — au — Phase 2 OOF: instrument

**Observation.** Gold contrast evolves as the registered residual follows a coherent path, reaching its largest displacement late in the sequence. No detector-fixed defects; remaining motion is coherent after stage correction. The temporal behavior is progressive/coherent rather than a single localized event. The spatial extent is global rigid/spectral evolution.

**Measured evidence.** Residual-shift RMS is 0.66 px; endpoint radial/directional profile distances are 0.29/0.18; high-frequency change is -5.7%. Moderate radial/directional redistribution with approximately 6% high-q loss. 0 detector-fixed hot pixels and 0 detector columns.

**Interpretation.** Directionally consistent residual motion supplies instrument evidence despite a beam-like high-q decline.

**Hypothesis (moderate confidence).** Unlogged drift, possibly with slow focus evolution.

**Why the 20 features can fail / next measurement.** This case was correctly classified, but residual RMS alone cannot distinguish coherent instrument drift from damage-biased registration. Prioritize residual velocity magnitude, robust r-squared, and sign consistency with registration-confidence weighting.

### case-073 — gr — Phase 2 OOF: instrument

**Observation.** A bright vertical line and multiple point outliers appear at fixed detector locations in frames 4-5. The dominant column and excess point persistence are substantially stronger in detector than specimen coordinates. The temporal behavior is abrupt onset at frame 4 and persistent. The spatial extent is one detector column plus sparse localized pixels; the column affects the full image height.

**Measured evidence.** Residual-shift RMS is 1.41 px; endpoint radial/directional profile distances are 0.85/0.82; high-frequency change is +30.4%. The column introduces a horizontal Fourier streak and a large high-q increase at frame 4. 124 detector-fixed versus 58 specimen candidates; 1 detector column; detector column score 838.94.

**Interpretation.** The coordinate-fixed line and points directly support detector origin; the Fourier streak is a consequence, not a specimen lattice change.

**Hypothesis (high confidence).** Detector column gain failure with hot pixels.

**Why the 20 features can fail / next measurement.** This correctly classified case is the clearest positive control for coordinate-aware detector diagnostics. Prioritize uncertainty-marginalized detector-coordinate pixel/column likelihood ratio.

### case-079 — bio — Phase 2 OOF: sample

**Observation.** Biological texture changes globally: frames 3-4 have stronger fine contrast, while frame 5 returns toward a lower-contrast state. No convincing detector-fixed persistence and only subpixel non-monotone residual motion. The temporal behavior is abrupt, non-monotone and partially reversible. The spatial extent is global rather than localized.

**Measured evidence.** Residual-shift RMS is 0.20 px; endpoint radial/directional profile distances are 0.28/0.54; high-frequency change is +7.2%. Large radial and directional changes; anisotropy collapses after frame 2 and high-q power rises rather than progressively decaying. 0 detector-fixed hot pixels/columns; isolated specimen-coordinate candidates are not detector evidence.

**Interpretation.** A reversible global transfer change is more compatible with imaging optics than irreversible specimen damage.

**Hypothesis (moderate confidence).** Defocus/astigmatism switching; exact aberration cannot be identified from these five frames alone.

**Why the 20 features can fail / next measurement.** Endpoint structural magnitude resembles sample variation, while Phase 2 lacks reversibility and optical change-point descriptors. Prioritize radial ctf and complex quadrupole trajectories with step persistence/reversal encoding.

## Cross-case physical interpretation

- **Direct detector evidence:** case 073 is the strongest positive control, with a fixed column, fixed point outliers and
  the expected Fourier streak. Case 048 has strong detector-coordinate column evidence without persistent pixels.
  Case 017 contains one modest detector-fixed pixel that a hard-count representation can underweight.
- **Optical-transfer candidates:** cases 020, 055 and 079 show global radial/directional redistribution with abrupt or
  reversible temporal structure. These patterns are compatible with defocus/astigmatism changes, but aberration
  parameters cannot be uniquely recovered from five intensity images.
- **Residual-motion candidates:** cases 011 and 067 retain coherent motion after logged-stage correction. Case 021 also
  has residual ambiguity, but its periodic lattice makes a discrete registration alias a serious confounder.
- **Beam-like instrument evolution:** cases 045 and 055 explain the two instrument-to-beam errors. Their changes extend
  over time, but signed high-q and directional behavior do not provide a simple monotone-loss signature. Explicit
  competition between step/optical-drift and dose-response trajectories is needed.

The sample and beam controls establish that large registered differences alone are not diagnostic: specimen changes
can follow the aligned specimen, and beam cases can be progressive and spatially heterogeneous. Instrument evidence
must therefore combine coordinate frame, spatial extent, Fourier symmetry and temporal form.

## Prioritized proposed measurements (not implemented)

The full definitions, expected class responses, confounders, validation experiments and cost estimates are in
`proposed_feature_dictionary.csv`. The priority order is:

1. `ctf_radial_step_score` — robust persistent radial Fourier change point.
2. `fourier_quadrupole_step` — magnitude and phase step of the second angular harmonic.
3. `unlogged_drift_velocity_evidence` — robust velocity, fit quality, step and sign consistency.
4. `robust_global_gain_step` — overlap-restricted median log-ratio and spatial MAD.
5. `detector_coordinate_log_likelihood_ratio` — soft detector-versus-specimen persistence evidence.
6. `step_vs_dose_trajectory_evidence` — direct step-model versus monotone-dose-model comparison.
7. `difference_field_participation_ratio` — multiscale spatial support of change energy.

The first three target the five sample-like instrument failures most directly. Features 4–7 should be added only if
their synthetic validation demonstrates non-redundant information.

## Required synthetic validation before implementation

1. Render fixed specimens with controlled defocus steps and independent two-fold astigmatism magnitude/azimuth sweeps;
   include crystalline and amorphous specimens, several count levels, pixel sizes and stage paths.
2. Inject subpixel constant-velocity drift, abrupt displacement and stage-readout error; quantify bias and lattice-alias
   failures relative to known motion.
3. Inject hot pixels and signed gain columns over amplitude, persistence and stage-motion grids; verify that coordinate
   likelihood remains calibrated when bright atomic columns are present.
4. Compare matched persistent-step, reversible-step, linear-dose, saturating-dose and delayed-damage trajectories using
   only five frames. Reject trajectory features whose sign is unstable under noise.
5. Inject global gain, global blur/CTF, localized defects and diffuse damage at matched difference energy to validate
   spatial participation and confounding by field-of-view changes.

## Limitations

- Only ten instrument cases and five time points per case are available; the audit is descriptive, not an estimate of
  population prevalence.
- The simulator's class label identifies origin, not the exact aberration or detector mechanism.
- Pixel calibration supports reciprocal-space axes, but calibration error and changing valid support remain confounders.
- Some periodic crystalline cases admit multiple plausible subpixel registrations.
- OOF probabilities are used only to identify Phase 2 errors; no post-hoc reclassification or performance estimate is
  reported here.
- Findings from simulated data do not establish generalization to experimental TEM.

## Reproducibility and Phase 3A.2 gate

Run from the project root with the Phase 2 environment:

```powershell
.\.venv\Scripts\python.exe -m src.phase3a1.audit_instrument_failures
.\.venv\Scripts\python.exe -m src.phase3a1.write_audit_report
.\.venv\Scripts\python.exe -m src.phase3a1.verify_audit
```

Phase 3A.1 stops at the audit and feature proposals. No proposed feature should be implemented until team review and
explicit authorization to begin Phase 3A.2.
