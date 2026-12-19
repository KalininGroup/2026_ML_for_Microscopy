# Phase 2 feature dictionary

## Notation

For case frame (t \in \{0,\ldots,4\}), let (I_t(x,y)) be the raw count image, (A_t=2\sqrt{I_t+3/8})
the Anscombe-stabilized image, (s_t) the logged stage displacement converted to pixels, and
\hat{s}_t=s_t+r_t the refined alignment shift. Similarities and differences are evaluated only on the valid
non-wrapped overlap \(\Omega_t\). A Gaussian-smoothed stabilized image is
(G_t=g_{\sigma=1}*A_t). The expected variance of (G_t-G_0) under independent stabilized Poisson noise is
(\nu=2\sum g^2). Fourier measurements use mean-subtracted, Hann-windowed, aligned mean-normalized images.

The model matrix contains exactly the following 20 case-level features. Specimen identity is an optional separate
metadata variable and is never included in the no-specimen models.

| Feature | Mathematical definition | Units | Physical interpretation | Principal limitation |
| --- | --- | --- | --- | --- |
| `stage_alignment_gain` | Median over (t>0) of (C(\hat{s}_t)-C(s_t)), where (C) is multiscale overlap NCC. | NCC fraction | Improvement obtained by correcting the stage log; large gains indicate that stage-constrained refinement resolves real specimen motion. | Also rises when a periodic lattice offers a nearby correlation peak. |
| `unlogged_shift_rms_px` | (\sqrt{\frac14\sum_{t=1}^4\lVert r_t\rVert_2^2}). | Pixels | Residual rigid motion not explained by the logged stage path. | Periodic ambiguity and real local structural changes can perturb the optimum. |
| `registration_confidence_median` | Median difference between the best objective and the best candidate at least 0.6 px away. | Objective-score fraction | Separation of the selected alignment peak from an alternative lattice peak. | Not a calibrated probability; depends on search radius and texture. |
| `registered_ncc_end` | (\mathrm{NCC}_{\Omega_4}(G_0,G_4)). | Correlation | Remaining structural similarity after stage-aware alignment. | Conflates damage, focus change, residual registration error, and field-of-view change. |
| `noise_corrected_change_end` | (\max[\mathrm{MSE}_{\Omega_4}(G_4-G_0)-\nu,0]/\mathrm{Var}_{\Omega_4}(G_0)). | Dimensionless | End-to-start structural change above the stabilized Poisson noise floor. | Gaussian smoothing and cubic interpolation alter the exact noise variance. |
| `structural_change_slope` | Linear slope of the five noise-corrected changes, divided by their mean absolute value. | Fraction per frame | Relative rate of structural divergence. | Unstable when all changes are extremely small; five points cannot define complex kinetics. |
| `structural_change_monotonicity` | Spearman correlation between frame index and noise-corrected change. | Correlation | Whether change accumulates consistently with dose/time. | Time and cumulative dose are collinear within a case. |
| `change_abruptness` | (\max_t d_t/(\sum_t d_t+\epsilon)), where (d_t) is adjacent-frame noise-corrected change. | Fraction | Separates one dominant step from distributed evolution. | Four transitions make the statistic coarse and noise-sensitive. |
| `change_localization` | Fraction of end-frame difference energy contained in pixels above the 90th percentile. | Fraction | Distinguishes spatially localized damage/defects from global optical changes. | Always at least about 0.1 and sensitive to residual misregistration. |
| `detector_hot_log` | (\log(1+\sum_{p\in H_D}\min[z_D(p),30])), with detector-fixed (z>6) for at least two consecutive frames. | Log stabilized-z sum | Strength of persistent detector-coordinate hot pixels. | Defects present for one frame are intentionally rejected. |
| `detector_hot_excess_log` | Motion-weighted difference between log detector-fixed and log specimen-aligned hot-pixel strengths. | Log-score difference | Positive values favor a detector-fixed defect; negative values favor specimen-following bright structure. | Weak stage motion reduces coordinate-frame identifiability. |
| `detector_column_log` | (\log(1+\max_{c\in C_D} z_c)), requiring two-frame same-sign persistence and row coherence (>0.55). | Log stabilized-z | Strength of a coherent detector-fixed gain column. | Strong vertical specimen features can mimic a gain column. |
| `detector_column_excess_log` | (\log(1+z_{D,\max})-\log(1+z_{S,\max})). | Log-score difference | Detector-coordinate column evidence relative to specimen-aligned evidence. | The maxima may refer to different columns; this is evidence, not localization certainty. |
| `fft_power_redistribution` | (\sum_{b\in\{L,M,H\}}|P_{4,b}-P_{0,b}|), for radial bands 0.02–0.10, 0.10–0.25, and (\ge0.25) cycles/pixel. | Power fraction | Global redistribution associated with focus, damage, or contrast-transfer change. | Band boundaries are fixed in pixel frequency, not reciprocal ångströms. |
| `fft_high_frequency_loss` | (P_{0,H}-P_{4,H}). | Power fraction | Positive values indicate loss of fine spatial-frequency content. | Defocus can either raise or lower a fixed high-frequency band. |
| `fft_anisotropy_change` | \(|a_4-a_0|\), where (a=(\lambda_1-\lambda_0)/(\lambda_1+\lambda_0)) from the Fourier second-moment tensor. | Fraction | Change in directional frequency content, consistent with astigmatism or oriented damage. | Specimen orientation and cropped field-of-view changes also affect anisotropy. |
| `fft_orientation_change_deg` | (\min_{k\in\mathbb{Z}}|\theta_4-\theta_0+180k|), reduced to 0–90°. | Degrees | Rotation of the dominant Fourier anisotropy axis. | Orientation is poorly defined when anisotropy is near zero. |
| `intensity_fractional_slope` | Linear slope of raw mean counts divided by their mean. | Fraction per frame | Absolute beam/current or mass-thickness intensity evolution retained before normalization. | Detector gain and illumination fluctuations are not separately identified. |
| `contrast_fractional_slope` | Linear slope of (\mathrm{SD}(I_t)/\mathrm{mean}(I_t)), divided by its temporal mean. | Fraction per frame | Evolution of normalized image contrast. | Sensitive to defocus, damage, field-of-view composition, and count level. |
| `damage_rate_per_1000_eA2` | Slope of noise-corrected structural change versus cumulative dose, multiplied by 1000. | Dimensionless change per 1000 e⁻ Å⁻² | Dose-normalized structural degradation rate. | Dose and specimen identity are strongly confounded in this simulated dataset. |

## Optional metadata and derived hybrid scores

`specimen` is one-hot encoded only in the explicitly labeled “with specimen” models. `kV`, `pixel_A`, dose rate,
and count metadata are retained in the audit table but are not direct model inputs; pixel size and dose are used
inside the physical calculations above. Three derived hybrid scores summarize sample, instrument, and beam
evidence as fixed algebraic combinations of the 20 features. They are used only by the hybrid logistic model and
do not replace the underlying measurements.
