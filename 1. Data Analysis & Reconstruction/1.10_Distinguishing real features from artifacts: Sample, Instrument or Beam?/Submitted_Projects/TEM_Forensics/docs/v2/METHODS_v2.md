# Methods, assumptions and failure cases

## 1. What is being inferred

The target is the organizer's origin label for a series. Sample denotes changes explained by the logged specimen motion. Instrument includes stage-log discrepancies, optical changes and detector artifacts. Beam denotes simulated dose-associated changes to the specimen. The submission requires a forced class. The offline tool keeps an additional reason and optional review flags. No calibrated probability, timing truth or instrument action is implied.

The technical contribution is comparing the **same series under different explanatory assumptions**. A sharp local alignment, a lower error after freeing the stage constraint and a detector feature that repeats in fixed coordinates are different evidence. The classifier tracks these separately. The temporal models and the local contrast map make it possible to see how a wrong label could arise.

## 2. Measurement model

For each frame divide counts by their frame mean and subtract one. Convert relative stage coordinates from nm to pixels using 10 times the displacement divided by Å/pixel. Apply the positive shift in the organizer's convention, and keep an interior field with an eight-pixel margin plus the largest integer stage excursion per axis. A Gaussian with a 1.5 px standard deviation tapers the mask. Normalize it to unit mass.

A soft Fourier band from 0.012 to 0.45 cycles/pixel suppresses global offsets and the highest frequencies. For every ordered time pair i < j, use a matrix Fourier evaluation of cross-correlation on a 0.2 px grid near the log, then continuously refine the translation by optimizing the phase ramp. The grid is circular, followed by box-constrained L-BFGS-B refinement. The near search extends to ±0.70 Å per axis. The wider diagnostic extends to ±min(6 Å, 7 pixels) per axis. If the wide search gives higher loss, retain the near fit. The absolute acquisition coordinates of a repeating lattice can still be ambiguous.

The near bound is a heuristic based on the organizer's approximate 0.02 nm stage uncertainty. No Gaussian confidence coverage is assumed. For mean-normalized, independent Poisson counts the expected mean noise power of a band-passed difference is approximately

$$
\eta_{ij}=\langle |H|^2\rangle (1/\bar I_i+1/\bar I_j).
$$

For aligned and filtered frames u and v, and the interior weight w, we use

$$
D_{ij}=\frac{\langle(u-v)^2\rangle_w-\eta_{ij}}
{\max(\langle u^2+v^2\rangle_w-\eta_{ij},0.05\eta_{ij})}.
$$

Small negative values are retained. D is a dimensionless normalized discrepancy. It is neither a probability nor the fraction of damaged atoms. Interpolation, heterogeneous counting variance, boundary effects, detector correlations and fitting a peak in noise all limit the approximation. The heat map displays 100 times D, with its color saturated at 30%. Decision calculations clip D to [−0.1, 1.5]. The evidence JSON preserves unrounded losses for stage-only, local and wide alignment.

## 3. Comparing time courses

For each possible split k, compute the median loss of pairs crossing k minus the median within the two segments pooled. The largest difference is the step gap. Separately fit a constant plus a nonnegative slope against each candidate feature by least squares across all pairs.

- A single step uses an indicator for straddling a transition. Choose the split with the lowest RMSE.
- Gradual evolution uses frame lag or squared lag. Keep the lower RMSE of those two. With constant two-second intervals and fixed dose rate, lag is proportional to additional exposure.
- The median-gap split supplies the instrument candidate time. It can differ from the least-squares split. A gradual case receives frame two as the first comparison available. Timing is a candidate for review.

A gradual fit can beat a step because slow change persists across several intervals. Dependence between pairs and the short series preclude interpreting these RMSE comparisons as a significance test. Changes driven by time, contamination or charging may mimic dose. The kit excludes charging, growing contamination and stray fields. Its dose clock follows a session rather than a local area.

## 4. Decision rules and assumptions

All cutoffs below are engineering choices informed by development. They should be recalibrated for different instruments and acquisition settings. Source of truth for exact inequalities, fallbacks and tie handling is `engine.py`.

| Check | Evidence and action |
|---|---|
| Extreme pixels | At least three pixels more than eight frame standard deviations above the mean, accompanied by a column deviation over 28% relative to a five-column median, or at least seven extreme pixels. Flag the first qualifying frame. Repetition at the same coordinates is reported and single-frame spikes invite review. |
| Unlogged motion | Count pairs where the wider solution moves over 0.95 Å and reduces D by more than 0.13. At least two restored pairs below 0.18, or at least three improved pairs covering half the comparisons, support instrument motion. |
| Smooth evolution | At least four frames, gradual RMSE below 0.65 times step RMSE, lag-related rise over 0.045 and median adjacent loss over 0.015. This evidence competes before step detection for the two contested materials. |
| Instrument step | A median gap above 0.22 with within-segment median below 0.18, or a gap above 0.55. A gap above 0.22 with substantial wide-search relief on at least three and 75% of crossing pairs can also qualify. |
| Transfer change | Estimate shot-corrected power between 0.10–0.20 and 0.40–0.50 cycles/pixel with a floor of 1% of the noise level. The higher band is the level. Its log ratio to the lower band is the tilt. For graphene or apoferritin, a high-band fall above two natural-log units can indicate a collapse. |
| Apoferritin controls | Compare log-level and tilt increments both to zero and to the median increments of development sample-only apoferritin sequences. An increment must be anomalous under both references. The detector uses the maximum of absolute level change divided by 0.50 and absolute tilt change divided by 0.25, after subtracting each respective reference. The smaller of the two maxima must exceed one. |
| Residual evolution | The apoferritin fallback requires first-pair loss over 0.006 and dose rate above the geometric midpoint between the highest development non-beam and lowest beam rates for that material. The corresponding graphene rule requires median adjacent loss over 0.017 and a rise over 0.024. Rise compares median long-lag loss to median adjacent loss. |
| Material support | The published kit lists UiO-66 only for beam and excludes beam for Au, Si and SrTiO₃. These are contest-specific supports. A UiO-66 decision is marked as prior-driven. The all-material diagnostic removes those restrictions. |
| Otherwise | Report sample and expose unstable or poorly matching outcomes. A sample classification cannot rule out localized change. |

The detector check is evaluated before movement, smooth evolution, a step, spectral collapse, the apoferritin spectral test and residual evolution, in that order. The UiO-66 restriction overrides all. Candidate frame numbers start at one. Neither frame IDs nor file order enter inference. The code never adjusts predictions to achieve class balance.

### What is learned, selected and evaluated

A labeled sample reference profile and one dose boundary are fitted on development apoferritin. There are only two nominal sample controls. Each development case is omitted from both calibration estimates for its own prediction. Five frames are available for each separate calibration case. Prefix decisions see only the matching prefix in the case being classified. The model is rerun from scratch for frames 1–2, 1–3, 1–4 and 1–5. The rules and search ranges were selected after looking at development data and diagnostics, including unlabeled inputs. Leave-one-out calibration does not remove that selection bias.

We used two deliberately different comparators. The public reference is executed from the pinned kit. A metadata heuristic predicts beam for UiO-66, graphene above 100 kV, and apoferritin above the training dose boundary. It assigns sample otherwise and cannot call instrument. It demonstrates a shortcut available in this design. Voltage is not a full-classifier feature. Turning off the exposure-rate gate alone left all 30 development decisions unchanged. There is no demonstrated independent benefit from that particular threshold in this set.

The score is the mean of two three-class macro-F1 scores multiplied by 100. One uses all cases in a split and the other uses only graphene and apoferritin. The public scoring function filters for test rows. The evaluation temporarily marks a separate copy of development truth as scoreable, checks both implementations and never changes the organizer's files. No test truth was available.

### How to interpret a flag

`diagnoses.csv` identifies label changes under selected threshold, material and dose perturbations, weak pair consistency, ambiguity in a motion diagnosis, low signal, a single-frame spike, the UiO-66 prior and a revision after the fourth frame. The 0.8 and 1.2 multipliers change selected evidence cutoffs only. They are sensitivity probes. The other ablations are displayed even if they do not trigger a flag. A case may be wrong without any flag. The local diagnostic is separate from the 27 test flags.

## 5. What broke during testing

The first version treated departures from the apoferritin profile as instrument changes even if contrast stayed constant. It also mistook smooth contrast replacement for a step. Version 1 is retained in `docs/v1/`. On the first set of artificial controls, it recovered 57/78 fixed series and 0/42 gradual proxies. After adding the stationary alternative, the competing lag fits and the spectral collapse check, the second version recovered 78/78 and 42/42 on these same cases. Those numbers are debugging results. The 60 released class predictions were unchanged by that revision.

The first suite in `validate.py` includes 450 perturbations on 30 development series and 354 interventions on first-frame textures. We retained the source identity and repetition in the CSV. Thinning counts probes detection efficiency without changing exposure history. Adding 0.02 nm Gaussian noise per axis to stage logs is a different perturbation. The interventions use new translations, Poisson resampling, hot pixels, a column gain shift, drift, blur and progressive texture replacement. These do not represent independent experimental replicates.

We froze the second classifier before the procedural benchmark in `challenge_checks.py`. Its SHA-256 is recorded in `outputs/phantoms.json`. Every synthetic field has five versions. Random lattice-like and nonperiodic textures are given the approximate geometry of the two contested materials. These are synthetic fields with known operations. They are not actual graphene or protein specimens. The comparison sums correct intervention labels, which is a different statistic from the contest score.

| Condition | Generated change | Interpretation |
|---|---|---|
| Stationary | Logged field translation and shot noise | False alarms under unchanged local structure |
| Motion | Extra drift of 0.55–2.2 Å per interval | Stage discrepancy |
| Blur | One anisotropic Gaussian blur transition | A transfer change proxy without a full TEM contrast transfer function |
| Progressive loss | Increasing random spatial attenuation | Distributed change proxy |
| Local fade | One Gaussian envelope of attenuation, radius 15–30 px | Local change proxy |

True beam effects may look different from either attenuation model. The poor local-fade and blur results show why simulated accuracy on one instrument should not be transferred directly.

## 6. A spatial warning developed after the classifier was frozen

The whole-image method correctly identified 7/48 local fades. We developed `local_check.py` after that result. This diagnostic never changes a class label. It measures local standard deviation with a 7 px Gaussian kernel, subtracts the approximate Poisson contribution in variance units, and scales each frame to the median local contrast of supported pixels. The edge mask depends on the measured translations and kernel support.

Select the area with the largest contrast drop sustained through the final two frames. Mark it for inspection if both contrasts fell by at least 30% from the first frame and no one-frame recovery exceeded 0.15 in relative units. The viewer's ring has a radius of one kernel standard deviation. Coordinates refer to the registered first frame, with a zero-based origin at the upper left.

We rechecked the original controls and then generated 64 additional texture triplets in `local_validation.py`, each with a fixed, uniformly attenuated and localized version. Localized examples used Gaussian radii 10–24 px, a linear ramp to 85% central attenuation, a changed noise protocol and new texture seeds. All 64 alerts were within one imposed radius. No control alert occurred in the other 128 movies. These simplified, related perturbations do not prove sensitivity to subtler or irregular damage. Searching many pixels can also produce chance extremes. This is a localization warning with no calibrated false-alarm probability. It flagged four challenge cases, including the known detector artifact 073.

## 7. Scientific grounding and scope of novelty

- [Guizar-Sicairos, Thurman and Fienup, Optics Letters 33, 156–158 (2008)](https://doi.org/10.1364/OL.33.000156) describe subpixel Fourier registration. Here a localized matrix transform initializes a bounded continuous optimizer.
- [Meyer et al., Physical Review Letters 108, 196102 (2012)](https://pubmed.ncbi.nlm.nih.gov/23003063/) measured electron-induced displacement in single-layer graphene as a function of energy and applied dose. That motivates inspecting dose-dependent changes. It does not supply these decision thresholds.
- [Grant and Grigorieff, eLife 4, e06980 (2015)](https://doi.org/10.7554/eLife.06980) examined exposure-dependent information loss in cryo-EM. Their work motivates a frequency-dependent diagnostic. The apoferritin spectral reference here comes entirely from the kit.
- [Organizer's method and limitations](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/8cc3755640e0c2b881a4c56113390a2a989ed2cc/challenges/05-sample-instrument-beam) define the class supports, scoring, frame geometry, noise and omitted processes. The baseline is credited to Roberto dos Reis.

Novelty is claimed at the workflow level. Combining bounded motion alternatives, a full pairwise temporal comparison, evidence removal, source-specific controls and a separate spatial check gives an operator several ways to challenge a single answer. We make no priority claim for registration, change-point detection, Fourier band analysis or exposure-dependent degradation.
