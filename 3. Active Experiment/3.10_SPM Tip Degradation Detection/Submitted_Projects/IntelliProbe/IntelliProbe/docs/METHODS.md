# IntelliProbe — approach, training and evaluation

## Physical premise

The measured AFM height image depends on both the sample and the probe. A wider apex broadens fine features; a fracture may change the curvature or create a plateau; a neighbouring apex can generate translated replicas; and material attached to a probe can add irregular contacts. Changes in the sample itself can produce similar effects. We therefore modelled tip changes on common underlying surfaces, so that differences in the output could be related to changes in the tip rather than a different specimen.

The forward model is morphological rather than linear convolution. For an ideal geometric contact at an acquired row, the measured height is represented by the maximum over the sample height plus an inverted tip-contact kernel. The apex of the kernel is at zero and the remaining kernel heights are non-positive. The emulator also applies scanning confounders. Trace and retrace supply complementary measurements, not independent samples.

## Data preparation

The five organiser class IDs are 0 clean, 1 gradual blunting, 2 abrupt fracture, 3 double tip, and 4 debris pickup. The supplied labelled training set comprises 150 scans; the supplied validation set comprises 50 separate scans, with 10 per class. The grading scans are not included in this archive or used for tuning. All inputs are 1024 by 1024 height arrays collected at 1 or 5 nm per pixel.

Training used several data stages rather than a single indiscriminately pooled corpus.

- The original synthetic training corpus comprised 1,250 scans (250 per class). The smaller and larger physics training branches subsequently incorporated matched-surface datasets of 750 scans each, yielding 2,000 and 2,750 synthetic training scans respectively across the main physics branches.
- Matched groups used common surface morphology, pixel size and scanning confounders with several tip states. Geometry, orientation, onset, change strength, longitudinal drift and scanning noise were varied.
- Native feature heads used the 150 organiser training scans and 600 augmented sequences derived from training surfaces. A later native head also included 630 independent stress sequences, including intrinsically paired features, heterogeneous morphology, realistic gradual changes and weak secondary apices. The original/native-augmented tests maintained source-scan group membership in five-fold cross-validation; a separate random-surface stress study tested transfer beyond these training families.
- The texture head used short windows from the supplied training scans and matching training augmentations. It learned local evidence of whether a shape change was present; its retained role is onset detection rather than final mechanism classification.

These counts are training branch inputs, not independent measured experimental samples. The same base surface can appear in multiple augmented states. Synthetic samples were used to broaden physical variation, not to claim experimental generalisation. The 13-GB expanded synthetic corpus was also considered in a separate challenger experiment; that model did not improve the development criterion and was not included in the submission.

## Parameters and descriptors

| Tip state | Synthetic geometry varied | Relevant observables |
| --- | --- | --- |
| Clean | Nominal apex radius (2 nm), sample and scanning nuisance parameters | Stable local geometry and trace/retrace agreement |
| Gradual blunting | Initial radius, final radius, growth rate | Progressive feature broadening, curvature and slope changes |
| Abrupt fracture | New radius, plateau radius, abrupt change line | Sudden changes in width, sharpness, flatness and height profiles |
| Double tip | Secondary-apex lateral vector, recess, secondary radius | Repeated shapes, secondary correlation peaks and stable displacement |
| Debris pickup | Contact-lobe radii, offset, recess, angle, attached clusters | Irregular shape or height changes, new contacts and texture |

The generator also draws surface and nuisance variation from the supplied simulator and custom matched-surface experiments. The parameter ranges vary between stages; typical blunting target radii are 10–35 nm, secondary-apex radii 2–6 nm, and pixel size is 1 or 5 nm. The geometric forward model is implemented in `src/engine/tips.py` and `src/engine/twin.py`. The supplementary historical training experiments are not distributed with this inference release.

The feature space includes short-window height and relief statistics, feature width, slope and curvature, flatness, directional and spectral measures, trace/retrace differences, self-correlation and cross-correlation, replica displacement/orientation, and local comparisons with early and recent scan windows. The texture network uses 15 input channels on a 33 × 33 physical displacement grid spanning ±40 nm: correlation maps, differences relative to the first acquired windows, and differences relative to recent history. This representation retains spatial information that scalar correlations alone can lose.

## Inference architecture

1. Receive height trace and retrace at each zero-based scan line. Compute causal line descriptors and refresh short-window state features every 16 rows. Native and texture evidence updates every eight rows from at most 64 acquired rows.
2. Fitted tree ensembles and local state heads infer degradation and mechanism evidence. Additional logistic and smoothed state heads help reject isolated fluctuations.
3. The original alarm combines four fixed policies: the integrated state/rescue score, two native policies, and learned texture replica evidence. All are mapped to one common threshold; the first crossing is latched. The optional cumulative gate accumulates weak positive changes against the first 96 rows, with decay 0.8 and drift penalty 0.01 at eight-row intervals. It can advance the alarm only at the current observed line.
4. At scan completion, final probabilities are a weighted ensemble of the small 2,000-scan stretch branch (0.30), larger 2,750-scan stretch branch (0.60) and first BTR calibration branch (0.10). If no alarm occurred, the submitted class is clean; otherwise the highest probability among the four degradation classes is reported. The independent five-class argmax is retained separately as a diagnostic.
5. Blind tip reconstruction uses geometric contact constraints to estimate compatible tip envelopes from local topography. The calibrated counterfactual branch maps observable shape and contact features to physical parameters. BTR refinements estimate radius, plateau, secondary-apex separation and axial angle, vertical offset and secondary radius. Several lateral tiles and acquired windows help characterise envelope consistency. The final outputs include the envelope and a parameter-based reconstruction when identifiable.

The score is causal, not a calibrated statistical probability. Final classification and reconstruction are intentionally retrospective after scan completion and do not backdate the alarm.

## Model selection and results

In the original sequential run on the 50 organiser validation scans, the submitted five-class accuracy was 37/50 (74%); 33 of 40 degraded events were detected after onset. Seven events were missed, none detected prematurely, and none of 10 clean scans raised an alarm. Among detected events, mean and median delay were 88.8 and 39 lines. Independent full-scan class argmax on the same data gave 38/50 (76%) and is not the submitted alarm-coupled metric.

A development-selected cumulative alarm replay advanced two late alarms by 40 and 204 lines, respectively. The precomputed numerical replay gave an 81.4-line mean and 39-line median, with the same classification, valid detections, misses and false alarms. The release's `models/alarm_policy.json` and `models/verification.json` identify whether this variant is enabled and whether complete practice parity was verified on the packaging workstation.

Correct classifications out of ten per class: clean 10; gradual blunting 7; abrupt fracture 8; double tip 4; debris pickup 8. The largest weakness is separating real secondary contacts from sample replicas and inferring damage in regions that lack informative texture.

An earlier matched-window comparison of geometry estimates gave mean absolute errors of 7.87 nm for primary radius (baseline 8.94 nm; 144 samples), 8.38 nm for secondary separation (baseline 9.51 nm; 69 samples) and 33.7 degrees for axial orientation (baseline 37.4 degrees; 69 samples). These are conditional, matched-window comparisons, not whole-image tip reconstruction accuracy. Double-tip direction has a 180-degree ambiguity. An envelope is one compatible estimate, not a unique ground-truth tip.

For completeness, additional diagnostics showed a synthetic-to-organiser domain gap: different disjoint random synthetic probes gave 52% and 60% alarm-coupled classification. A 50-scan training-domain diagnostic achieved 90%; this is not independent accuracy. In the expanded-corpus challenger, standalone synthetic validation reached 52.6% on 500 scans and the alternative was rejected. The main 74% result is the supplied organiser validation set; it was used in selection, so it is not an independent blind score.

These limitations motivated keeping a low-false-alarm policy rather than lowering the threshold to inflate detection count. Future work: independent experimental tip-change data, stronger sample-invariant geometry features, calibrated uncertainty, a live instrument interface, a diagnostic 90-degree scan, and integration of the complementary spatial localisation method.
