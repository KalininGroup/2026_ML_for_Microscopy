# PARALLAX Vision V5 • Scientific review

## Decision

Replace only find_particles.py. Across 72 paired surveys the new detector improved F1 on every image, including the 20 locked regression pairs. All 90 checks in six full V5 sessions passed without exceptions. The strongest evidence is the consistency of the paired gains. The historical four-group score fell slightly on repetition and does not establish a speed improvement.

## What changed

V4 thresholds a difference of two Gaussian smooths, fills holes and filters by projected area, solidity, axis ratio and corrected size. Dark rings around round targets can break under the optical state inherited from earlier tasks. A fragment then resembles a thin or undersized object. ROOT_CAUSE.md shows the step counts and image examples. Large needles presented another weakness. V4 failed three such requests in the first 30 isolated trials.

V5 retains the reference and survey camera sequence and stage rotation. It estimates a smooth background from 4×4 averages at reduced resolution, subtracts a foreground Gaussian with sigma 1.5 pixels, then uses a sampled median absolute response divided by 0.67449 as a robust scale. The ratio of the 99.5th percentile to the larger of the negative 0.5th percentile magnitude and the scale controls the blend between two observed contour regimes. A positive tail below five scale units returns no objects. This guard is conservative in sparse fields.

- A 2.5-scale mask is typical. Thin-outline small needle requests use 3.5. Short square closings span 3, 5 or 7 pixels before exterior-background labelling and hole filling. Large needles with broad halos bypass closing and require solidity of 0.8 to suppress fused components. Other cases use 0.5.
- Area, centroid and principal moments come from each filled component. Registered coordinates are checked once in the requested square. Round diameter is 0.99 times apparent diameter minus an offset between 1 and 4 nm. Rod diameter uses 0.93 times apparent diameter times a bounded axis-ratio term, followed by a state-dependent offset. The exponent magnitude is 0.30–0.45. These are empirical calibrations. The geometric motivation and counterexamples appear in ROOT_CAUSE.md.
- The selected model uses no training assets, ground truth or trial identifiers. Thresholds are functions of observed response and requested shape or size. Acquisition failures propagate through nested restoration blocks. The four other sources are byte-identical to V4.

## Selection and negative results

The first 30 development scenes were used for diagnosis and deterministic coarse-to-fine search. The objective weighted mean F1 by 0.5, the tenth percentile by 0.3 and the minimum by 0.2. Screened geometry parameters used nearest-target counts for speed, with ordered greedy matching for finalists. The small bounded grid made random search unnecessary. We also evaluated alternate size requests on cached development images. Counterfactual requests inform geometry only. No extra simulator trial is claimed for them.

The simple geometry correction raised minimum F1 from 0.556 to 0.714 in 30 isolated development scenes. The tuned grid reached 0.761 but failed after previous control operations. The adaptive family recovered those scenes. On selection seeds 31–40 the robust implementation achieved 0.9132 mean and 0.8060 minimum, compared with 0.9101 and 0.7750 for the quicker morphology variant without large-rod safeguards. The adaptive full-resolution implementation averaged 2.63 s offline in that selection run, versus 1.61 s for the robust version. These measurements include Python processing and exclude microscope I/O.

The selected candidate was locked before 41–60. No tuning used this regression. Further watershed and normalized subpixel correlation comparisons were diagnostic only. Neither justified extra complexity. The eight-image test and radius sweeps are retained. Generic multi-scale blob fitting, extensive learned classifiers and a third acquisition were unnecessary given the high coverage of initial components. A second full segmentation pass would add cost and complicate one-to-one matching.

## Paired results

| Same image pairs | n | V4 minimum | V5 minimum | V4 mean | V5 mean | V4 passes | V5 passes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Isolated 1–60 | 60 | 0.5556 | 0.7750 | 0.8042 | 0.8998 | 56 | 60 |
| Locked subset 41–60 | 20 | 0.5926 | 0.7750 | 0.7908 | 0.8840 | 19 | 20 |
| With prior controls | 12 | 0.5806 | 0.7813 | 0.7312 | 0.87398 | 11 | 12 |
| All captures | 72 | 0.5556 | 0.7750 | 0.7921 | 0.8955 | 67 | 72 |

The locked tenth percentile improved from 0.6121 to 0.7978. The paired mean gain was 0.0933, with a descriptive 10,000-resample percentile interval of 0.0625 to 0.1251. Dependence across fields and repeated views makes this an empirical summary. Across all 72 pairs, mean precision increased from 0.7952 to 0.9338 and recall from 0.8158 to 0.8628. Each method used 144 detector acquisitions in equivalent two-frame calls. V5 replay reused the stored V4 frames.

![Paired comparisons](figures/paired.png)

Large-needle F1 increased from 0.6056 to 0.7973 and recall from 0.6697 to 0.7276 on the ten isolated cases. Large-round F1 rose from 0.7628 to 0.9188. Isolated large-round recall rose modestly from 0.8840 to 0.8925. In the difficult post-control seed 10 case recall rose from 0.4200 to 0.7667. All three needle bands improved in mean recall and F1. Small-round recall declined from 0.9661 to 0.8868 while F1 rose from 0.7712 to 0.9007. A project prioritizing exhaustive recovery of small spheres should review that tradeoff.

## Complete official runs

Each row is one process running autofocus, height, C2, particle detection and raster in grader order. Scores are the actual five-task means from the official evaluator. Each session passed 15/15.

| Group | Score | Minimum particle F1 | Greatest raster error | Camera calls | Summed skill seconds |
|---|---:|---:|---:|---:|---:|
| 10–12 | 0.977229 | 0.8151 | 2.79% | 98 | 106.0 |
| 4–6 | 0.978956 | 0.8475 | 1.35% | 102 | 97.8 |
| 1–3 | 0.980234 | 0.7951 | 1.41% | 102 | 91.5 |
| 7–9 | 0.981572 | 0.8065 | 4.02% | 100 | 85.2 |
| 19–21 | 0.981877 | 0.8060 | 3.51% | 99 | 83.8 |
| 25–27 | 0.979243 | 0.8462 | 2.68% | 101 | 96.4 |

Across all six, mean official score was 0.979852, particle mean F1 was 0.869344 and the minimum was 0.795132. Total calls were 602 with 560.7 summed skill seconds. The largest absolute autofocus residual was 9.012 nm, height residual 0.06746 µm and aperture error 0.001298. The historical seed 6 height issue remained resolved at 0.01009 µm.

Restricting to the first four rows, both V5 and the historical V4 sessions passed 60/60 with 402 calls. V5 averaged 0.979498 against V4's 0.979848, a decrease of 0.035 percentage points. Particle mean F1 rose from 0.74023 to 0.86781. Total timed skill work was 380.5 versus 375.0 seconds, while mean detector time was 14.725 versus 15.700 seconds. The duration difference spans all five tasks. This is a historical comparison across separate runs.

For the four V4 sessions recaptured in this study, groups 10, 4, 19 and 25, the fresh baseline passed 59/60 with mean score 0.963680. V5 passed 60/60 on those groups with mean score 0.979326. V4 image storage added overhead. On seed 10 the new fresh run matched 108/150 among 115 reports, F1 0.8151. On the historical four groups the downstream raster target totals agreed seed by seed. In the recaptured group starting at 19 the first raster target changed from 218 to 217. The residual variability warrants full-session testing. No isolated task substitution enters any integrated score.

LIMITATIONS.md describes sparse, noisy, overlapping and miscalibrated inputs. experiments/logs/attempts.log records preflight issues, including a missing control source path fixed before any integrated trial. Compare results/batches.csv and results/state_comparison.csv to review timing and state effects.

## Fresh timing comparison

The last two fresh processes repeated detector-only seeds 41–60 without image recording. V5 ran first. The evaluator rounds per-trial duration to tenths of a second.

| Detector | Clean passes | Minimum F1 | Mean F1 | Mean seconds | Official task score | Calls |
|---|---:|---:|---:|---:|---:|---:|
| V4 | 20/20 | 0.60606 | 0.79065 | 12.140 | 0.961107 | 40 |
| V5 | 20/20 | 0.77500 | 0.88435 | 11.740 | 0.962340 | 40 |

The measured V5 minus V4 duration difference was -0.400 seconds per detector call. This includes acquisition, the first cold frame, computation and system load. One session per version does not establish a stable speed difference. The single-task scores use the challenge rate divided by one plus mean seconds over 300. The official five-task denominator makes the top-level value of a single-task run unsuitable as a full score.
