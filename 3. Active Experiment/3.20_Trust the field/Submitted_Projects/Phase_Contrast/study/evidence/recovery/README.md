# When a brighter hologram stops too soon

**The default generator and the six public demonstration settings answer different questions.** In the default simulation, changing the information threshold from 64 to 48 restored 600 readings in 600 attempts. Simple fixed 16-pair estimates equaled the report, error and frame counts. In the brighter demonstration, the lower threshold stopped after eight pairs and failed its uncertainty requirement.

To check the archived tables, run the following commands from `study/evidence/recovery/` with Python 3.10 or newer. They need only the standard library. No microscope or new simulation is involved.

```sh
python3 -IBS check.py --setting default
python3 -IBS check.py --setting high50
python3 -IBS check.py --setting demo
```

The [checker](check.py) verifies the terminal fingerprint, the analysis receipt, all seven aggregate files, reported denominators, empirical rates, exact confidence bounds, timing identities, paired point estimates and frozen decision logic. It does not regenerate the raw observations, reconstruct individual maps or reproduce the bootstrap quantiles. The receipts include digests for original observations and trial records that are excluded from this extract. A blank conditional metric means undefined, including when nothing was reported.

## The operating point

The [public simulator](https://github.com/DL4EM/michack3-trustworthy-holography/blob/main/src/holo_challenge/synthetic.py) defaults to 30 expected counts per pixel and fringe visibility 0.35. The [organizer demo](https://github.com/DL4EM/michack3-trustworthy-holography/blob/main/src/holo_challenge/demo.py) uses six different settings. This study created 600 independent histories per setting, 4,200 histories overall. The 25 methods shared the same underlying histories. Each method observed only the pairs it bought. A pair costs one object and one reference frame, including on refusals. The history bank required 134,400 simulated frames. All estimates use the original signed carrier, Fourier aperture, grid and right-minus-left measurement. No three-harmonic projection, target-specific basis or change in spatial resolution was used.

At equal arm strengths, information is roughly pairs × counts × visibility². The operator can therefore predict a timing discontinuity. At 30 counts, 16 pairs give about 58.8. At 50 counts, eight pairs already give about 49. The simulator only asks the gate at 4, 8 and 16 pairs. A lower threshold can both restore useful readings and issue too soon.

| Setting | Measured information range | Decisions |
|---|---:|---|
| 30 counts, .35, after 16 pairs | 58.51–59.22 | Every field crossed 48 and none crossed 64 |
| 50 counts, .35, after 8 pairs | 48.66–49.36 | Every field crossed 48 and none crossed 64 |
| 50 counts, .35, after 16 pairs | 97.57–98.42 | Every field crossed 64 by this look |

A wrong report exceeds 30 mrad absolute scalar error. A vulnerable report exceeds 20 mrad, so an additional allowed discrepancy up to 10 mrad could make it wrong. The discrepancy is an external assumption. Nominal tolerance widths are not confidence intervals.

## Default only · 600 attempts

| Rule | Reports | Wrong | Vulnerable | Total frames | Median processing ms |
|---|---:|---:|---:|---:|---:|
| Starter's original quality rule | 543 | 8 | 26 | 16,864 | 32.89 |
| Compact at 64 | 0 | — | — | 19,200 | 10.01 |
| Physical projection at 48 | 600 | 0 | 19 | 19,200 | 9.77 |
| Arithmetic mean of 16 pair phases | 600 | 0 | 19 | 19,200 | 33.78 |
| Raw sums then one reconstruction | 600 | 0 | 19 | 19,200 | 2.39 |
| Weighted waves over 16 pairs | 600 | 0 | 19 | 19,200 | 9.79 |

The 48 rule had a one-sided 95% lower issue limit of 99.50%, upper nominal wrong limit 0.50%, and upper vulnerability limit 4.61%. It cleared the prespecified availability screen against waiting at 64. Both Compact and the patient 64 gate spent all 32 frames on each attempt with no reports. Neither has an observed conditional error rate in this setting. Compared with the starter gate, projection at 48 returned 65 additional correct readings, or +10.83 percentage points [8.33, 13.33], and spent 2,336 additional frames. It did not save frames over any qualifying fixed estimator.

**A strong analytical control.** For each pixel in a stationary arm with independent Poisson counts and a constant mean, the likelihood depends on that mean through the count sum. Sum each arm's raw frames before reconstructing once. At 16 pairs, the mean absolute errors were 7.182 mrad for raw sums, 7.171 for arithmetic and 7.183 for weighted. These are descriptive similarities. The timing sample used just 16 predetermined default histories in a warmed single-thread Python process on one Mac. It excludes I/O, camera, training and setup time. Pooling raw exposures can cancel fringes with changing piston or moving specimens. The stationary assumption has to be justified separately.

## Six demonstration settings · 3,600 attempts, excluding default

The count and visibility choices are (2,.35), (5,.35), (15,.35), (50,.35), (15,0) and (50,.04). Each gated method at 64 issued only on the 600 histories at (50,.35). Every other setting had no 64-gate report opportunity. The 48 projection likewise reported only at (50,.35).

| Rule | Reports | Wrong | Vulnerable | Total frames |
|---|---:|---:|---:|---:|
| Fixed 4 pair phases | 3,600 | 2,050 | 2,396 | 28,800 |
| Fixed 16 pair phases | 3,600 | 1,429 | 1,780 | 115,200 |
| Original starter gate | 741 | 13 | 47 | 80,808 |
| Compact at 64 | 600 | 0 | 6 | 48,032 |
| Capacity at 64 | 600 | 0 | 6 | 40,832 |
| Union at 64 | 600 | 0 | 6 | 40,820 |
| Wait at 48 | 600 | 5 | 30 | 105,600 |
| Projection at 48 | 600 | 5 | 30 | 62,400 |
| Static-only projection at 48 | 600 | 5 | 30 | 33,600 |

At (50,.35) the 48 projection waited for only eight pairs, versus 16 at 64. Its observed vulnerability was exactly 5%, with one-sided upper limit 6.72%. It therefore failed the prespecified 5% upper-bound gate despite a 40.91% frame reduction versus waiting at 48 across the six settings. This does not establish a true error rate above the limit. The static-only variant removes the low-visibility safeguard and is cheaper at identical report times here. It should not be used to dismiss a signal that could recover later.

The starter gave 140 reports at (15,.35), of which four were wrong. It issued 598 at (50,.35), seven wrong, and three combined at the two lowest count settings, two wrong. Its extra reports explain why the 64 schedule has fewer errors but fewer total useful readings. A lower wrong count alone does not establish a cost advantage at matched coverage.

**Attribution.** The 64 and 48 rules use a physical information criterion. The changed default outcome came from that criterion alone. Learned forecasts may decline early but cannot change the accuracy of a reading issued by their parent gate. Union added only 12 saved frames relative to Capacity across this six-setting population. These stationary examples do not establish a learned advantage under changing specimen conditions. The protocol cannot establish true phase on experimental recordings.

## Verification and evidence

[Method and decision criteria](METHODS.md) · [All methods and errors](aggregates/summary.csv) · [Paired differences](aggregates/paired.csv) · [Reported bootstrap ranges](aggregates/intervals.csv) · [Look counts](aggregates/steps.csv) · [Information ranges](aggregates/information.csv) · [Software timing](aggregates/software.csv) · [Frozen decisions](aggregates/decision.json).

The original run was interrupted after all forecasts and timings were locked. A separately approved continuation preserved the first 108 complete grade batches and processed the 312 missing batches before aggregation. Two independent byte inventories agreed. No observation, report decision, timing or threshold was regenerated. The grade step reconstructed terminal maps from preserved counts to verify the earlier hashes before each remaining target join. There was no change to the predefined comparisons. The prefix digest was created after interruption. This qualifier must accompany the comparison.
