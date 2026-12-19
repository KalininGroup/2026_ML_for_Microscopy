# Statistical review · microscope geometry

**The measured improvement is in axial calibration.** On 63 simulated practice instruments, adding spot size to the displacement-based correction reduced mean absolute gun-deflector height error from **0.582 to 0.448 mm** at equal acquisition cost. That is a 23.0% reduction. The extra use of current in the final correction remains unresolved. Keep the metered full solver as the tested implementation. The comparison did not establish it as the unique preferred policy.

## The fair comparison

Each method used the same 102 images per instrument at 130 µs and binning four, costing 51 full acquisition units. The total was 6,426 images and 3,213 units. The metered client acquired each set once. A separate replay reproduced the full estimates, uncertainties and classifications and evaluated the alternatives with the same measurements. The eight outputs for an instrument form one paired observation. The measurements and comparisons concern local practice simulations. Hardware calibration remains untested.

| Earlier or simpler policy | Mean height error | Full solver's reduction in error, mm | Full solver's gain in the 52-property score |
|---|---:|---:|---:|
| Original fit | 1.503 mm | 1.055 [0.725, 1.381] | 0.008318 [0.006360, 0.010186] |
| Displacement regression | 0.582 mm | 0.134 [0.079, 0.196] | 0.001121 [0.000658, 0.001669] |
| Displacement and size without the additional current term | 0.452 mm | 0.004 [−0.015, 0.021] | 0.000140 [−0.000027, 0.000297] |

[All eight policies](evidence/recovery/assessment/summary.csv) · [Paired comparisons](evidence/recovery/assessment/contrasts.csv) · [Frozen criteria](evidence/recovery/assessment/decision.json)

Brackets show descriptive paired 95% bootstrap ranges. The study resampled 63 complete instruments together across policies in 100,000 draws. For the comparison against the strongest of the seven alternatives, the winner was recalculated in every draw. The three reported pairwise ranges are individual comparisons. They do not form simultaneous confidence intervals.

**How much comes from each component?** The full numerical score was 0.964122 versus 0.963000 for displacement alone and 0.963982 without the extra current term. Displacement already accounts for 86.5% of the observed original-to-full score gap. Only three of the 52 estimates change. Height accounts for 84.6% of the extra score over displacement. These are additive descriptions of [per-property scores](evidence/recovery/assessment/properties.csv), with 60% accuracy and 40% interval weight. The interventions also recalibrate widths and can alter the automatic current decision. The extra current term was used in 48 of 63 columns. The interval component accounts for 82% of the small observed full-versus-no-current score gap. All methods still use current upstream.

## Precision and failures

- **Coverage depends on what the operator needs.** The full method’s two-SD bands contained 3,122 of 3,276 individual values (95.3%), 167 of 189 on the three gun properties (88.4%), and 54 of 63 heights (85.7%). Only 26 of 63 instruments had every property covered (41.3%). Treating the properties as independent would overstate the sample size.
- **The adverse-event test failed.** Compared with displacement, full removed four false tight statements but introduced one. The total fell from 18 to 15. Relative to the original fit, the count rose from 10 to 15, with four more gain errors and one more rotation error. The prespecified rule did not allow a new false statement to be offset by fixing another. No new error above 5 mm, failed correction or loss of whole-instrument coverage occurred in this contrast. [Paired adverse counts](evidence/recovery/assessment/adverse.csv)
- **Do not confuse two standards.** The tight-statement audit requires twice the estimated SD to be at most 0.1 prior SD, and checks whether the error exceeds that tolerance. The challenge's identification classes use a single SD and cutoffs of 0.1 and 0.5. Their comparison with the organizer's reference is a separate question. [Class transitions](evidence/recovery/assessment/classes.csv)
- The original gun fit failed once. The final correction had no failed cases, although two columns reached a parameter boundary. Three full-policy height errors exceeded 2 mm. The largest was 4.499 mm. No error above 5 mm was observed on this panel. Even assuming independent draws from a common population, zero in 63 would still allow a one-sided 95% upper rate of 4.64%. Retain the failures observed in earlier, distinct studies.

## What the three-column analysis means

Full ranked strictly first among all eight methods in **22,886 of 39,711** possible triples (57.63%). Restricting the comparison to four methods raises this to 25,314. Each column occurs in 1,891 triples. The enumeration is exact for the finite panel, and the triples overlap. There is no binomial sample of 39,711 independent competitions. The roster came from an audit for documented previous practice use. No random-sampling relationship with the organizer’s secret instruments has been established. The fraction cannot predict placement. [Standings](evidence/recovery/assessment/triples.csv) · [Pairwise triple changes](evidence/recovery/assessment/paired_triples.csv)

## Scope of independent verification

A separate internal review checked the six lane commitments, all 63 forecast and acquisition manifests, and all 1,008 committed file hashes. The original supervisor stopped before the global seal. It was reconstructed from the intact commitments before grading, with conservative CPU accounting. A dependency-location error stopped the first grading invocation before any labels were produced. The corrected environment used identical scoring source and the same verified forecast tree. No exposure or fitted output was replaced.

After authorization, the separate statistical checker recomputed aggregate score and interval contributions, class totals, count changes, price totals, triple-frequency identities and registered decisions. It checked the reported bootstrap endpoints against the decision thresholds. It did not reopen individual labels, reproduce the bootstrap from case rows or independently rerun the simulator. [Recovery evidence and local verification](evidence/recovery/README.md)
