# What survived the release audit

## Decision

Do not claim universal improvement, higher speed, independent specimen transfer or a superior RL policy. The original [decision file](reports/decision.json) remains unchanged. Its advance flag records the specified combination of tests. Several of them compare against the four-scale quadratic method at 31.68%. The strongest matched classical method scored 59.51% at 25. Against that method, five of seven dates improved under volume splitting. The original six-date check passed against the weaker comparator only.

There is a stronger test. Each of the 40 test volumes in the five-fold split has a same-date sibling in training. The splits have no duplicate volume IDs, but the common session can make the task easier. Retraining on the six other dates gave 58.38% versus 59.51% at 25, and 78.87% versus 84.44% at 50. Dates proxy session and material variation. They cannot establish specimen identity. The following table compares the date-refitted policy with the same fixed classical reference at 25.

| Held-out date | Volumes | Learned | Classical | Difference |
|---|---:|---:|---:|---:|
| 2026-03-29 | 7 | 63.56% | 85.71% | -22.16 pp |
| 2026-04-03 | 6 | 54.28% | 70.75% | -16.47 pp |
| 2026-08-24 | 2 | 40.42% | 24.31% | +16.12 pp |
| 2026-08-27 | 2 | 69.96% | 22.84% | +47.12 pp |
| 2026-10-08 | 7 | 49.85% | 54.28% | -4.43 pp |
| 2026-10-29 | 7 | 48.40% | 51.66% | -3.25 pp |
| 2026-10-31 | 9 | 72.92% | 57.78% | +15.13 pp |

An exploratory average that gives each date equal weight changes the difference to +4.58 points. The two August dates each have only two volumes. The frozen primary summary weights volumes equally. Keep this sensitivity separate.

## Controls and limits

* Interior starts gave 76.77% for the learned model, 75.97% for the overall classical reference, 80.34% for unit search on weakest-direction energy and 80.77% for unit search on the combined scalar signal. One learned correction then unit search scored 88.15% there. These are subgroup descriptions. Choosing the best method separately per subgroup would be post hoc.
* The main model trained exclusively on all-recorded stencils. Every face start still needs an exterior frame to complete the first stencil. That extension uses a reference-anchored model fitted to the same volume. A 0.82-point lead when all exterior paths count as failures is much smaller than the 12.66-point lead in the standard margin. This sensitivity does not identify a unique cause.
* Joint movement is an action-space advantage. Coordinate sweeps can already step between opposite unit probes in one legal single-axis command of size two. They have no joint commands. The six-probe controller can move from a probe on one axis to a probe on another with one joint command. Comparing it to its single-axis version tests the interface as well as policy behavior.
* The seven acquisition dates are not independent trial replications. Step sizes vary from 8 to 80 DAC units in focus and 8 to 180 on the stigmators. The three-axis exact target and the sum of steps do not correspond to uniform physical magnitudes. No nanometre, dose, speed or hardware claims follow.
* The recorded optical diagnostic used known opposite focus offsets. It failed on some regions even though the pooled half-plane criterion passed. Its worst volume was wrong 75% of the time.

## Historical tools

* The geometry auditor now treats supplied step sizes as observable in custom grids. Its new regression test reproduces a 1/64 blind stop when steps are hidden and certainty when steps identify the target. For the balanced design within each volume every target placement occurs. The static stop ceiling is 1/64 and the budget-25 visit ceiling is 25/64. Sequential image feedback changes the information available. The conditional 93.86% result in that design is not comparable to full-grid performance.
* The historical probe-only control pays for both rounds when possible. The hybrid may stop early. Their budgets match, their realized cost does not. Half the balanced local starts cannot take a symmetric focus pair. The fixed four-scale schedule's performance had already been seen before local registration. The 4.78-point diagonal change missed its own five-point target.
* The updated guard avoids redundant landings and blocked second rounds. Malformed corrections retain the trace. The archived guard replay deliberately uses the old rules. No result has been reassigned to the new wrapper.

## Subsequent PPO evaluation

The [checkpoint evaluation](PPO/README.md) was added after the independent review. It resolves the missing movement-matched RL baseline. The new comparison favors PPO under the 13-action interface. The supplied folds mix dates, so no claim about PPO on an unseen session follows.

## Review scope

An independent review proposed a design, cross-reviewed code and later inspected a frozen candidate containing the scientific code and tables. The reviewer did not execute code and did not receive the private manuscript. The statements were then checked against saved results with independent path and raw-image checks, the utilities were fixed and the claims revised. The final explanatory materials and wrapper changes were made after that review.
