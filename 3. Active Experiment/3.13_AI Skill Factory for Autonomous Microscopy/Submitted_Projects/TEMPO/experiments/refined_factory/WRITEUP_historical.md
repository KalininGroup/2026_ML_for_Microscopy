# PARALLAX × MICRA | TEM skill factory

**15/15 passes, score 0.9620** on fresh simulator seeds 204–206. The previous version scored 0.7686 on 201–203. These are different scenes, so the scores alone cannot establish a causal improvement. All checks passed.

| Task | Drafts | Calls | Tokens | Dev s | Valid | Mean s | Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| tem_autofocus | 4 | 4 | 10,840 | 166.7 | 3/3 | 7.9 | 0.9744 |
| eucentric_height | 1 | 1 | 770 | 89.2 | 3/3 | 6.6 | 0.9784 |
| center_c2_aperture | 3 | 3 | 4,062 | 141.8 | 3/3 | 9.3 | 0.9698 |
| find_particles | 2 | 4 | 2,681 | 371.1 | 3/3 | 23.4 | 0.9275 |
| raster_count | 2 | 2 | 2,506 | 120.8 | 3/3 | 12.6 | 0.9598 |

Claude Sonnet 5 drafted numerical functions within team-built AutoScript procedures. The Anthropic Messages API used 20,859 tokens in 14 calls including two parameter repairs, an estimated USD 0.1252 excluding a separate pilot. Drafts include rejected code. Dev seconds cover the original factory trials recorded in trials.csv. The additional diameter sweep took 215.0 seconds including rescoring, excluding control setup. Validation times are mean skill runtimes. No model calls occur in the exported skills.

## Development findings

The focus planner went from 17 to 15 frames using a fixed center per refinement round. Two retries had human guidance. Among four new functions only one first draft passed numerical checks. Repaired versions passed 6,554 cases. The checks exposed a sign reversal, sensitivity to outliers, blurred aspect errors and a half-pixel shift.

Changing thresholds alone left particle F1 below 0.04 on a seed 4 stress test. Cross-correlation between magnifications plus a size correction raised it to 0.619. After two misses in the first validation we rescored fixed detections on four development scenes. We selected the scale maximizing the worse F1 per shape, requiring at least 0.01 gain. Large needle and round multipliers are 0.86 and 0.98. The count correction of 1.0746 is the median reference-to-observed ratio on development seeds 1–3.

## Limits

The raster covers the benchmark square with one high-resolution tile. Larger mosaics are unsupported. Calibration may shift on other specimens. The twin retains state within a run. Three validation seeds give limited evidence of transfer. The skills have only been tested in simulation. Final seeds 1001–1020 remain unused.
