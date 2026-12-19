# ParticleLocSeg validation plan

Private pre-launch development, 15 December 2026 in Erlangen. Rohit requested immediate local work. No permission to represent it as work begun at launch. No publication or submission. Preserve the timestamps. Treat organizer eligibility for reuse as unresolved. Keep prior simulation and official results separate.

## Scope

Execute the joint first comparison already reviewed, including the negative controls. The published starter is pinned at a7647e7f460058a2b97b1b902af93f073dd290aa. The source file contains the entire synthetic ladder as one pickle. Verify size and checksum, then load it using the upstream restricted reader. Use the organizer's SHA-256 group split before selecting any scene content. Save and score only validation scenes. No training archive, experimental frames or synthetic test predictions. Do not select or inspect individual held-out examples. Stop after a failed pilot.

First reproduce 108 validation frames from the first 30 parents. Targets to four places are raw F1 0.8075 and mean error 0.7532 px, Gaussian F1 0.9797 and mean error 0.4727 px. Verify a separate export and re-score for each. Only then run all 96 validation parents with 12 variants each. Compare the overlapping 108 frames exactly. They count once.

## Comparison

Use the published defaults. Detect twice, once on raw, once at Gaussian sigma 1 px, threshold 0.25, minimum distance 4 px. Use maximum-cardinality minimum-distance matching at 2 px. Primary outcome is passes retained over all frames at 75% acceptance, a pass requiring individual F1 at least 0.8. Keep Gaussian predictions fixed. Compare two-way spatial agreement of raw and Gaussian detections to the stronger of Gaussian starter confidence and negative raw residual noise (median absolute deviation divided by 0.6745), with the starter winning a tie. Define agreement as twice the number of matches between outputs divided by combined detections, or zero with an empty list. No tuning. Count-only and constant confidence are diagnostic controls. Never use parent, noise index, neighboring variants, references or filename at inference. Order by decreasing score and ascending image ID at ties as specified. Keep failed and empty frames.

Report all coverage levels (25, 50, 75 and 100 percent), accepted failure rates and full performance. Use the original pooled comparison and separate within-level diagnostics. Resample whole parents with replacement 10,000 times, seed 118. Re-rank each draw. Include paired 95% percentile limits with fixed comparator and comparator re-selection. This is exploratory development. Require at least 12 net additional passes and a lower bound above zero to pursue a ranking advantage. If min(accepted failures, rejected passes) for the strong simple control is under 12, stop custom ranking work. A ceiling tie is inconclusive.

## Measurement audit

Join both lists on image ID and reference index after separate matching. Report matched errors using all matches and the intersection, closer, tied and worse columns, ambiguous matches, both, raw-only, smoothed-only, neither, and extras. Construct a fixed undirected nearest-reference graph including all exact ties. Report edge availability, signed error (measured minus known spacing) and absolute spacing error including the common edges separately. Leave absent distances undefined. Show all counts including the denominator. Preserve the case where the shift in membership does not explain most of the gain. No claim about physical calibration.

To avoid visual selection bias illustrate the first ID closest to the median lost-edge fraction among passing Gaussian frames with at least one unavailable reference edge. If none qualify, choose the passing frame with the largest absolute common spacing error. Separately illustrate the lowest Gaussian F1 frame. Break ties by ascending ID. Keep failures visible. Only evaluate a locked final comparison on held-out data after the specified review and freeze. A later competition run must be identifiable separately from this work.
