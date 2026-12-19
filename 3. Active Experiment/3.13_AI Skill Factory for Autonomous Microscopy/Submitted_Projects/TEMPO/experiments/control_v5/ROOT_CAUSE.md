# Why V4 misses targets

## Reproduction and counterfactual

The historical 10–12 sequence gave 66/150 correct among 69 reported, F1 0.602740. This study's fresh 10–12 replay after autofocus, height and C2 gave 63/150 among 67, F1 0.580645. In a detector-only run the same seed gave 140/154 among 202, F1 0.786517. The reference population, registration shift and appearance changed together. Seed alone does not identify the image.

On the isolated survey, the robust scale estimate was 98.96 intensity units. After prior controls it was 36.51. The median dark-response near target centres went from −2.52 to +1.58 scale units. Large facet projections often have bright interiors and dark rims, so centre intensity alone is a poor detection statistic. The ratio of dark to bright tails moved from about 3.24 to 1.22. A 3.5-scale threshold often produced incomplete contours on the latter survey. The figure shows 72-pixel crops ordered by diameter from each capture. These are different targets of comparable sizes.

![Dark edge response](figures/edge_structure.png)

## Pipeline accounting for the integrated seed 10 image

| Cumulative step | Targets still matched | Net decrease |
|---|---:|---:|
| External reference | 150 | — |
| Nearby filled labels before filtering | 146 | 4 |
| Area and solidity | 125 | 21 |
| Both spatial checks | 125 | 0 |
| Aspect classification | 99 | 26 |
| Lower diameter gate | 63 | 36 |
| Upper diameter gate and ordered assignment | 63 | 0 |

The area threshold and aspect cutoff act on what remains after segmentation. A single broken edge may turn a square into a narrow arc. Its inferred area drops, its convex hull is largely empty and its principal-axis ratio increases. In the 50–60 nm reference band the median nearest-component diameter error was about −30 nm in this scene, compared with +4.7 nm on isolated seed 4. More than one filter can reject a fragment. The table assigns the net change in ordered matches as each filter is added. It cannot establish a separate causal count for every upstream process.

The original large-round multiplier is 0.98. Multiplying a fragment by a constant cannot restore its missing interior. The isolated image has the opposite bias, because a thick halo increases area. The grid winner on isolated scenes fell to 0.451 on this integrated example. V5 closed gaps before filling the outline, then corrected size according to the tail ratio. On exactly the same pair it matched 115/150 among 123 detections. This recovers 52 net matches without a third acquisition.

## Coordinates, crowding and the measurement model

The survey half-width is about 3574 nm. The requested region is a square in stage coordinates. Rotate pixel offsets by the calibrated V4 transform and add the measured image shift before applying the limit. V4 also rejected pre-shift coordinates. The extra gate had no measured effect on this example. Its median residual from nearby components was about (+0.22, −0.80) nm. Subtracting that residual in an external diagnostic left 63 matches. Across eight development pairs, removing registration reduced mean F1 from 0.8619 to 0.7596. Subpixel normalized cross-correlation did not change the eight F1 values. Retain the inexpensive existing correlation with sanity checks.

Marker watershed on irregular objects improved this example slightly but reduced the eight-scene mean to 0.8488 and hurt both large-needle examples. Untargeted splitting can break foreshortened rods. See results/ablations.csv. The simulated grading diameter is the diameter of an equal-volume sphere, as defined in the pinned EDMORE tem_twin3/multiscale/components.py. Projected equal-area diameter is a biased proxy, especially for inclined rods. V5 uses an empirically calibrated power of the principal-axis ratio to approach a width measurement. The inverse square root would recover minor axis from the area of an ideal ellipse. Clipping and a shallower exponent limit amplification for heavily tilted and merged shapes.

## Reading the audit

results/failure_analysis.csv stores every scene. total_labels includes the entire frame. Component accounting begins at four pixels within 3300 nm of the uncorrected centre. The actual V4 minimum is nine pixels. All final outputs are compared with official counts. The n columns count candidate objects. The tp columns reapply greedy matching at each gate. The lost columns assign each final miss to the last surviving geometrically eligible component, resolving competing matches as assignment losses. They sum to true minus matched. shared_label checks common foreground at target centres. weak_centre means no supra-threshold sample within a 7×7 neighbourhood. fragment_or_shift covers other unassigned cases. A hollow centre may look weak even with strong edges.

The overlap proxy uses the nearest centre and equivalent circular radii. It can miss rod contacts. raw_size_tp removes the correction only. unaligned_tp and recentred_tp shift the final list without changing membership. Acquisition, contrast enhancement and segmentation effects cannot be independently identified where no eligible component exists. Neither absence of contrast nor overlap is inferred solely from a rejected label. The evidence supports contour breakage and geometry as the main actionable causes, while the exact optical source of the appearance change remains unresolved.

## Attribution across the 72 captures

There were 18,425 eligible targets and 15,639 V4 matches. The following exclusive accounting covers the 2,786 misses. Repeated fields count each exposure separately.

| Last candidate or diagnostic | Misses |
|---|---:|
| Common label at two or more centres | 128 |
| Weak centre neighbourhood | 64 |
| Other fragmentation or shift without a nearby candidate | 297 |
| Area or solidity | 372 |
| Pre-registration crop | 75 |
| Registered region | 25 |
| Shape | 1,005 |
| Corrected diameter below lower limit | 770 |
| Corrected diameter above upper limit | 47 |
| One-to-one assignment | 3 |

Using uncorrected diameter on the same shape-filtered candidates would give 14,822 matches. Removing registration from the final coordinates would give 13,172. Diagnostic median recentering would give 15,637. Of the targets, 220 lay within one equivalent radius of the region boundary. This supports keeping registration and recalibrating geometry. The small proximity proxy is not a reliable estimate of all optical overlaps.

To inspect the diagnostic values for individual examples after cache regeneration, use python experiments/scripts/profile.py cache10_10 cacheDev_4 and python experiments/scripts/state.py cache10_10. The profile script assigns the closest component within the grading radius for descriptive size errors. It does not enforce uniqueness. The reported F1 comparisons always use ordered one-to-one matching.
