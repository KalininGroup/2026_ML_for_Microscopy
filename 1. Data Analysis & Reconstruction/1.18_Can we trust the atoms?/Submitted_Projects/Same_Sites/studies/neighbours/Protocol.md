# Protocol for the neighbour audit

Challenge 1.18, 15 December 2026. This is a retrospective experiment on known material. The [earlier study](../identity/Protocol.md) fixes the two detectors, Gaussian filter, links, references, site assignments, units and exclusions. We neither change the challenge scorer nor retrain a model. Historical outcomes and the failure totals informed the hypotheses. A local hash record precedes this comparison. It is not a public preregistration.

## What failed?

First reproduce all counts among the 11,162 Wei U-Net pairs previously selected by the pixel model. Preserve the order of the checks. Split the 2,989 pairs with at least one unmatched raw detection into three disjoint sets. In the first, at least one endpoint has no reference within two pixels inclusive. In the second, both require the same single label. In the third, at least one alternative maximum-cardinality assignment can cover both. Alternative assignments do not replace the original.

For the other 2,266 rejections, both sites matched but the edge failed the nearest-neighbour test. Recompute the graph using only the raw-matched reference sites. If the edge reappears, classify it as a missing competitor. If it stays absent, classify it as a change of ordering. The [geometric argument](Geometry.md) explains the distinction. An ordering change is compatible with uncertainty in either set of coordinates. It does not establish a detector error.

For each rejected edge with both sites assigned, measure the reference separation minus the larger of the two nearest competing distances. Count excesses up to 0.25, 0.5 and 1 pixel. As a sensitivity only, count additional pairs that would meet every other criterion and fall within those bands. We keep the original score. We also check whether any matched pair with raw margin above eight pixels fails by ordering alone. Even one such failure above numerical tolerance of 1e-8 px invalidates the analysis. Report all candidates, previous pixel model, confidence and proposed selection separately. These are counts of pairs, often sharing sites, never independent samples.

## Can we rank the pairs better?

For each linked pair, calculate its margin M as defined in Geometry.md among **all** raw detections and again among all filtered detections using its linked endpoints. Use the smaller of the two margins. In each field add its percentile to that of the weakest detector confidence across both reads and both ends. Use average ranks for ties before addition, then descending stable order in the existing candidate list. A two-point field has infinite margin, which sorts last in ascending order. Never use a reference to rank. Seal all new ranks before opening evaluation assignments.

Compare with all eleven archived rankings including confidence, geometry, pixels and swapped pixels, the exact uniform expectation, raw margin alone, two-read margin alone, raw margin plus confidence, and a negative control that shuffles the two-read margin inside each field before adding it. Use a single deterministic permutation keyed by dataset, field and detector. This is a placebo, not a significance test.

## Decision

The primary score is usable pairs per 100 returns. A usable return needs distinct assigned sites that are nearest neighbours in either direction, the same site labels after filtering and absolute filtered length error no greater than 0.5 pixel. Keep half the linked proposals per field, rounding up. A field without proposals stays in the inventory and has no returns. Sum successes and returns within each label group, then average the nonempty group rates equally. Report pooled counts separately. Preserve all 94 Wei fields and 64 label groups. These groups account for repeated annotations. They are not verified specimens.

The primary contrast is the U-Net combined score on Wei minus the highest mean score of any comparator, reselecting the strongest comparator in each of 10,000 paired resamples of the groups (seed 118). Report the 2.5th and 97.5th percentiles. Advance only for an observed improvement of at least three percentage points, a lower end above zero, and positive differences versus the strongest comparator on Wei starter and the ten experimental ParticleLocSeg fields with U-Net. Otherwise stop without selecting a new ranking. A pass merits independent validation only.

Repeat descriptively on both detectors for 404 synthetic parents, ten ParticleLocSeg experimental fields, 94 Wei fields, ten displayed blur variants of one separate scene and 13 fitted Sm-BFO windows grouped by five concentrations. No interval for the blur series. We make no claim about physical accuracy, novel materials or unseen specimens.

## Second proposal and controls

The independent proposal uses a relative **mutual** score. Subtract the separation from the smaller of the two third-point distances, first capping each distance at four times the field median nearest distance (pitch floor one pixel). Divide by the pair length floored at one pixel. Take the smaller score across reads. Evaluate the rule and confidence on U-Net development scenes first, averaging the adjacency rate of retained pairs equally over active parents. The mutual rule must gain three points there to become eligible for recommendation. A failure stops advancement. Its fixed ranks remain a descriptive stress control in the already planned retrospective audit. No fitting or selection. Where eligible, also require a three-point gain on Wei against confidence, positive lower end, performance above the length swap, and benefits over confidence on synthetic evaluation parents and after omitting 0265 and 0269. Any sensitivity analysis is secondary.

Use shorter raw length as a control. To check for length effects, sort pairs by raw length and exchange adjacent scores within each field using the original length_swaps code. Rotate the last three if odd. Leave a singleton alone. Swap the mutual score and, separately, the two-read margin component before adding confidence. Do not equate this local permutation with perfect conditioning on length.

For the 2,266 rejected reference edges compute the reference length divided by the larger of the nearest-site distances at the endpoints. Record which ratios are at most 1.10. Summarize pooled counts, the equal mean among groups with such failures, and a 95% resampling interval for the pooled proportion using 10,000 whole-group draws with seed 118. Call the fraction large only if it exceeds 60% with a lower limit above 50%. The 10% band is a diagnostic convention. Even a large share cannot establish that the choice of definition caused every discrepancy.

For each pair with at least one unmatched raw endpoint, use the unmatched endpoint farthest from its closest reference, breaking ties in edge order. Check if that closest reference has a raw match. Express the distance in units of the reference site's own nearest-neighbour distance if finite and positive. Record the count above half a local pitch. Keep fields with zero denominators visible.

## Images for inspection

Use the middle selected pixel-model record in file order for each observed combination of Wei field and failure type or success (lower middle when even). Use no image intensities or visual judgement to select them. Display the raw image with detector positions, labels and link positions. The image is for inspection only. The quantitative analysis includes every eligible row.

Record 2.5% and 5% relative bands in addition to the 10% diagnostic. Veto promotion if more than half of the 2,266 rejections reappear on deletion and exceed the 10% relative band. We do not switch the primary rule after viewing the development comparison. The additional development adjacency rates for the union score with and without confidence are descriptive only.
