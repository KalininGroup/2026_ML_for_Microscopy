# Do the original pixels tell us which spacings to keep?

**They helped less than we required.** In 94 Wei fields, the model with pixel measurements kept 30.73 usable spacings per 100 selections when we gave each label group equal weight. The same model without those measurements kept 30.46. The difference was **+0.27 percentage points**. Our threshold was +3 points. The 95% resampling interval ran from −1.01 to +1.18 points.

The simpler rule of ranking by the weakest detector confidence across the two reads reached 31.06. I would use that as the first comparison for the next experiment. It is an imperfect guide. No ranking here can certify an individual spacing.

![Usable-pair rate and breakdown of the 11,162 selections](Identity.png)

## What counted as a usable spacing

For each U-Net detection we found its nearest neighbour in the raw image. We kept each undirected pair once, including exact ties. A candidate had to link both endpoints to distinct detections in the smoothed image within one pixel. Each method returned the top half of those candidates in each field, rounding up. The full coordinate model also had detector confidences and agreement with the starter. Its pixel extension added local contrast, brightness, asymmetry and the intensity between the peaks.

After ranking, we used the archived two-pixel assignments to check three conditions. The raw pair had to match annotated neighbours. Both filtered endpoints had to keep the very same assigned sites. The filtered spacing had to agree with the reference length within 0.5 px. This final tolerance is a study choice. The challenge evaluates detection at an image F1 threshold of 0.80. Both tasks are in the [executed notebook](Identity.ipynb).

## Where the measurements went

The U-Net produced 26,375 raw candidate edges on Wei. Only 22,284 had links at both ends, leaving 4,091 beyond the reach of this ranking. Across the 94 fields, 19 had no reference spacing supported in the original readout. Those fields still contributed proposals and stayed in the comparison.

The pixel model selected 11,162 linked pairs. We counted each pair at its first failed check.

| Outcome | Pairs |
|---|---:|
| At least one raw endpoint lacked a reference match | 2,989 |
| Both raw sites matched but were not reference neighbours | 2,266 |
| The filtered links failed to retain the same sites | 21 |
| The sites stayed the same but absolute spacing error exceeded 0.5 px | 1,293 |
| Passed every check | 4,593 |

The first two conditions account for 5,255 of 6,569 failed selections, about 80%. The small count of 21 applies only after the one-pixel link requirement and the preceding checks. The experiment cannot conclude that identity changes are rare across all raw measurements. For the 15,635 reference spacings supported in the original readout, the pixel method returned 4,593 usable pairs, or 29.38%.

## Why two rankings tell different stories

| Rule | Usable pairs from 11,162 returns | Pooled rate | Equal weight for each of 64 groups |
|---|---:|---:|---:|
| Geometry and pixels | 4,593 | 41.15% | 30.73% |
| Same model without the pixel features | 4,495 | 40.27% | 30.46% |
| Weakest confidence across both reads | 4,531 | 40.59% | 31.06% |
| Length-matched pixel swaps | 4,392 | 39.35% | 29.74% |
| Uniform expectation | 3,830.73 expected | 34.32% | 25.74% |

If the goal were simply to return more usable pairs from this collection, the pixel model returned 98 more than the coordinate model and 62 more than confidence. Fields with many pairs carry more weight in those totals. Our primary question gave each repeated-label group the same weight. There, the pixel model trailed confidence by 0.33 points. The 95% interval against the strongest rival reselected in each draw ran from −1.95 to +0.75. The differences are too small to claim a superior learned method.

The pixel method gained 4.99 points over the exact uniform expectation, with a descriptive 95% interval from +3.43 to +6.57. Confidence gained 5.32 points over uniform. Ranking can help against random choice on these fields. This is a separate question from whether the additional pixel features improve an existing ranking. Uniform expectation is the mean over possible random selections at the same per-field workload.

## What survived the checks

- **Fabricated examples.** The neighbour search matched dense calculations on 160 cases including duplicates. Tests covered a moving endpoint exactly at tolerance, swapped identities, missing detections and empty fields. A spurious peak at the midpoint of a lattice bond can pass a mirror check perfectly.
- **Opportunity.** With access to the labels, the best possible within-field selection could have returned 6,685 usable pairs. It had 14.85 points of room over the strongest observed control. The failure to reach our target cannot be attributed to an insufficient ceiling.
- **Transfer.** Relative to geometry, pixel features gained 0.46 points on the 404 synthetic evaluation parents, 1.17 on the ten experimental ParticleLocSeg fields, 0.29 on the Wei starter detector and 2.42 on the 13 Sm-BFO windows using the U-Net. On the ten experimental fields, simple confidence beat the pixel model by 6.10 points. The Sm-BFO windows belong to one library with fitted references. The ten displayed blur variants represent one scene.
- **Sensitivity.** The gain over geometry was +0.65 points if the sites could be any pair, +0.04 points with a 0.25 px tolerance and +0.77 with a 1 px tolerance. Removing Wei 0265 and 0269 together gave +0.27 points with an interval of −1.06 to +1.19. Swapping the pixel measurements within fields between pairs of similar length reduced the observed group score by 0.98 points, with an interval spanning zero.
- **Mirror hypothesis.** Claude proposed testing whether unmatched detections follow the local lattice. We used displaced points within one pitch as the main reference. Only five U-Net and two starter synthetic parents qualified for the negative control. The minimum was 30 for each detector. Only eight U-Net and nine starter Wei groups qualified. We stopped interpretation as planned. This diagnostic cannot distinguish a real unlabelled column from a regularly placed artefact.

## Limits and next step

The test measures agreement with the provided references. Incomplete annotations, multiple sublattices, ties and changes in the nearest-neighbour graph can penalize a physically plausible measurement. The pixel features and detector confidence can both respond to brightness. The comparison cannot decide which of those effects explains a particular failure. The known datasets were reused, grouping approximates dependence, and the original network's training overlap is uncertain.

Before training another model, ask an independent reader to specify target pairs and the intended tolerance in physical units. Evaluate on new specimens with complete annotation inside a defined area, explicit site types, repeated acquisitions and a separate uncertainty estimate. Report the cost of finding an eligible target alongside any improvement in precision.

## How to audit this result

Read the [protocol](Protocol.md), [design decision](reviews/Decision.md), [scoring program](outcomes.py), [individual results](outputs/field-results.csv), [model comparisons](outputs/metrics.json), [mirror eligibility](outputs/mirror-screen.csv) and [input provenance](Data.md). Each figure uses a named detector and workload. The repeated-label interval uses 10,000 paired draws with seed 118.

The 28-file [local lock](Lock.json) dates to 17:39:01 CET on 15 December 2026. All evaluation ranks were sealed at 17:39:47 CET. Scoring began at 17:39:52 CET. The archived assignments were known from earlier work. A separate [replay](Repeat.json) reproduced all 34 numerical files byte for byte. Three records include timestamps or dependent hashes. This checks repeatability on one computer.
