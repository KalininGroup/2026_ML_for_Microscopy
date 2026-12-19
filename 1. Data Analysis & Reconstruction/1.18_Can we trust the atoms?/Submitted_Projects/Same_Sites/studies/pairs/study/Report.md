# When should an operator recheck a spacing?

**Same Sites · Challenge 1.18 · 15 December 2026 · Research supplement**

Keep the original image and the filtered image. Neither warning established which spacings an operator can safely accept. The clearest failure came before error estimation. In 747 of 992 warnings at least one original endpoint lacked a matching reference under the scorer. Unmatched predictions can reflect localization mistakes, spurious peaks, incomplete annotations or differences in which columns the annotations cover.

## Try two measurements

Open [Inspect pairs](Inspect%20pairs.html). Select Pair A, inspect both images and reveal the reference check. Repeat with Pair B. Both come from one field of GZO, Wei 0279. We chose the examples after scoring by looking for similar contractions with opposite outcomes in one field. They illustrate the ambiguity. The full evaluation below establishes how often it mattered.

| U-Net pair | Input (px) | Smoothed (px) | Reference (px) | Change in absolute error |
|---|---:|---:|---:|---:|
| A · rank 16 | 17.863 | 17.285 | 17.913 | +0.578 px |
| B · rank 17 | 16.861 | 16.288 | 16.189 | −0.573 px |

A started slightly short. Smoothing shortened it again. B started long. Nearly the same contraction brought it closer to the reference. The reference itself has uncertainty. In particular, 0.5 px here is a study threshold. Its physical size varies with calibration and it does not define an instrument tolerance.

## What we tested

The localization U-Net and the organizer's starter each saw the same original fields and a Gaussian filter with σ = 1 native pixel. We built candidate pairs from the raw predictions before using the labels to score the comparison. Predictions were linked one-to-one within one pixel. We used the two-pixel challenge radius separately to compare each version with reference coordinates. A spacing refers to a nearest-neighbour pair of reference sites. Losing support means at least one site no longer has a matched detection.

The original challenge benchmark is in the earlier detector study. This extension tests the additional operator decision. We froze [the rules](Protocol.md) and 30 files locally at 16:39:45 CET before computing these scores. The earlier team already knew detector results and failures on the archived cohorts. We treated the comparison as exploratory. Controls had exactly the same number of inspections in each field as their rival. The number of inspections differs between questions.

### P · Does a contraction flag an increase in error?

We inspected every linked pair that shortened by at least 0.5 px. A hit required the links to keep the same reference neighbours and the absolute spacing error to rise by at least 0.5 px. A warning about an unsupported pair still cost one inspection.

The primary result gave each of the 55 groups with warnings equal weight. The 94 Wei fields form 64 clusters of identical labels. Seventy-five fields produced warnings. For each cluster we pooled hits and inspections before calculating its rate.

| Wei U-Net ordering | Hits per 100 checks, equal group weights | Total hits in 992 inspections |
|---|---:|---:|
| Contraction | 5.48 | 40 |
| Uniform expectation among eligible changes | 5.33 | 53.47 expected |
| Largest absolute change | 5.05 | 57 |
| Shortest eligible raw length | 4.92 | 49 |
| Seeded shuffle | 3.39 | 40 |
| Lowest raw endpoint confidence | 2.76 | 42 |
| Shortest raw length, unrestricted | 0.05 | 3 |

The primary advantage over the best control was **+0.15 percentage points**. The descriptive 95% resampling interval was **−4.65 to +3.42**. For each of 10,000 draws we resampled whole label groups and compared against the strongest control in that draw. All draws had a usable denominator. Clusters of labels are a proxy for dependence. They do not establish specimen independence.

Only 142 qualifying increases were available, below the required 200. Even perfect choices could have added only 8.55 points over the strongest control under the frozen budgets. We set a ten-point target before scoring. The primary test therefore lacked sufficient opportunity. Pooling individual inspections gives contractions 4.03% versus 5.75% for absolute change. Busy groups carry more weight in the pooled comparison, which explains the different ordering.

![Warning outcomes](Warnings.png)

We traced the failure after scoring. Of the 992 inspections, 747 lacked a raw match at one or both ends, 79 linked sites outside the reference neighbour graph and 10 lost a matched endpoint. Of the remaining 156, error increased in 40, decreased in 87 and changed by less than the threshold in 29. These conditional counts exclude the cost of finding an eligible pair.

### Q · Which spacings lose a matched endpoint?

We spent up to ten checks per field. We combined confidence in the weaker endpoint with the distance needed to reach two distinct filtered predictions. This found **42 losses in 929 checks**, compared with **37** for a simpler distance cutoff with confidence ordering. The gain was **0.053 hit per field** across all 94 fields. The 95% paired group interval was **−0.058 to +0.146**. The target was +0.25. We had sufficient reachable events but missed that target. The advantage also failed to carry over to synthetic evaluation.

Of 511 lost reference spacings, just 250 occurred in the initial graph of predicted neighbours. The field budgets reduced the best possible result to 151, even with access to the labels. Improving the ranking alone cannot recover the other 360. On Wei the starter detector's corresponding warning found 32, compared with 40 for the distance-only method at a budget of 940.

## What the mathematics allows

For a retained pair, let e be the signed input error (input minus reference) and c the amount by which it shortens. When c ≥ 0.5 px, the absolute error increases by at least 0.5 px exactly when e ≤ (c − 0.5)/2. This follows by splitting |e − c| − |e| at e = 0 and e = c. A detector can measure c. It generally cannot observe e without extra evidence. Two estimates that differ by d imply at least one absolute error of d/2 or more for a fixed target.

For disappearance, let D be the smallest maximum travel to two distinct filtered predictions. If both raw endpoints correctly match the intended sites within two pixels and both sites retain a match, D cannot exceed four pixels. At equality the two sites can still survive. In [the worked counterexample](Geometry.md), identical detection lists admit different label assignments and opposite retention outcomes. The scoring implementation reproduced both outcomes. We also compared the distance algorithm against explicit enumeration in 6,930 cases.

Of 1,265 U-Net candidates with D > 4 px in Wei, only 83 matched raw reference neighbours. Every one of those 83 lost support, as the inequality requires. Enforcing distinct predictions added four supported cases that independent nearest-distance checks missed. Another 167 reachable losses did not exceed the cutoff. The implication is conditional and one-way. It says nothing about an atom physically disappearing. These are elementary geometric results.

## Transfer and sensitivity

| Cohort | U-Net comparison | Limit |
|---|---|---|
| ParticleLocSeg development | 1,152 inputs from 96 parents | Chose development comparators only |
| ParticleLocSeg evaluation | 4,848 inputs from 404 parents. Contraction gained 3.74 points. Q found 347 losses versus 366 for distance alone. | Earlier detector scores were known. Keep variants together. |
| ParticleLocSeg experimental | Ten fields, zero contractions and zero lost reference pairs for this U-Net | No opportunity to judge P or Q |
| Wei blur variants | Ten views, 20 contraction checks, one hit | One scene only |
| Sm-BFO | 13 windows, 39 hits versus 40 for absolute change in 89 checks. Q found 26 versus 32 for distance alone in 130 checks. | One composition library with fitted references |

We checked the Sm-BFO coordinate convention on Sm_0_0 only and excluded it from scoring. All 14 registration checks passed. The calibration field favoured subtracting one pixel from both coordinates. We used the whole central 640 × 640 window for detection and the central 512 × 512 for pair selection. All 41 qualifying error increases came from the five windows at 7% Sm. Across zero, half-pixel and one-pixel origin adjustments, contraction found 36, 39 and 39 cases. The source material does not establish 13 independent specimens.

Separately, we shifted reference *lengths* by −0.25 and +0.25 px while keeping assignments fixed. The primary Wei advantage moved to −2.80 and +2.11 points. The Sm-BFO hit count moved to 5 and 63. These are hypothetical perturbations, not measured error bars. Pair identity, annotation coverage and accuracy all matter.

## What would change the decision?

First ask a microscopist to select their target sites on fresh fields without our rankings. Record their tolerance in physical units. Obtain an independent, calibrated reference with uncertainty small enough to resolve that tolerance. Preserve specimen, acquisition and repeated-field identifiers. Establish separation from training data before testing. If separation cannot be documented, describe the result as transfer with uncertain overlap.

Use new development material to estimate how many independent specimens and errors we need for a meaningful comparison. Check that the attainable margin and event count can meet the target before committing the test set. Freeze a comparison with absolute change, geometry alone and a method that also uses raw pixel evidence. Match review time, account for unresolvable cases, and analyse at specimen level. A successful demonstration needs independent outcomes and a practically useful gain. The [blank collection sheet](Prospective.csv) contains no measurements. No fresh operator study, hardware validation or publication claim follows from these runs.

[Reproduction guide and sources](README.md) · [Executed notebook](Pair%20review.ipynb) · [Decision record](reviews/Final%20decision.md)
