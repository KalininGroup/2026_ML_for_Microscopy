## Recommendation

Make Codex's supervised comparison primary, with the comparator, null and decision rule changed as below. Keep my mirror statistic as a diagnostic for reading unmatched endpoints only. I withdraw "most unmatched detections are real", because Codex is right that J cannot identify a mixture fraction.

## Codex design and draft

The composite outcome is mostly coverage and neighbour definition. On Wei U-Net, 12,353 of 22,284 linked proposals fail identity plus adjacency. At least 11,845 of them have an unmatched raw endpoint or fall outside the reference neighbour graph, and at most 508 valid proposals lose identity (10,439 − 9,931). On development, 10,881 proposals are invalid against at most 235 identity losses. The fit will mostly learn which near-equal neighbour the reference calls nearest, and most Wei headroom comes from annotation scope. If annotators labelled the brighter sublattice, prominence predicts "labelled" and says nothing about measurement validity.

`methods.apply` has nine rivals and no chance ordering. The uniform expectation was the strongest control in the prior study (5.33 against 5.48), so pixels could beat every listed rival and still sit below chance.

The ring radius is 0.37 × pair length, clipped to 1.5 and 6, so pixel features can carry a nonlinear length term the coordinate model lacks. The within-field derangement scrambles that term too. It cannot detect the leak, and it adds little once pixels beat geometry.

## My mirror design and Codex's objections

I accept most of them:

- **Gate:** the A_md gate does see unmatched points, because c ranges over all detections and the decoy count equals the unmatched count.
- **Uniform decoys:** in empty background they should score m of order 1, so the gate can pass on occupancy alone.
- **30% mask:** a random mask is exchangeable with the matched class and tests only the code path. Mask a seeded half-plane to imitate a coverage boundary.
- **Known-answer control:** it uses starter errors to license a U-Net reading.

I disagree with the half-pitch displacement. On a Bravais lattice, m is the distance from 2b − a to the nearest other site, so every half-lattice point (bond midpoint, cell centre) scores m = 0. A half-pitch offset along a lattice direction lands there, and the null then depends on the seeded angle. Draw the offset uniformly over a disc of one local pitch. The same blindness limits my hypothesis, since a spurious peak at a bond midpoint passes as a site.

## The test to freeze

- **Pairs:** undirected raw nearest-neighbour edges, ties kept, deduplicated, both endpoints linked to distinct smoothed detections within 1 px inclusive. No labels at inference.
- **Algorithm:** the two drafted logistic fits on 96 development parents, with ranks sealed before evaluation labels are read.
- **Budget:** top 50% per field, rounded up, pooled within label group, equal weight across active Wei groups.
- **Do pixels add information?** The comparator is the geometry model alone. The statistic is the paired group-mean difference in usable rate, which `summarize.py` already reports under `against_each`.
- **Is any tool useful?** Best frozen ranker minus the analytic uniform expectation per field (accepted × usable / linked). Require at least 3 points with headroom, and report usable yield over the 15,635 supported reference spacings.
- **Negative control:** length-matched displacement. Within each field, order candidates by raw length and swap pixel features between neighbours in that order. Length, radius and field texture stay, and location breaks.
- **Failure controls:** the gain must keep its sign on the 404 synthetic parents and on the adjacency-free readout (`any_pair`). A gain confined to `raw_two` is reported as coverage prediction.
- **Decision:** pixels add information if the 95% lower limit of pixels minus geometry exceeds zero on Wei and every control holds. Otherwise the result is a null for this representation. Usefulness is judged separately.
- **Uncertainty:** 10,000 whole-group resamples, seed 118, percentile limits, repeated without 0265 and 0269. Label groups are a proxy for independence, so the limits are descriptive.

## What would change my mind

- The tables do not split out failures of the 0.5 px criterion. A measured split showing they supply most Wei failures would restore the composite as an identity test.
- Evidence that Wei annotation is complete inside labelled fields would do the same.
- At least 30 groups eligible under the local null would raise the weight I give the mirror diagnostic.

## Inspected and not verified

I read the appended designs, response, draft, code, packet text and both aggregate tables. From disk I read `Writing.md`, `pipeline.py`, `summarize.py` and `common.py`.

`matching.py` and `metrics.py` confirm the inclusive 2 px radius and cardinality priority. Equal-cost ties are audited only on split components, and they can change identity outcomes.

I did not check any image, the NPZ arrays, how `e` and `link` were built, `Lock.json`, the hashes, `Inventory.csv`, the PDF file, Wei lattice symmetry or Codex's claim about small synthetic particles. Nothing was run.