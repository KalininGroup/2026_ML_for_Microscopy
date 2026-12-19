## Test tie margin against weakest confidence

Rank the 22,284 linked Wei U-Net pairs by tie margin and compare with the sealed weakest-confidence ranking at the same per-field budgets.

On the 404 synthetic parents, where labels are complete, 105,527 of 105,678 pixel-model selections had both endpoints matched, yet only 87,975 were reference neighbours. On Wei, 2,266 of 8,173 both-matched selections were not neighbours. I suspect exact nearest-neighbour identity flips between near-equal neighbours.

**Algorithm.** For a linked pair of raw length L, let r be the smaller distance from either endpoint to its nearest raw detection other than its partner, capped at four field pitches. Set m = (r − L)/max(L, 1). Repeat on the linked smoothed points and score by the smaller m. Rank with `methods.ranks`. No fitting, no labels.

**Main diagnostic.** After sealing ranks, compute ρ for each both-matched, non-adjacent selection: reference pair length over the larger reference nearest-neighbour distance of its two sites. Report the share with ρ ≤ 1.10 and the share where a nearer reference site lacks a raw match. For unmatched endpoints, report distance to the nearest reference site in that site's neighbour-distance units, and whether it is already matched.

**Rival explanation.** Detector faults. A missed column makes an edge skip a site, pushing ρ well above 1.10. A satellite peak forms a short isolated pair, so endpoint failures rise with m.

**Strongest control.** Sealed `all_conf` ranks, reselecting the strongest rival per draw.

**Negative control.** Swap m between length-adjacent pairs within each field using `length_swaps`. Short pairs have large relative margins, so this tests margin beyond length.

**Sampling unit.** The repeated-label group: 64 on Wei, three holding 33 of the 94 fields. 10,000 paired whole-group draws, seed 118.

**Decision.** Call the rule useful if it gains at least 3 group-weighted points over `all_conf` with a positive lower interval end, beats the swapped control, and keeps its sign on synthetic parents and without 0265 and 0269. Call adjacency failures mostly definitional if over 60% have ρ ≤ 1.10, with a lower bound above 50%.

**Stop rule.** Score the 96 development parents first. If margin fails to raise adjacency among selections by 3 points over `all_conf`, stop before Wei. One run, no retuning. The label oracle returned 6,685 of 11,162, so within-field ranking can rescue at most 2,092 of the pixel model's 6,569 failures.

**What would change my mind.** High ρ with an unmatched nearer site means missed columns, a recall problem. Endpoint failures rising with m point to split detections.

**Annotation assumptions.** References are approximate and may omit sublattices or regions. The 2 px radius is fixed while Wei pixel sizes span 0.0027 to 0.0438 nm. Exact-nearest adjacency and the 0.5 px tolerance are study choices. A tie-tolerant definition would cut the count without improving any measurement.

**Physical claims.** None. A stable margin means the pairing survives readout jitter, whether or not a column exists.

**Read and unchecked.** I read `common.py`, `mirror.py`, `outcomes.py`, `inputs/wei/index.json`, the first 40 lines of `field-results.csv` and part of the synthetic U-Net block of `metrics.json`; `features.py` and `methods.py` only as pasted. Unchecked: Wei rows in both output files, images, `Lock.json`, notebooks, reviews and the earlier roots. I ran nothing, so the rule is untested. It overlaps `neighbor_ratio` and `neighbor_margin` and is a standard construction.
