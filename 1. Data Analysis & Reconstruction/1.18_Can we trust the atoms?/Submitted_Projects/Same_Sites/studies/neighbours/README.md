# Which neighbour changed?

**A pair can fail even when both detections match the intended sites.** In 94 Wei fields, 2,266 of the earlier pixel model’s selections failed because the matched sites were not nearest neighbours. For 2,093 of them, the reference spacing was within 10% of the distance needed to qualify. A new ranking that preferred well-separated candidates still failed to beat confidence.

[Inspect the examples offline](Inspect.html) · [Executed notebook](Neighbours.ipynb) · [Review every pair](results/wei-unet-pairs.csv) · [Protocol](Protocol.md) · [Geometry](Geometry.md)

![Three raw Wei windows. The gold pair has an unmatched endpoint, a closer site with no raw match, or a closer matched neighbour.](Examples.png)

Download the folder and open `Inspect.html` in a browser. Start with **Neighbour order changed** and switch the reference marks off and on. A red line leads to a closer labelled site. Compare this with **A closer site had no raw match**. The gallery shows 330 examples across seven observed outcomes. Each example is the middle record of its type in that field, in file order. The figure above uses the first eligible field per outcome. All counts below use the full tables.

## What happened to the 5,255 early failures?

The [earlier study](../identity/Report.md) kept 11,162 of the 22,284 linked U-Net pairs. We audited those same selections before comparing new rankings. A proposal stops at its first failed check.

| First failure or success | Pairs | What the coordinates show |
|---|---:|---|
| No nearby label | 2,987 | At least one raw endpoint has no reference within two pixels. |
| One label for two endpoints | 2 | Both endpoints can reach only the same reference. |
| Alternative assignment possible | 0 | No other maximum-cardinality assignment can cover both endpoints of any of the 2,989 unmatched pairs. |
| A closer reference had no raw match | 251 | Removing unmatched reference sites restores the proposed edge. |
| The nearest neighbour changed | 2,015 | Even among matched sites each endpoint has a closer reference neighbour. |
| Filtered assignment changed | 21 | A linked detection failed to retain the original site. |
| Length outside tolerance | 1,293 | Absolute filtered spacing error exceeded 0.5 pixel. |
| All checks passed | 4,593 | The same annotated neighbours survived with error inside the tolerance. |

The first two rows account for all 2,989 failures at endpoint matching. Trying another assignment at the same radius cannot fix these. In 1,168 of those pairs the worse unmatched endpoint lay more than half a local reference spacing away from its closest label. We cannot distinguish a false peak from an incomplete label or a localization error using distances alone.

Of the 2,266 rejections at the neighbour check, **2,015 (88.9%) persisted after we removed all unmatched reference sites**. In the other 251 cases the edge reappeared. One label group accounted for 130 of those 251. Keep the results conditional on this dataset.

## How close were the alternatives?

For each rejected edge, divide the reference pair length by the larger of the two endpoints’ nearest-neighbour distances. A ratio just over one means a small change in distance could alter the decision.

| Allowed relative excess for this diagnostic | Rejections inside the band |
|---|---:|
| 2.5% | 1,150 / 2,266 |
| 5% | 1,761 / 2,266 |
| 10% | 2,093 / 2,266 |

The 10% share was 92.4% when counting pairs, with a 95% resampling interval of 86.9% to 98.9% across whole label groups. Giving equal weight to the 43 groups that contained a neighbour rejection gave 87.9%. Of the 2,093 close cases, 1,927 still failed among matched sites alone. This is a geometric observation. Two nearby distances can correspond to physically different sites.

A second sensitivity uses native pixels. If the nearest-neighbour rule admitted a 0.5 px excess, 1,069 additional returns would meet the remaining identity and length checks without moving a single detection. That is a change in scoring. We kept the strict definition for every method. A large detected gap also has limits. Of 102 selected pairs with two assigned endpoints and a raw margin above eight pixels, 41 failed because a closer competitor was missing. None failed through ordering alone, as the [bound](Geometry.md) predicts.

## Should we change the ranking?

**No.** Every method returned half the linked pairs per field, rounding up. We used the weakest confidence across both reads and endpoints. Our combined rule added the percentile of a geometric margin. Higher margins mean fewer close competitors near at least one endpoint in both reads. An alternative rule gave priority to pairs isolated at both ends.

| Ranking | Usable per 100 returns on Wei, 64 label groups weighted equally |
|---|---:|
| Confidence | 31.06 |
| Earlier pixel model | 30.73 |
| Confidence plus two-read margin, the primary rule | 30.68 |
| Earlier geometry model | 30.46 |
| Confidence plus raw-only margin | 29.68 |
| Confidence plus a margin swapped between similar lengths | 28.82 |
| Mutual margin | 28.77 |
| Two-read margin alone | 27.01 |
| Uniform expectation | 25.74 |

The primary rule trailed confidence by **0.38 percentage points**. Its 95% interval versus confidence ran from −1.40 to +0.69 points. Reselecting the strongest of all comparators in every resample gave −1.66 to +0.36. We required at least +3 points with a positive lower limit. Dropping fields 0265 and 0269 still gave −0.35 points against the strongest comparator.

**The trade-off explains the pooled counts.** Compared with confidence, the combined ranking produced 868 fewer neighbour rejections, but 768 more pairs lacked a raw match. It also had nine fewer identity failures and 92 more length failures. That left a net 17 extra usable pairs (4,548 versus 4,531). Large fields count more in those totals. With equal weight per group, the rule won in 19 groups, tied in 21 and lost in 24.

The mutual rule passed its development screen. It gained 6.77 points on adjacency over confidence across 96 synthetic parents. On Wei, its usable return rate fell 2.29 points below confidence. The combined ranking also changed between domains. It reached 79.62% on 404 synthetic parents, where the margin alone reached 80.08%. Its advantage over the best comparator was +0.66 points on ten experimental ParticleLocSeg fields, with an interval spanning zero. With the starter detector on Wei it lost 2.87 points. [All ten comparisons](results/metrics.json) include the blur series from one scene and five composition groups from the Sm-BFO library.

## What would change the decision?

Keep the detection and spacing questions separate. Ask a microscopist to identify the intended pair or equivalent lattice sites before selecting the measurement. Record a tolerance in physical units. Compare that target with the strict nearest-neighbour rule on independently annotated specimens. The current materials cannot establish whether a near-tie is scientifically interchangeable. The underlying images were already studied, the labels can be incomplete, and repeated-label groups are not verified specimens.

## Reproduce the numbers

From this directory use Python 3.12. Run the first command with the standard library. The other two checks need the same NumPy and SciPy versions as the identity study.

```sh
python -I -B check.py
python -m pip install -r ../identity/requirements.txt
python -I -B direct_check.py
python -I -B replay.py ../../neighbour-replay
```

Choose a new, empty destination path that does not exist. The replay verifies the [local hash record](Lock.json), checks constructed cases, runs the development screen, seals all rankings, opens the archived assignments and compares 17 numerical files. A separate dense-distance calculation matched every classification for all 22,284 linked Wei U-Net pairs. Both checks use the same archived assignments. Neither verifies the physical annotations. The initial local record is dated 15 December 2026 at 18:18 CET. Both detector rankings were sealed before scoring began.

For optional display rebuilds install pandas, matplotlib, nbformat, nbclient and ipykernel in a Python environment with its own python3 kernel. Run `gallery.py`, `figure.py` and `book.py` in order. The notebook reads the scored results. The gallery uses raw [Wei et al.](https://doi.org/10.18126/E73H-3W6N) windows rescaled to local percentiles with coordinate overlays. See [data, credits and limitations](../identity/Data.md) for all sources and [the challenge data guide](../benchmark/evidence/atoms/upstream/data.md) for the stated data terms. Retain the [CC BY 4.0 attribution](https://creativecommons.org/licenses/by/4.0/) for the images.

[Review scope](reviews/Decision.md) · [Per-field counts](results/by-field.csv) · [Group resampling](results/attribution.json) · [Stage totals](results/stages.csv)
