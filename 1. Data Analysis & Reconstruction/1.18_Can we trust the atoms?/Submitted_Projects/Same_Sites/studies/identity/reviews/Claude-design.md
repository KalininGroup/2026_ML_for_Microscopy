# Do unmatched detections sit on the lattice?

## What the earlier results assume

Identity exists only through labels. `study/score.py:22` counts a pair only when both smoothed links are assigned the same reference sites, and `study/sources.py:59` scores raw and smoothed lists against the reference separately. "Unsupported" therefore mixes detector error with annotation gaps, and 747 of 992 Wei warnings landed there. On synthetic development scenes with exact truth, 49,052 reference edges had both ends matched, yet only 38,539 appeared among the 49,420 raw U-Net nearest-neighbour edges, so a fifth were lost to graph definition alone. The 0.5 px harm rule assumes the reference resolves 0.5 px, but a ±0.25 px length shift moved Sm-BFO hits from 5 to 63.

## Hypothesis and rival

Most unmatched U-Net detections on Wei are real lattice sites outside annotation coverage, so their adjacent spacings are as self-consistent as those of matched detections. The rival: they are spurious or mislocalised peaks and behave like points dropped at random.

## Algorithm

Inputs: archived point lists, archived 2 px assignments, frame sizes. Labels only set each detection's class.

1. For each raw detection b, take its nearest neighbour a (lowest index on ties) and the mirror target t = 2b − a. Let c be the detection nearest t, excluding a and b. The residual is m = |c − t| / |b − a|, the mismatch between two adjacent spacings relative to pitch. Drop and count any b whose t leaves the frame.
2. Draw one decoy per unmatched detection, uniform in the frame, seeded by SHA-256 of `118/dataset/image`, and compute m against the same list.
3. Per label group, pool fields and compute two AUCs on m: matched against decoy (A_md) and unmatched against decoy (A_ud). Report J = (A_ud − 0.5)/(A_md − 0.5). J near 1 means unmatched detections look like columns; near 0, like decoys.

## Unit, eligibility, budget

The unit is the Wei label group: 64 groups, 94 fields, 0144 kept, 0145 to 0154 reported apart as one scene. A group is eligible with at least 30 matched and 30 unmatched residuals and A_md ≥ 0.9. The last gate removes structures the mirror test cannot handle and never looks at unmatched points. Every class gets the same lists, the same parameter-free statistic and equal decoy counts, in one pass.

## Controls

Known answer: synthetic truth is complete, so unmatched starter detections on the 404 evaluation parents are true errors. Median parent J must be at most 0.2.

Regression: class the U-Net detections matched to a seeded 30% of synthetic truth as unmatched. J must be at least 0.8.

Negative control: score half the decoys as "unmatched" against the other half. The interval for J must include 0.

## Decision and stop rules

If any control fails, stop and make no Wei claim. If fewer than 30 groups are eligible, report inconclusive. Otherwise take the median J across groups with a 95% interval from 10,000 whole-group resamples, seed 118. A lower bound above 0.6 supports coverage: Wei F1 and the 747 warnings mostly measure annotation scope, and those spacings are unscorable. An upper bound below 0.4 supports spurious peaks and the hypothesis fails. Anything between is mixed; report per-group J and stop. The verdict must survive removing 0265 and 0269. Secondary readout: the same J for smoothed detections that are unmatched with no raw link within 1 px.

A symmetric artefact on a lattice position would pass, so a pass means "lattice site" until raw-pixel contrast confirms it.

## What I used

The embedded packet text and three files: `score.py`, `Protocol.md`, `sources.py`. `matching.py` was not at the study root, so the matcher's inclusive radius and maximum-cardinality rule are unverified. So are `geometry.near_pairs`, the pixels, the NPZ arrays, the Wei hash, the PDF and whether the synthetic lattices are centrosymmetric. Nothing was run.