# 1.13 · Segment force spectroscopy maps

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L220-L232) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Frane](../../team/FRANE.md) · P1 · medium effort · Negative

Divide a spatial grid of force curves into regions and estimate how many materials are present.

[Baseline](../../tasks/1.13/baseline) · [Solutions](../../tasks/1.13/solutions) · [Research](../../tasks/1.13/research) · [nanosurf notes](../../shared/nanosurf/BASELINE.md)

**Local evidence** · Four clusters, silhouette 0.577 and direction ARI 0.397. Rank scaling reduced both to 0.214 and 0.164.

One-sided clipping also lost on both criteria. A separate two-cluster smoothing experiment reached ARI 0.540 but sacrificed separation. Different cluster counts prevent a direct comparison. Edge weighting improved direction agreement in all six replay blocks. Agreement between directions does not establish material identity. Independent local replay (synthetic diagnostic). Plain spatial clustering beat boundary adaptation on all 12 maps. Independent synthetic check. Alignment increased shifted agreement from 0.364 to 0.783 but failed the cluster separation requirement. Independent synthetic check. Registration raised direction agreement on shifted maps from 0.183 to 0.399. Aligned Potts reached 0.745 and won on all 12 shifted maps. Two spurious line shifts also reduced agreement at zero lag. Independent synthetic check. Direction agreement on shifted maps was 0.6350 versus 0.6852 for aligned Potts. Conservative shifts lost on every shifted map and reduced agreement on one zero-lag map. Independent synthetic replay. Shift confirmation reduced agreement from 0.751269 to 0.744605. Five shifted maps lost and seven tied. Every map with zero shift tied alignment. Synthetic replay. The shift veto tied alignment at 0.720293 agreement but lost separation on all 12 maps. Review 119 found no false zero-lag shifts, but the buffer discarded 105 of 321 real shifts. The paired gain remained uncertain.

Last review [04](../../archive/swarm/karla-reports/reviews/04.md) · negative.

## Scoring

Compare cluster separation by silhouette and agreement between scan directions by adjusted Rand index (ARI). Neither metric establishes material identity.

## Data and access

The Nanosurf package example contains one 100 × 100 SBS-PS raster with 150 samples per curve in both directions. The original polymer folder and material labels are unavailable.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-13) · [Submission checklist](../../SUBMISSION.md)

From nanosurf with the package example installed, run python3 t113_segment.py. For the reviewed comparison keep four clusters, seed 0, ten starts and the same 4,000 forward sites.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.13 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Compare direction agreement at fixed cluster counts before selecting the count.
2. Test spatial smoothing against a shuffled-map control without changing the feature scale.
3. Check region boundaries against independent material references if a second specimen becomes available.

## Delivery requirements

Provide a segmentation script, region map and a defensible estimate of material count with uncertainty.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
