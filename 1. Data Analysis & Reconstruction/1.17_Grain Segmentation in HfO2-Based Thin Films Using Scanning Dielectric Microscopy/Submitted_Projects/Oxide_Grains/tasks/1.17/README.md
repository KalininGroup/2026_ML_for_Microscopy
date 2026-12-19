# 1.17 · Segment grains in oxide films

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L278-L291) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Frane](../../team/FRANE.md) · P2 · high effort · Negative

Identify individual grains and compare size distributions across three oxide compositions.

[Baseline](../../tasks/1.17/baseline) · [Solutions](../../tasks/1.17/solutions) · [Data](../../tasks/1.17/data) · [Research](../../tasks/1.17/research) · [data-access-a notes](../../shared/data-access-a/BASELINE.md)

**Local evidence** · No stability wins across nine fields. Grain accuracy remains unknown.

Height-only segmentation counted about 205 to 223 grains per field. Similar counts on randomized images undermine that interpretation. Independent replay reproduced the masks but found no reliable benefit from adding dielectric contrast. Synthetic partition error fell from 0.183 to 0.121 against unaligned fusion. The alignment undid the generator shift. An exploratory grain-size distribution check worsened against height alone. On 24 synthetic fields, guarded fusion lowered partition error from 0.2335 to 0.1928. It lost on all eight weak-streak fields. Independent synthetic check. Partition loss fell from 0.191726 to 0.170552 but weak streaks regressed. Retain the control. Independent synthetic check. Expansion changed nine pixels. Partitioning worsened on all eight high-noise fields. Independent synthetic check. Partition loss fell from 0.256440 for height to 0.254229. The paired interval included zero and diameter accuracy regressed against curvature. Independent synthetic check. Mean count error fell from 11.25 to 8.71 grains and diameter distance fell from 1.336 to 1.141 px. Partition loss increased from 0.23983 to 0.24193. Independent synthetic replay. Combined pruning and splitting reduced grain count error from 10.875 to 8.208 but raised partition error from 0.237124 to 0.238355. Pruning alone scored 0.236494. Pruning at high noise and ridge checks at low noise passed synthetic replay. Each had failed an earlier panel. Shared contrast slightly reduced synthetic partition loss versus pruning. Counts and diameters worsened versus ridge at both noise levels.

Last review [28](../../archive/swarm/karla-reports/reviews/28.md) · blocked or inconclusive.

## Scoring

No official numeric score or reference outlines are available. The local test measures boundary stability under scale changes.

## Data and access

The release lists 36 Park TIFFs across HZO, HfO₂ and ZrO₂. It supplies surface potential in place of deflection and lacks processing labels and independent outlines.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-17) · [Submission checklist](../../SUBMISSION.md)

Use park.py to read calibrated values from tag 50434. The seg117.py loader contains a machine-specific import path that needs local resolution. Review 28 records the matched masks and scale tests.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.17 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Obtain independent outlines and confirm the available channel labels.
2. Compare height alone with aligned dielectric amplitude and phase against those outlines.
3. Check grain-size distributions against randomized controls by film and position.

## Delivery requirements

Provide masks, channel comparisons and size distributions with uncertainty. Processing effects need metadata.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
