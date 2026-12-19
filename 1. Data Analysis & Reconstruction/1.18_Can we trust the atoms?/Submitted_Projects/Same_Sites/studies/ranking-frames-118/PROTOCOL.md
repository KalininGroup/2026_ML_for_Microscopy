# Protocol: the ranking test on the ten experimental frames

17 December 2026, written and hashed before any score in this study was computed on these frames. Rohitdutt Pujari, challenge 1.18.

## Question

On the ten experimental frames the shipped warning tool warned on all 53 spacings that changed, so as a yes-or-no warning it separated nothing. Does a continuous score still rank the spacings that stay measurable after the starter's smoothing, so that rejecting the lowest-ranked first lowers the error of what is kept? [ranking-118](../ranking-118/README.md) asked this on repeated scans. This study repeats it on the frames where the warnings failed.

## What was seen before this was written

- The ten frames have been scored many times for other outcomes: detection, measurable spacings, the cutoff sweep, the shipped tool's warnings and the recovery rule.
- The evidence score had not been computed on these frames. A search of the repository finds it only in repeat-118 and ranking-118, on the two repeated-scan series.
- One check was run before the lock and involves no score: the detections used here reproduce the archived counts (514 reference spacings, 482 measurable raw, 455 after smoothing, 56 and 51 extra detections). The frames are 128 by 128 px.
- The results of ranking-118 were known: evidence beat the lower endpoint confidence and missed the rule against the cutoff margin.

## Data and labels

The ten ParticleLocSeg experimental frames with fitted reference positions, read from `identity/inputs/experimental`. The starter's raw and smoothed detections come from `trust118.detect`, unchanged.

- The unit is a raw nearest-neighbour spacing longer than 1 px, as in ranking-118. This is a spacing between detections, so the count differs from the 482 reference spacings of the earlier studies.
- A raw detection is matched to the fitted reference columns with the starter's matching, 2 px, one to one. A spacing is **real** if both endpoints are matched, and **false** otherwise.
- "False" here means "not in the fitted reference". The references are fits and may omit real columns. This truth is weaker than the repeated-scan truth of ranking-118, and every result is agreement with fitted references.
- A spacing is **measurable** if both raw endpoints have a partner within 1 px in the starter's smoothed detections, and **lost** otherwise. Lost spacings are counted by kind and reported separately. They do not enter the curves.
- **Error**: the absolute difference between the smoothed spacing and the distance between the two matched reference columns, in pixels. The data set records no pixel size.
- **Loss**: the error capped at 2 px. A false spacing takes 2 px.

## Scores

Computed from the raw frame and the starter's output. Higher means more trusted. Signs and settings are those of ranking-118. Nothing is refitted and nothing is chosen on these frames.

- **Primary: evidence**, column width 3.0 px as fixed on the Zhang development blocks.
- **Baseline 1: lower endpoint confidence**, the baseline the challenge lead named.
- **Baseline 2: cutoff margin**, clipped to −0.25 to 1.75.
- **Shipped tool score**, the continuous score behind the warnings. Reported with intervals and no rule.
- **Evidence with a scaled width**, reported with intervals and no rule. The width 3.0 px was fixed where the median real spacing was 18.08 px. The columns in these frames may differ in size. The scaled width is 3.0 × (median raw nearest-neighbour distance of the frame) / 18.08. This rule uses no labels and is fixed here.

## Curve and summary

As in ranking-118, imported from `rank118.py`: all measurable spacings pooled and ranked once, ties broken by a fixed shuffle (seed 118), the mean loss of the top k for every k, and the mean of that curve (AURC, px). Also the loss at 50% and 80% retained and the gain, (no ranking − score) / (no ranking − oracle).

## Primary outcome

Evidence against the lower endpoint confidence on all measurable spacings, with 10,000 resamples of the ten frames (seed 118) for the 95% interval of the paired difference in AURC.

- **Met**: evidence is lower by at least 5% of the baseline's AURC and the interval excludes zero.
- **Inconclusive**: lower by at least 5%, interval includes zero.
- **Not met**: otherwise.

Ten frames of one data set give wide intervals. An inconclusive outcome is expected to be possible and will be reported as such.

## Secondary outcomes

1. The same three-way rule against the cutoff margin.
2. Real spacings only, loss capped at 2 px as in the locked code of ranking-118. Evidence is said to rank precision only if its gain is at least 0.10 and the lower end of its interval is above zero.
3. Caps of 1 and 3 px.
4. The shipped tool score and the scaled-width evidence against both baselines, no rule.
5. Counts of measurable and lost spacings by kind.

## Limits fixed in advance

Not blind: the frames are familiar and the hypothesis follows a known result. One data set, ten frames, 128 px wide. No pixel size. Fitted references. The frames are scored once; `run.py` checks the lock and the archived counts first.
