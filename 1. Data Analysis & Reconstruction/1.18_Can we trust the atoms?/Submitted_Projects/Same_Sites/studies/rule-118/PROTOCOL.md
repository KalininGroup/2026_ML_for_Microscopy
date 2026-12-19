# A label-free rule for spacings lost after smoothing · protocol

16 December 2026 · written before any count below was computed · exploratory

Every cohort here has been scored in earlier studies in this repo, so nothing below is a confirmatory test. The evidence study showed that the starter's two orders of operation differ only in where the 0.25 cutoff falls. This study asks whether that fact gives a decision per spacing that needs no labels and no fitted model.

## Rule

For each raw nearest-neighbour pair, using the image only:

1. **Kept.** Both endpoints link to a detection from the starter's pipeline (`predict(x,1,4,0.25)`). Use the smoothed value.
2. **Recovered.** Not kept, and both endpoints link to a detection when the image is filtered first (`predict(gaussian_filter(x,1),0,4,0.25)`). Use that value.
3. **Still lost.** Anything else. Warn and report the raw value as a fallback.

Linking is the trust tool's: mutual nearest neighbour within 1 px. Candidates are the trust tool's: raw pairs longer than 1 px with an endpoint unlinked in the starter's pipeline. A candidate is a failure ("real") by the trust tool's definition: both raw endpoints match reference sites that are nearest neighbours. Counts must reproduce `trust-118/shipped.json` (136,505 / 23,660 synthetic, 93,096 / 1,614 Wei, 53 / 32 experimental) or the run stops.

## Data

Saved raw, starter and filtered-first detections in `denoisers-118/detections`, saved signals in `trust-118/signals`, references in `identity/inputs`. Synthetic 404 held-out parents is primary. The ten experimental frames and the 94 Wei images are transfer. BiFeO3 has no saved filtered-first detections and is left out. No new image is rendered.

## Reported

Per cohort: candidates, failures, and for each class the number of failures and non-failures. The rule's warnings are the still-lost class, compared with warning on everything and with the shipped tool (counts from `shipped.json`): failures needing a fallback, failures resolved without a warning, false alarms. Recovered pairs that are not reference spacings are reported as a cost.

On synthetic, where coordinates are known: absolute spacing error of recovered failures using the filtered-first value against the raw fallback on the same pairs, with kept reference spacings for context. Parent bootstrap, 2,000 resamples, seed 118, for the share of recovered pairs that are failures.

## Threshold control

The starter does not clip after scaling, so filtering first is the starter's own pipeline at a different cutoff. For each image the equivalent cutoff is `t_eq = (lo' + 0.25 (hi' - lo') - lo) / (hi - lo)`, with `lo, hi` the 1st and 99th percentiles of the raw image and `lo', hi'` those of the filtered image. Check: `predict(x,1,4,t_eq)` must return the filtered-first detections exactly, on every image. Report the distribution of `t_eq` per cohort. Then sweep the starter's cutoff over 0.10, 0.15, 0.20, 0.25, 0.30 on synthetic and on the ten frames and report detection precision, recall and the share of reference spacings measurable at each, with the filtered-first point beside them.

## What may be claimed

- If recovered pairs are failures at least 90% of the time on synthetic and on the ten frames, the recovered class can be described as reliable there. Otherwise report the share and claim nothing.
- If the equivalence check passes, say that the smoothing width moves the starter's operating point and that filtering first is one cutoff among many. Do not claim filtering first is better than a tuned cutoff.
- No claim of superiority over the shipped tool without a difference whose parent-bootstrap interval excludes zero, and none at all on the ten frames, which are too few.
