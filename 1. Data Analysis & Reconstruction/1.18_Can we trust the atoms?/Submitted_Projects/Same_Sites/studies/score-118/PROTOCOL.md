# Protocol: the new reliability scores on the two cases where the evidence score failed

Rohitdutt Pujari, challenge 1.18. Written and hashed before any score named here was computed on the sealed repeated-scan blocks at the raised cutoff, or on the ten experimental frames. The files of [repeat-118/stress](../repeat-118/stress/PROTOCOL.md), [ranking-frames-118](../ranking-frames-118/PROTOCOL.md) and [ensemble-118](../ensemble-118/PROTOCOL.md) are unchanged and are imported as they are.

## Why

[ensemble-118](../ensemble-118/README.md) met its rule: the combined score (filter-bank spread plus the evidence score) ranks the spacings that stay measurable on repeated scans better than the evidence score. Two earlier tests of the evidence score failed and were never repeated with the new scores:

- **A. Cutoff losses.** With the starter run at a cutoff of 0.55, the evidence score kept 99.0% of the real spacings lost to the cutoff and cleared 64.0% of the spurious ones, against a bar of 80% ([stress](../repeat-118/stress/README.md), experiment A2).
- **B. The ten experimental frames.** The ranking gain there was a border effect. On the 306 interior spacings the evidence score was 4.3% below the starter's confidence, with an interval that includes zero ([ranking-frames-118](../ranking-frames-118/README.md)).

## What has already been seen

- Everything listed in the three parent protocols, and all their results.
- Zhang blocks 3 to 19 and the Vasudevan and Duscher stack have been scored five times before (repeat-118, its stress test, ranking-118, equivalence-118 and ensemble-118). This is their sixth use. The candidates of experiment A and their labels are already stored in the stress study. No filter-bank spread, combined score or network reading has been computed on those candidates.
- The ten frames have been scored many times. The ensemble's detections on them were counted after ensemble-118. No filter-bank spread, combined score or network reading of a spacing has been computed on them.
- The pilot of this study on Zhang blocks 1 and 2, the development blocks: [pilot.json](pilot.json), with its rows in [pilot_rows.json](pilot_rows.json). The shipped combined score cleared 43.7% of the 126 spurious cutoff losses there, below the 54.8% of the evidence score. The lowest member height of the network cleared 54.8%, the length deviation 48.4% and the filter-bank spread 23.8%. The any-of-three rule defined below cleared 69.8%. Positions in the development tables of ensemble-118 are not saturated among cutoff losses (0.1% at the bottom, 0.3% at the top for the spread, none for the evidence).

**Forecast.** A1 is expected to miss. A2 is expected to clear more than the evidence score and may still miss 80%: the evidence score rose from 54.8% in its pilot to 64.0% on the sealed blocks, and the any-of-three rule was put together on the pilot, so its pilot figure is optimistic. Both are run and reported whatever the outcome.

## A. Cutoff losses

Candidates, truth, cutoff (0.55), match radius, ambiguous band and exclusions are those of stress experiment A. [score118.py](score118.py) repeats `stress.frame_a` with the two raw endpoints kept, and the run stops unless every sealed row equals the stored stress row in block, frame, label, cutoff-loss flag and evidence score.

Scores, higher meaning more trusted:

- **Combined**, exactly as ensemble-118 ships it: position of the filter-bank spread plus position of the evidence score in the development tables of `ensemble-118/choice.json`.
- **Any of three**, new and fixed on the pilot. Three label-free readings: the evidence score; the lowest height, over the five networks, of the peak within 2 px of the weaker endpoint (`ens_min`); and minus the absolute difference between the spacing and the median raw nearest-neighbour spacing of its frame (`len_dev`). Each is turned into its position among the 805 real cutoff losses of the pilot. The score is the lowest of the three positions, so a spacing is cleared when any one reading is very low.

Each rule keeps a spacing when its score is at or above the 1st percentile of the real cutoff losses of the pilot. All thresholds and tables are in [frozen.json](frozen.json).

**Rules, on the cutoff losses of the 17 sealed Zhang blocks, each with the bar of stress A2:** at least 95% of real cutoff losses kept and at least 80% of spurious ones cleared, with lower ends of the 95% intervals at or above 90% and 70% (10,000 resamples of blocks, seed 118).

- **A1.** The combined score meets the bar.
- **A2.** The any-of-three rule meets the bar.

Secondary, with intervals and no bar: the paired difference in the share cleared between each rule and the evidence score, each at its own threshold. If A2 clears more than the evidence score and misses the bar, the failure is not closed and is reported as a miss. Also reported: the three readings alone, the filter-bank spread alone, the area under the ROC curve of each, and everything on the Vasudevan and Duscher stack (five frames, no rule).

## B. Interior spacings of the ten frames

Rows, references, loss (error in px capped at 2 px, 2 px for a spacing not in the references) and the curve are those of ranking-frames-118. The run stops unless every row equals the stored row. Interior is defined as in its `border.py`: both raw endpoints at least one median raw column spacing of the frame from the image edge.

The score is the combined score as shipped, with the development tables of Zhang blocks 1 and 2. Nothing is refitted or rescaled. The median column spacing is about 12 px here against 18 px on Zhang, so the two components may not be weighted as they were there; that is part of what is tested.

**Rule B, on the interior measurable spacings, the three-way rule of ranking-frames-118 against the starter's lower endpoint confidence** (10,000 resamples of the ten frames, seed 118):

- **Met**: the area under the loss against coverage curve is lower by at least 5% of the baseline's and the interval of the paired difference excludes zero.
- **Inconclusive**: lower by at least 5%, interval includes zero.
- **Not met**: otherwise.

Secondary, same three-way wording and no claim: against the cutoff margin, the evidence score and the distance to the border. Reported without a rule: the filter-bank spread and `ens_min` alone, and all 471 measurable spacings. If rule B is inconclusive or not met, nothing is claimed for the new score on experimental particle images. If it is met, the claim is agreement with fitted references on ten frames of one data set.

## Limits known in advance

Candidates of A exist only because the cutoff was raised to 0.55; this is not the starter's setting. The networks were trained on synthetic images from the record the ten frames belong to. Ten frames give wide intervals. The bar of A counts shares of real and of spurious candidates and says nothing about how many kept candidates are real.

## Run

`score118.py run` and `score118.py ten`, each once (each refuses to overwrite its output), then `tally.py`. Deviations are listed in the README.
