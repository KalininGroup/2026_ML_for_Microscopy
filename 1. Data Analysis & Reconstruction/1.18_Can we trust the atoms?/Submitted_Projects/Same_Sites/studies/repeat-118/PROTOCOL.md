# Protocol: do label-free warnings find unreliable spacings when the truth comes from repeated scans?

17 December 2026, written and hashed before any sealed frame was scored. Rohitdutt Pujari, challenge 1.18.

## Question

When smoothing drops an endpoint of a raw nearest-neighbour spacing, can a score computed from the single raw image tell a real spacing from a spurious one? Two earlier attempts scored this against fitted reference labels. On the ten experimental frames there were 53 candidates and the scores ranked no better than chance. Here the truth comes from repetition: a column is real if it stands on the crystal lattice in the registered mean of 20 other frames of the same area.

## What has already been seen

- Zhang et al. series S2_2, 500 HAADF frames of SrTiO₃. The acquisition check in this repository ran the starter and a U-Net on 100 of these frames and scored an error radius. Per-spacing warnings were never scored on them.
- Blocks 1 and 2 (frames 25 to 74) are the pilot for this study. I looked at their images, class balance and ranking quality, and set every threshold from them. [pilot.json](pilot.json) holds what was seen. In the pilot the evidence score ranked real above spurious with an area under the curve of 0.989 and 0.991, the shipped tool 0.978 and 0.944, the cutoff margin 0.988 and 0.956, and pair length 0.979 and 0.975.
- Frames 0 to 24 were used once to look at drift and one frame by eye. Block 0 is excluded: the earlier study found a 177 px alignment step in it.
- Vasudevan and Duscher, 25 HAADF frames of SrTiO₃. Earlier studies here used the stack for other questions. Nothing in this study has been run on it.

## Data

- Zhang: `S2_2.ser` and `S2.emi`, SHA-256 checked in code, resampled from 21.76 pm to 15.625 pm per pixel on a 352 × 352 grid with cubic interpolation, as in the acquisition check. Twenty blocks of 25 consecutive frames.
- Vasudevan and Duscher: `STO-stack.h5`, converted by `uncertainty/prepare_stack.py`, SHA-256 of both files checked. 512 × 512 at 15.625 pm per pixel. One block of 25 frames.
- In each block the test frames are positions 2, 7, 12, 17 and 22. The other 20 are reference frames.

## Truth

1. Register frames in a block by cross-correlation, each onto the last kept frame, searched within 6 px. A frame whose best match sits on the edge of that window is dropped.
2. Average the registered reference frames. Smooth with a 1.5 px Gaussian and take local maxima in a 9 × 9 window with no height cutoff.
3. Fit an affine lattice to the brighter half of the maxima. Lattice nodes are the corner sites and the cell-centre sites. A node is confirmed if a maximum lies within 3 px.
4. In a test frame, a raw detection is real if it lies within 2 px of a confirmed column and is the nearest detection to it. A detection between 2 and 3 px, within the edge margin (8 px plus the largest shift), or near an unconfirmed node is excluded. Every other detection is spurious.
5. A raw spacing is real if its two endpoints are real and sit on different columns.

No step uses the starter's 0.25 cutoff or the test frame's own smoothed image.

## Candidates

Raw nearest-neighbour spacings longer than 1 px where the starter's smoothing leaves at least one endpoint without a partner, as in `trust118.py`. Candidates with an excluded endpoint are dropped and counted.

## Scores

- **Evidence**: on the window around the pair in the percentile-scaled raw image, least squares fits of a plane alone, a plane with one Gaussian column whose centre is searched along the segment, and a plane with two columns at the raw sites. Column width 3.0 px, amplitudes not below zero. The score is the smaller of two log ratios of residual sums: two columns against none (less a penalty of 2 ln n) and two columns against one. Scan noise is correlated, so this is a ranking score. It is a local model comparison in the spirit of Fatermans, Van Aert and den Dekker (2019) and is not their rule.
- **Comparisons**: the shipped tool score, the cutoff margin, the smaller raw confidence, and the pair length. Also the shipped tool at its shipped threshold, and warning on everything.
- **Thresholds**: for each score, the 1st percentile among real pilot spacings. They are in [pilot.json](pilot.json) and do not change.

## Gates

A block is scored if at least 15 reference frames and 3 test frames register and at least 95% of lattice nodes are confirmed. Other blocks are listed and left out. If fewer than 10 of Zhang blocks 3 to 19 pass, or the pooled share of real candidates is below 5% or above 95%, the study is reported as not testable.

## Primary outcome

Zhang blocks 3 to 19, pooled. For the evidence score at its pilot threshold:

- share of real spacings kept, and
- share of spurious spacings cleared.

The warnings **pass** if 95% or more of real spacings are kept and 80% or more of spurious ones are cleared, and the lower ends of the 95% intervals are at least 90% and 70%. Intervals come from 10,000 resamples of blocks, seed 118.

## Secondary outcomes

1. The same two shares for each comparison score at its pilot threshold. The evidence score is called better than a comparison if it clears at least 5 points more spurious spacings, the interval of the paired difference excludes zero, and it keeps no more than 1 point fewer real spacings.
2. Area under the curve for every score, per block and pooled.
3. The shipped tool at its shipped threshold.
4. The evidence score at zero.
5. The Vasudevan and Duscher stack, with the same thresholds. One block, so it is reported as counts with an interval from resampling its test frames and carries no pass or fail.

## Limits known in advance

- One field of view per series. The same few hundred columns are imaged again and again, so the candidates are noise replicates of one bulk structure.
- A perfect crystal. Real spacings have one length here, which is why pair length is a comparison. A defect, an interface or a particle edge is not tested.
- Truth is the lattice. A real column off the lattice would be counted as spurious.
- Thresholds come from the same acquisition as the Zhang test blocks.
- The Zhang frames are resampled, which changes the noise correlation.
- Starter finder only, HAADF only, SrTiO₃ only.

## Reporting

Report the primary outcome whichever way it falls, every gate result, every excluded block, and the comparisons that beat the evidence score. Nothing in `trust-118` or `app-118` changes because of this study.
