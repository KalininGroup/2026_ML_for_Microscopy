# The new scores on the two cases where the evidence score failed

Rohitdutt Pujari · challenge 1.18 · [protocol](PROTOCOL.md) hashed before any of these scores was computed on the test data ([lock](protocol.lock.json))

[ensemble-118](../ensemble-118/README.md) showed that the combined score (filter-bank spread plus the evidence score) ranks measurable spacings better on repeated scans. Two earlier failures of the evidence score had not been repeated with it. This study repeats both, with the same candidates, truth and bars as before.

**Result.** One registered rule was met and two were missed.

- **Cutoff losses, missed twice.** With the starter run at a cutoff of 0.55, the combined score cleared 48.5% of the spurious spacings lost to the cutoff, fewer than the evidence score (64.0%). A second rule that also reads the networks cleared 72.2%. The bar was 80%.
- **Interior spacings of the ten experimental frames, met.** The combined score ranks the 306 interior spacings 9.9% better than the starter's confidence, with an interval that excludes zero. Its lead over the evidence score alone is 5.8% with an interval that includes zero.

## A. Cutoff losses on repeated scans

The candidates are those of the [stress test](../repeat-118/stress/README.md): 7,137 spacings on the 17 sealed Zhang blocks whose endpoint was lost to the raised cutoff, 5,908 real and 1,229 spurious. The run checks every row against the stored stress rows. Each rule keeps a spacing at or above a threshold fixed on blocks 1 and 2 (the 1st percentile of the real cutoff losses there). The bar is at least 95% of real spacings kept and 80% of spurious ones cleared, with lower interval ends of 90% and 70%.

| Rule at its development threshold | Real kept | Spurious cleared | ROC area | Bar met |
|---|---:|---:|---:|---|
| Evidence score (the earlier result) | 5,848 of 5,908 (99.0%) | 786 of 1,229 (64.0%, 59.5 to 68.0) | 0.957 | no |
| **A1** Combined score as shipped | 5,823 (98.6%) | 596 (48.5%, 45.2 to 51.3) | 0.878 | no |
| **A2** Any of three | 5,817 (98.5%) | 887 (72.2%, 68.0 to 76.6) | 0.967 | no |
| Lowest network height alone | 5,837 (98.8%) | 809 (65.8%, 60.4 to 70.8) | 0.918 | no |
| Length deviation alone | 5,819 (98.5%) | 572 (46.5%, 43.0 to 50.3) | 0.813 | no |
| Filter-bank spread alone | 5,866 (99.3%) | 320 (26.0%, 23.6 to 28.3) | 0.766 | no |

Intervals are 95%, from 10,000 resamples of the blocks.

**A1.** The combined score does worse here than the evidence score it contains, by 15.5 points (13.3 to 17.5). The filter-bank spread says how much a spacing moves with the filter width. That helps order spacings that survive smoothing and says little about whether a peak lost to the cutoff was a column.

**A2.** The any-of-three rule clears a spacing when any one of three label-free readings is very low: the evidence score, the lowest height of the peak across the five networks, or the difference between the spacing and the frame's median spacing. It clears 8.2 points more than the evidence score (6.1 to 10.6) and keeps 0.5 points fewer real spacings. It still misses the bar, on both the share (72.2% against 80%) and the lower end (68.0% against 70%). The failure is not closed.

On the second series (five frames, 194 real and 132 spurious cutoff losses, no rule): the evidence score cleared 73.5%, the combined score 33.3% and the any-of-three rule 84.8% (75.6 to 92.1) with all 194 real spacings kept.

## B. Interior spacings of the ten experimental frames

Rows, fitted references and loss are those of [ranking-frames-118](../ranking-frames-118/README.md); the run checks every row. Interior means both raw endpoints are at least one median column spacing from the image edge, which removes the border effect found there. All 306 interior spacings are matched to references, so this is ranking by precision only. The combined score uses the tables fixed on Zhang blocks 1 and 2 and nothing was refitted.

| Ranking | Mean error over all coverages (px) | Combined minus this ranking | Rule |
|---|---:|---|---|
| No ranking | 0.221 | | |
| Distance to the border | 0.244 | −29.3% (−0.105 to −0.030 px) | met |
| Cutoff margin | 0.194 | −11.2% (−0.035 to −0.005 px) | met |
| **Lower endpoint confidence (registered baseline)** | 0.192 | **−9.9% (−0.039 to −0.001 px)** | **met** |
| Evidence score | 0.183 | −5.8% (−0.022 to +0.002 px) | inconclusive |
| Lowest network height | 0.180 | | |
| Filter-bank spread | 0.177 | | |
| **Combined score** | **0.173** | | |
| Perfect ranking | 0.085 | | |

Intervals are 95%, from 10,000 resamples of the ten frames. The upper end of the registered interval is close to zero (−0.0013 px), and the absolute gain is about 0.02 px on a mean error of 0.19 px. Every figure is agreement with fitted references.

On all 471 measurable spacings, border included (no rule): the combined score is at 0.306 px, the same as the evidence score (0.307), and the distance to the border alone does better (0.254), as before.

## What this adds

- A ranking of spacing precision on experimental particle images that holds once the border is removed, for the score as shipped, with no refitting. It is small.
- A clear negative: the combined score should not be used to decide whether a spacing lost to the cutoff was real. The evidence score is better for that, and adding the network's lowest peak height and the spacing length helps, but not enough to meet the bar set for it.

## Limits

- Candidates of A exist only at a cutoff of 0.55, which is not the starter's setting. This was the sixth use of the sealed blocks; the new scores had not been computed on these candidates before.
- The any-of-three rule was put together on the pilot after the shipped score did poorly there. The protocol records that and the forecast of a miss.
- The bar of A counts shares of real and of spurious candidates. It does not say how many kept candidates are real.
- Ten frames of one data set, fitted references, and networks trained on synthetic images from the same record.
- No deviation from the protocol.

## Reproduce

`python verify.py` rebuilds every number here from the stored rows with NumPy and SciPy. The runs themselves need the two repeated-scan series, PyTorch and the network weights of ensemble-118: `python score118.py pilot`, `run`, `ten`, then `python tally.py`.
