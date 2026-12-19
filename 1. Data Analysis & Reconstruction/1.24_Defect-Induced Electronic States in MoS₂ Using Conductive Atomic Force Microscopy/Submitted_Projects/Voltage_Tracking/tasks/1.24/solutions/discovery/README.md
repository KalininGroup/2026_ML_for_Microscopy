# 1.24 automatic discovery, first field only

Frozen 2026-12-17 01:09:55 CET. Check `shasum -a 256 -c READY`. Import `predict` or `discover` from `candidate.py`. NumPy and SciPy are the only dependencies. Both functions take adjacent repeat pairs of current maps in nA, shape (2B,256,256). They return float yx (2B,K,2) in native array order and boolean valid (2B,K). A column is one inferred spatial track. Unsupported entries are NaN. K can be zero. No filesystem reads, calibration labels, fixed reference, selected voltages or known seeds enter inference.

`positions.npz` contains yx and valid. `links.csv` includes the scan pair, voltage, proposed ID, two positions, native disk current, background, contrast in nA and comparison values. Empty measurements are rejections. Never use the raw fallback as a discovered position. The acceptance flag denotes geometric support only. Keep the prior usability and physical identity verdicts.

## First field

Both proposals matched the two earlier reference locations, no extras or unmatched references. Median positions were (166.96,164.73) and (69.36,83.68), 0.27 and 1.47 px from prior raw positions. Assignment of columns to the archive used one global minimum-distance match with a 20 px limit after prediction. The archive is a comparison set without independent defect labels.

- Column 0 retained 25/41 settings, +2.0 through +0.2 V, −0.1 through −0.5 V and −2.0 V.
- Column 1 retained 23/41, +2.0 through +0.5 V, +0.3 and +0.2 V, −0.1 through −0.5 V.
- The detector covered 43/44 previously usable pairs. It missed column 1 at +0.4 V. It additionally proposed +0.5 and −0.1 V on both tracks and −2.0 V on column 0. Those five additions lack the earlier full checks.

Mean absolute difference between repeats of disk minus annulus current, nA. Disk radius 5 px, annulus radii 12 through 20 px. All 246 archived control errors replayed exactly. Discovery has no measurement for 34 rejected pairs. For the all-pairs row only, charge the full raw error on rejections.

| Support | Pairs | Discovery | Assignment | Raw | Local |
|---|---:|---:|---:|---:|---:|
| Accepted | 48 | .094338 | .084634 | .099139 | .092872 |
| Accepted and prior shared | 32 | .096044 | .085826 | .103046 | .109815 |
| Rejected | 34 | unavailable | .000552 | .000378 | .000503 |
| All, raw fallback | 82 | .055379 | .049771 | .058189 | .054572 |

The accepted mask depends on trace features. Rejection disproportionately removes near-zero signal. No ranking is conclusive on this field. On the accepted subset discovery beat assignment 18 times and lost 30. The mean difference was +.009704 nA, with a descriptive 95% interval [−.001038, +.027884]. Removing each consecutive pair of voltages in turn left assignment ahead on average in every replay. The direction against raw and local changed across omissions. See `scores.csv`, `effects.csv` and `uncertainty.csv`. The latter resamples five consecutive voltages in circular blocks, both tracks together, 5,000 draws, fixed predictions.

Archived return landmarks provide a related-channel check. Discovery was within four pixels on 94/96 matched positions, median distance 1.113 px. Assignment reached 93, raw 75 and local 86. Charging all 11 unsupported landmarks as misses gives 94/107 for discovery versus 96/107 assignment. See `landmarks.csv`. The return pass shares acquisition artifacts. The previous permanent coherent replacement example still accepts 16/16 replacement links. Current evidence cannot prove physical persistence.

## Discovery and checks

Remove column and row medians independently per scan. Estimate broad spatial background with an 11 px Gaussian, check each local peak against its surrounding directional samples and require same-polarity support in both repeats. Estimate common motion from robust differences between matched pair centers across nearby settings. Reject short abrupt reversals and cluster the corrected observations. A site requires strong support at 18% of settings rounded up, at least two when possible. Nearby alternatives require simultaneous evidence. Output uses each scan's own centroid. No amplitude difference score is optimized. Peaks within 12 pixels of an edge are excluded. Sites closer than 14 pixels in corrected coordinates can merge.

The fixed synthetic loss counts false plus missed visible positions within four pixels after one global column matching per sequence. A misplaced estimate costs one of each. The frozen detector scored 8, with 762/770 correct and zero false detections. Fresh batch 2 scored 6, with 764/770 correct. Both recovered all 20 expected columns and zero columns on each of five negative fixtures. These local fixtures informed development. On previous synthetic seeds the detector recovered 390/429 with two false placements, then 127/143 with one false placement on seed 991124. Historical ungated localization and accepted-only detection have different coverage. See `synthetic.csv`, `prior.txt`, `stress.txt` and `invariance.txt`. Transposing scan axes changed acceptance by six positions. A 10 px interfering spot left eight missed positions. The abrupt temporary substitution was rejected, while permanent replacement remained indistinguishable.

## Replay

Verify the frozen implementation, then run the checks in a fresh copy. The first two synthetic batches use NumPy and SciPy. Their scores are development evidence. The substitution test also needs OpenCV and the earlier field-tracking scripts.

```sh
shasum -a 256 -c READY
python3 test_candidate.py
python3 simulate.py candidate 0
python3 simulate.py candidate 2
python3 score.py candidate0.json candidate2.json
OLD="$(cd ../field_tracking && pwd)" python3 replay.py
```

For the recorded first-field comparison on Karla, set `OLD` to the original run directory containing trace.npy, inputs.sha256, motion.npz and links.csv. In a separate scratch copy, run `python3 compare.py` and then `python3 invariance.py`. The scripts write positions.npz and tables there. File digests tie the scorer to the original inputs. The detector itself reads no prior positions.

[Per-pair measurements](links.csv) · [Controls](scores.csv) · [Omission effects](effects.csv) · [Known-truth fixtures](synthetic.csv)
