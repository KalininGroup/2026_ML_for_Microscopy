# 1.24 tracking on the first field

**Keep the prior verdict.** The automated tracker finds two extended spatial tracks and a late two-setting feature. Assignment remains best of these trace controls. The 0.0049771 nA target failed. The return ranking reverses. Neither repeatability nor spatial agreement identifies a physical defect across scans.

Open [evidence.html](evidence.html) offline. Select trace, return at trace positions, or independent return refit. Select a spatial track to inspect disk versus background and both readings' half-range. The default transform is asinh(current / 0.01 nA), approximately linear near zero. [iv.csv](iv.csv) contains native axis-0 and axis-1 locations, signed detector strengths, paired displacement, individual readings, means and half-ranges. Only accepted rows have currents. Split lines at every gap using the segment number. Half-ranges describe two measurements only. These gates measure detection support, distinct from the earlier photometric usability screen. Its 22 settings per historical site remain unchanged.

## Measurements

Mean absolute difference between repeats of disk minus annulus current, nA. Disk radius 5 px, ring 12 through 20 px, bilinear sampling of unfiltered maps. Matched rows use the same pairs for all methods. Full rows charge both raw readings for an unavailable pair. No replacement enters a curve. Extra IDs have no corresponding historical control and are reported separately.

| Channel | Pairs | Automatic | Assignment | Raw | Local |
|---|---:|---:|---:|---:|---:|
| Trace, observed | 45 | .103018 | .090205 | .105735 | .098980 |
| Trace, full | 82 | .056698 | .049771 | .058189 | .054572 |
| Return at trace positions, observed | 45 | .088655 | .094911 | .093081 | .124663 |
| Return at trace positions, full | 82 | .048857 | .052371 | .051286 | .068753 |
| Return refit, observed | 32 | .116797 | .141157 | .129372 | .138799 |
| Return refit, full | 82 | .046378 | .056087 | .051286 | .055280 |

- Historical 0 maps to automatic 1, with 24 pairs from +2.0 to +0.2 and −0.1 to −0.5 V. Historical 1 maps to automatic 0 with 21 pairs from +2.0 to +0.5, at +0.3 and from −0.2 to −0.5 V. Automatic 2 is separate at −1.9 and −2.0 V, with contrasts −.004177 and −.011048 nA. It is not proof of a third distinct physical site.
- For historical 0 and 1, full trace changes versus assignment are +.006481 and +.007373 nA, versus raw −.004511 and +.001529, versus local −.012399 and +.016650. Observed changes versus assignment are +.011205 and +.014651. On 31 of the earlier 33 shared links the automatic mean is .101740 versus .088583 assignment. Replacing missing links with assignment gives .056802 over 82. Even charging zero for 37 rejected links gives .056534, above assignment.
- Full trace minus assignment is +.006927 [−.001166, +.021230], versus raw −.001491 [−.008774, +.004831]. Brackets are descriptive 95% resampling intervals from 5000 circular samples of five-setting blocks, both sites together. Single exposed field and data-dependent support. At +1.9 V on historical 0, the automatic disk changes by −.111 and background by −.610, leaving .499. Assignment changes by −.457 and −.607, leaving .151. This cancellation explains the largest loss without establishing which location is correct.
- All 40 adjacent two-setting omissions leave trace worse than assignment on both supports. On full trace 38 of 40 favor automatic over raw, only 2 favor it over local. Omitting +1.8 and +1.9 V gives automatic .050992, assignment .046879, raw .046749, local .048897. Historical raw still beats assignment there. See [omission_summary.csv](omission_summary.csv) and [omissions.csv.gz](omissions.csv.gz) for all 23071 nonempty comparisons across widths 1 to 40. These omit measured links without retraining.
- Full return refit minus assignment is −.009709 [−.026114, +.000107]. Restricting to the same 31 settings-by-site observed in both fits, trace .148190 versus .129503 assignment, return fixed .127299 versus .135894, return refit .120503 versus .145694. The return shares acquisition artifacts. Global geometry matching finds 70 joint positions within four pixels out of 95 trace observations. The independent return split trace 1 into columns 1 and 2. A secondary scan-wise match within six pixels finds 17 more, giving 87/95 within four pixels, all 87 same sign. The split remains in the main comparison.

## What was frozen

[READY](READY) covers the single [candidate.py](candidate.py) file on mini at 01:08:36 CET. The predictor requires NumPy, SciPy and OpenCV. The predictor takes adjacent paired native maps and returns locations and validity with one column per spatial hypothesis. No bias values, known count, coordinates or fixed reference. Invalid points are NaN. No edits after freeze.

Median stripe removal and Gaussian differences produce signed peaks. Radial and width screens reject lines and halos. A quadratic estimate refines each location. Masked disjoint tiles vote on translation. When successive registrations have support, temporal texture subtraction also needs signed evidence in the individual scan. Repeat pairing allows absent counterparts. Sparse minimum-cost matching across all settings finds nonbranching paths with gap and displacement costs, no jumps over competing nearby observations and no unregistered links across more than eight setting steps. Columns can reacquire a location after a gap. A gap always breaks evidence for physical continuity. Signed strengths are robust peak-to-noise ratios, not calibrated probabilities. No independent translation passed on any of 81 trace transitions, including a supplementary 30 px mask check of height, deflection, Z sensor and current. This leaves drift unknown.

Synthetic cases are local diagnostics only. Three fresh seeds after freeze produced 237/237 visible gap-case and 288/288 textured positions within four pixels and no tracks on noise. With split segment labels, abrupt jumps gave 216/216 within four pixels plus two extra observations crossing a break. Nearby decoys gave 130/144, including one fragmented track. A separate sustained 8 px overlapping decoy reduced correct localization to 24/48. In-place replacement with identical images is indistinguishable by construction. See [synthetic.csv](synthetic.csv), [stress1.log](stress1.log) and the [independent validation](../validation/README.md).

## Replay

From this folder, verify the frozen predictor, current curves, trace and return scores and contiguous omissions with the Python standard library.

```sh
shasum -c READY
python3 check.py
python3 ../validation/check.py
```

To regenerate [evidence.html](evidence.html), run `python3 viewer.py`. For a full replay use a fresh copy. Set `PRIOR` to the earlier first-field directory containing the arrays, manifest and historical measurements. [measure.py](measure.py) checks the input hashes. The Karla CPU run used NumPy 2.5.5, SciPy 1.18.1 and OpenCV 5.1.0.

```sh
set -eu
export PRIOR="$HOME/Documents/mic3-20261216-233848/124"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for script in smoke auxiliary measure scores diagnostics replay
do
    python3 "$script.py"
done
python3 stress.py candidate
```

After inference, historical and predicted columns are matched one-to-one at a median distance below 15 px. Inspect [links](links.csv), [scores](scores.csv), [rejection costs](rejection_costs.csv), [cross-channel matches](crosscheck.csv), [background cancellation](cancellation.csv) and [drift](drift.csv). Hillclimb 0.8.2 reproduced all four full trace scores twice from exported contrasts. The second field stayed reserved. No official scoring was used.
