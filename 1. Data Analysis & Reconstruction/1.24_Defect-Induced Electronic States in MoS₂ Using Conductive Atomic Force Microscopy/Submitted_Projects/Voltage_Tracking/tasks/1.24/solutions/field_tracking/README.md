# 1.24 | First-field tracking round

**Keep the prior verdict.** The two sites can be measured conditionally at 22 of 41 settings each. Physical identity remains unresolved. Assignment has the lowest primary repeat error. Its edge over raw still reverses when +1.8 and +1.9 V are omitted. No reserved field was used.

## Integration

Open the [maps](evidence/maps-small.png) and [current curves](evidence/iv-small.png). Selected tables live in [evidence](evidence/). Full maps and motion arrays are generated during replay. Use `iv.csv` with `usable == 1` for curves. Group by track and split at rejected settings. Each row has both readings, mean and repeat half-range for disk, background and contrast in nA. These bars describe two readings only. Never interpolate across rejected settings. `ranges.csv` has contiguous runs. Both tracks reject −2.0 through −0.6 V, −0.1 through +0.1 V and +0.5 V.

Load `maps.npz` with NumPy. V is descending. Scan pairs run from 24/25 to 104/105. Axis 0 is displayed vertically, axis 1 horizontally, zero based, original Igor array order. Pixel pitch 86/255 nm. The display is smoothed, the quantitative arrays are unfiltered.
- `usable[j,k]` marks voltage j and site k. `patch_nA[j,k,i]` gives a 41×41 original-current patch centered on the subpixel estimate for repeat i. Rejected patches are NaN.
- `mean_trace_nA[j]` gives a 256×256 two-repeat mean after common translation to the reference frame. Only settings passing both tracks have numeric maps. Unsupported edges are NaN. Local residuals remain. Use the patches for photometry.
- `track_yx[j,i,k]` and `common_shift_yx[j,i]` are native coordinates and mean displacement from `reference_yx`. To resample onto reference coordinates, sample the native map at reference plus displacement. Weak estimates are still present for audit. `coordinates.csv` records every method, original and fallback positions, return peak distance and forward/reverse disagreement.

## Measurements

Mean absolute difference between repeats of disk current minus surrounding annulus, nA. Lower is better for repeatability. All 82 links are charged. The shared 33 are the intersection of prior local and assignment passes with native phase support. Those masks depend on measurements, so their results are descriptive. The physical return pass is shown both at fixed trace coordinates and with all methods independently refitted using the same seeds. The return pass shares acquisition artifacts. Forward and reverse refer to processing the same voltage sequence in either order. There is no separate reverse sweep in this test.

| Method | Trace 82 | Trace 33 | Return fixed 82 | Return refit 82 | Return refit 33 |
|---|---:|---:|---:|---:|---:|
| Raw | .058189 | .099934 | .051286 | .051286 | .099522 |
| Phase | .098118 | .135201 | .108944 | .100814 | .202483 |
| Bounded phase | .072357 | .135201 | .072257 | .088034 | .196868 |
| Local | .054572 | .106514 | .068753 | .055280 | .096110 |
| Assignment, either order | .049771 | .083258 | .052371 | .056087 | .104246 |
| Forward | .054773 | .092235 | .050461 | .049218 | .092801 |
| Reverse | .054438 | .091513 | .050464 | .049331 | .092844 |
| Rigid only | .055071 | .093910 | .050722 | .049975 | .095604 |
| **Fusion, frozen primary** | **.054627** | **.091890** | **.050460** | **.049244** | **.092826** |

Phase left valid aperture support on trace scans 73 and 84 for track 0. Raw replaces those individual readings. On 80 native links the phase score is .100500 versus fusion .055975. The refitted return has 79 native links. All other primary trace methods support all 82. Inherited photometric flags pass 54 fusion, 53 assignment and 34 local links. Additional geometry, directional and return tests reduce fusion to 44. On those 44 fusion averages .100924 and assignment .091896. The 10× target .004977 was missed.

## Why the result is inconclusive

Paired deltas are fusion minus control. Brackets give descriptive 95% block bootstrap intervals from 5,000 circular samples of five adjacent voltages with both sites kept together. Only one exposed field is available. The analysis plan was locked after inspecting image characteristics, before the comparisons. The physical return refit and substitute test are supplementary.

- Full versus assignment +.004856 [−.001059, +.014856], 40 wins and 42 losses. Shared +.008633 [−.004040, +.033599], 15 wins and 18 losses. Full effects for sites 0 and 1 are +.008731 and +.000982. Shared effects are +.017385 and −.000667. All 40 two-setting omissions leave the full result worse than assignment. The largest regression was +.331569 at +1.9 V, site 0. There, the background difference was about −.606 for both methods. The disk difference was −.124 for fusion and −.457 for assignment, so the latter cancelled more of the background change. This explains the score gap without establishing the correct location.
- Full versus raw −.003562 [−.014482, +.003656], 37 wins and 45 losses. Removing +1.8 and +1.9 V together leaves raw .046749, assignment .046879 and fusion .049721. Historical assignment still has 37 wins, 44 losses and one tie on the full comparison with raw. Do not select by the pooled mean.
- Return refit versus assignment −.006843 [−.020010, +.000957] full, −.011419 [−.023861, −.001285] shared. Different rankings by pass and support prevent a general claim.
- The return detector yielded 107 strong landmarks across 164 scan-site positions. Fusion was within four pixels on 100, assignment 96, raw 77. A trace-only geometry screen retained 90 positions. All 90 agreed with the separately refitted return within four pixels, median .794 px. Return channel correlation was inspected during exploration. This is a consistency check on a related channel.
- On known synthetic motion 426/429 visible positions were within four pixels, median .519 px. The geometry gate retained 282/429 and accepted 0/63 missing positions. Fresh seed 991124 gave 142/143 within four pixels, median .507 px, versus assignment 139/143. It retained 96/143 and accepted 0/21 missing positions. The clean cases dominate accepted coverage. All deliberate nearby single-site decoy cases were rejected. In a separate counterexample, both spots were coherently replaced by copies after the halfway point. **16/16 substitute links passed the full checks.** The method cannot establish physical persistence when a pair is replaced together. This does not imply substitution occurred in the real field.

## Replay

Run in a fresh copy. The scripts write outputs to the current directory. Use NumPy, SciPy, OpenCV, matplotlib, igor2 and Pillow. Place the 82 original scans in `dl_merced/`. The public-facing input manifest uses relative filenames. The original freeze lists the hash of the machine-specific manifest, so check that entry against the original on the mini and the seven scripts and plan here.

```sh
grep -v '  inputs.sha256$' freeze.sha256 | shasum -a 256 -c -
shasum -a 256 -c inputs.sha256
python3 test_tracking.py
python3 ingest.py inputs.sha256
python3 measure.py
python3 -c 'from compare import read, run; run(read("links.csv"))'
python3 synthetic.py synthetic.csv 12401 12402 12403
python3 synthetic.py replay_synthetic.csv 991124
python3 return_check.py
python3 challenge.py
python3 maps.py
python3 summarize.py synthetic.csv replay_synthetic.csv
python3 check_exports.py
```

The comparison command recomputes the statistics from the new links. For the additional historical parity check, replace it with `python3 compare.py PATH_TO_1.24 PATH_TO_1.24-r5` using the archived results on Karla. The second field remains reserved.
