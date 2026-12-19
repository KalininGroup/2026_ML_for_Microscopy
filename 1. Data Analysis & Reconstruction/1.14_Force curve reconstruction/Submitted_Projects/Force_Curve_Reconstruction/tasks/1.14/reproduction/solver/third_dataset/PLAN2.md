# Agent f, Part 2: third dataset (written before any reconstruction error on it, 17 Dec 2026)
"Force Volume AFM-IR", https://zenodo.org/records/15326266, CC BY-NC-ND 4.0. Downloaded by the user in a browser. We publish numbers and the citation only: no data, no pictures of it.

## What the files contain (full curves looked at: check_files.txt, check_reader.txt)
Deflection is really stored, as 4-byte numbers, for every curve: approach, retract, then a surface hold. "Force Data Points: 64" in the header is right only for Fig2. The approach is stored backwards (contact first). The IR pulses run during the hold (5 or 25 ms).

| file | map | samples approach + retract (+ hold) | sample | role |
|---|---|---|---|---|
| FigS5, setpoint -0.1 nm (00031) | 128 x 128, 2.5 um | 256 + 256 (+125) | PS-LDPE | **development**: reader, scoring code |
| FigS5, +0.1 nm (00032) | same area as 00031 | 256 + 256 (+125) | PS-LDPE | scored once, NOT independent of development |
| Fig4, 1493 and 1472 cm-1 (00014, 00015) | 256 x 256, 3 um, same area twice | 512 + 512 (+250) | PS-LDPE | scored once; one area |
| Fig2, 1730 and 1492 cm-1 (00096, 00097) | 256 x 256, 500 nm, same area twice | 64 + 64 (+500) | PS-b-PMMA | scored once; one area |
| Fig1 (00030) | 256 x 256, 400 nm | 512 + 512 (+500) | dPS-b-PMMA | scored once |
| Fig5 (00029) | 256 x 256, 400 nm, other place, same day and probe as Fig1 | 256 + 256 (+500) | dPS-b-PMMA | scored once |
| Fig1 zero scan (00024) | 2048 curves at one spot | 512 + 512 | PMMA | repeat noise only, not a map |
| Fig4 "Quantitative mod" | no force curves | - | - | not used |

So 4 new areas (Fig1, Fig2, Fig4, Fig5), from 3 sample types and 3 cantilevers. Pairs are shown together and count once. Already seen: plots of ten full curves per file, adhesion maps, offsets.

## Curve to rebuild
Approach (turned to time order) followed by retract; the hold is left out. N = 1024, 512 or 128. Forces in nN with the raw offset kept, as the file stores it. Every 2nd row and column for the 256 x 256 maps: 16,384 curves per map. Curves with missing samples (early trigger) are left out and counted; in 00031 the first d approach samples are cut off for all curves, d = 99th percentile of the missing count.
Caveat: the approach is aligned to the trigger, so "every k-th sample" there means counting back from the trigger.

## Points
5, 10 and 25 % of N, evenly spaced, fixed beforehand: 51/102/256 of 1024, 26/51/128 of 512, 6/13/32 of 128. Because 5 % of 1024 is already many points, also the fixed counts 13 and 26 on every map (as in e/).

## Training and methods
50 full curves of the same map on an even grid with random phase, 5 draws (e's recipe and seeds). They are never scored. Nothing else is used: no older maps.
- linear, cubic spline; T2 = mean of the 50 curves x gain + offset, fitted to the kept points.
- **GW (main)**: one Gaussian, even positions, large offset variance (e's `Few`, unchanged).
- A1 unchanged and **W2** of Part 1 (offset-safe A1), own positions, first draw only, up to 51 points (computing time). No criterion, reported as they come.

## Scoring
Curve error (RMS, nN and % of the curve's range), adhesion (far level minus minimum of the retract), adhesion work (area below the far level on the retract, over tip-sample distance from ramp size and spring constant), peak (maximum minus far level). Far level = mean of the last fifth of the retract. Peak means little here (setpoints near zero, and the turning point lies next to a kept point on many grids): reported, no criterion.
Mask (scoring only, uses the full curve): complete curve and adhesion above 20 % of the map median. All-pixel curve error also reported. Two regions per map (k-means on full baseline-corrected curves, for reporting only): both always reported.
Uncertainty: 8 blocks of 16 (sub-sampled) rows, 2,000 resamples, log ratio of medians, worst draw and mean of draws. Compared with repeat noise: zero scan, and the same-area pairs after integer-pixel registration of the adhesion maps (used only if their correlation after the shift is above 0.3).

## Pass criteria (per map, at each of 5, 10, 25 %)
GW passes if, in all 5 draws, its median curve error AND median adhesion error are below linear, and the 95 % range of the ratio (first draw) stays below 1 for both; and its curve error is below T2 (otherwise it only repeats the mean curve). Dataset-level claim "holds here" at a percentage only if all 4 new areas pass (for a pair: both files). Cubic is reported next to it, and I say so wherever cubic or T2 wins. Fixed counts 13 and 26: same rule, reported separately.
Secondary: 50 curves from the first scan of a pair used for the second scan (Fig4 00014 -> 00015, Fig2 00096 -> 00097).

## Procedure
Run score3.py on 00031 only. Repair bugs only, no method changes. Store hashes. Run once on the other six files. All results reported.
What this cannot show: a new lab or new kind of material; points are dropped in software; one map per area.
Thu Dec 17 01:05:32 CET 2026
