# Repeated scans as the truth: which dropped spacings are real?

17 December 2026 · Rohitdutt Pujari · challenge 1.18 · [Protocol](PROTOCOL.md), hashed before any sealed frame was scored

**A score computed from one raw image separates real spacings from spurious ones when the truth comes from repeated scans.** On 17 sealed blocks of a 500-frame SrTiO₃ series, it kept 1,364 of 1,386 real spacings (98.4%) and cleared 13,118 of 13,517 spurious ones (97.0%). The registered bar was 95% and 80%, with lower interval ends of 90% and 70%. It passes. The bar and the thresholds were set after a pilot on two blocks of the same field of view, where the score already ranked at 0.99. On a second series from another group, not analysed by this study before the protocol was hashed, it kept all 199 real spacings and cleared 98.0% of 2,400 spurious ones.

The simple cutoff margin does nearly as well. The evidence score clears 4.3 points more on the first series, short of the 5 points the protocol asked for, so it is not called better than the margin.

**Two follow-up experiments are in [stress](stress/README.md).** The 95% and 80% bar is also met at match radii of 1.5 and 3 px with no excluded band. Radii in between were not run, and at 1.5 px most kept candidates are spurious. With the cutoff raised to create cutoff losses, a spacing that returns when filtering first was real 98% of the time, and the evidence score failed its bar.

**Two checks made afterwards limit what this means.** Every real spacing here still cleared the 0.25 cutoff after smoothing by the margin test, so none counts as a cutoff loss and the study says nothing about cutoff losses. The saved rows do not record how far each site moved, so the cause of each loss is inferred from that margin. And a worst-case bound that counts every candidate with an endpoint 2 to 3 px from a column as real would fail the bar. Both are set out [below](#checks-made-after-the-result).

## Why this study exists

Two earlier attempts scored per-spacing warnings against fitted reference labels. On the ten experimental frames there were 53 candidates, and no score separated real from spurious among them with an interval that excluded chance. A rule cannot be validated on 53 spacings with fitted labels.

Repetition gives a truth that needs no labels. A real column appears again when the same area is scanned again. Here a column is real if it sits on the crystal lattice in the registered mean of 20 other frames. A raw spacing is real if both endpoints are real columns.

## What was tested

Candidates are raw nearest-neighbour spacings where the starter's smoothing leaves an endpoint without a partner. For each one the evidence score compares three least-squares fits on the raw image around the pair: no column, one column, and two columns at the raw sites. A high score means the image supports two columns. It is a local model comparison in the spirit of the maximum a posteriori rule of [Fatermans, Van Aert and den Dekker](https://doi.org/10.1016/j.ultramic.2019.02.003). It is not their rule, and with correlated scan noise it is a ranking score, not a probability.

Every threshold was set on two pilot blocks (frames 25 to 74) as the 1st percentile of the score among real pilot spacings, then frozen in [pilot.json](pilot.json). Column widths of 2.5, 3.0 and 3.5 px were tried on the pilot before 3.0 was fixed; the pilot ranking barely moved between them.

## Zhang et al., 17 sealed blocks, 85 test frames

14,903 candidates, 1,386 real (9.3%). Intervals for the evidence score, from 10,000 resamples of blocks: real kept 97.7 to 99.1%, spurious cleared 96.5 to 97.6%.

| Rule | Real spacings kept | Spurious spacings cleared | Share of kept that are spurious |
|---|---:|---:|---:|
| Evidence score | 1364 of 1386 (98.4%) | 13118 of 13517 (97.0%) | 23% |
| Cutoff margin | 1380 of 1386 (99.6%) | 12540 of 13517 (92.8%) | 41% |
| Pair length | 1345 of 1386 (97.0%) | 12276 of 13517 (90.8%) | 48% |
| Raw confidence | 1362 of 1386 (98.3%) | 10527 of 13517 (77.9%) | 69% |
| Tool score, pilot threshold | 1314 of 1386 (94.8%) | 9023 of 13517 (66.8%) | 77% |
| Shipped tool, shipped threshold | 1386 of 1386 (100.0%) | 1248 of 13517 (9.2%) | 90% |
| Evidence score at zero | 1379 of 1386 (99.5%) | 6316 of 13517 (46.7%) | 84% |
| Keep everything | 1386 of 1386 (100.0%) | 0 of 13517 (0.0%) | 91% |

Area under the curve: evidence 0.990, pair length 0.980, cutoff margin 0.977, raw confidence 0.946, tool score 0.936.

By the registered rule the evidence score is better than the tool score, raw confidence and pair length. It is not better than the cutoff margin (4.3 points, interval 3.6 to 4.9).

**The shipped tool's fixed threshold does not travel.** It keeps every real spacing and clears 9% of the spurious ones here. Its score ranks well (0.936). The threshold, fitted on synthetic images, is in the wrong place for this acquisition.

All 17 blocks passed the gates: 20 reference frames and 5 test frames registered in each, and every lattice node was confirmed. 9,436 of 24,339 candidates had an endpoint in the edge margin or in the 2 to 3 px band and were left out.

## Vasudevan and Duscher, one block, 5 test frames

2,599 candidates, 199 real (7.7%). 748 of 778 lattice nodes were confirmed. The thresholds are the ones from the Zhang pilot. One block, so no pass or fail.

| Rule | Real spacings kept | Spurious spacings cleared | Share of kept that are spurious |
|---|---:|---:|---:|
| Evidence score | 199 of 199 (100.0%) | 2353 of 2400 (98.0%) | 19% |
| Cutoff margin | 199 of 199 (100.0%) | 2284 of 2400 (95.2%) | 37% |
| Pair length | 197 of 199 (99.0%) | 2235 of 2400 (93.1%) | 46% |
| Raw confidence | 186 of 199 (93.5%) | 2292 of 2400 (95.5%) | 37% |
| Tool score, pilot threshold | 108 of 199 (54.3%) | 2357 of 2400 (98.2%) | 28% |
| Shipped tool, shipped threshold | 199 of 199 (100.0%) | 1783 of 2400 (74.3%) | 76% |
| Evidence score at zero | 199 of 199 (100.0%) | 1371 of 2400 (57.1%) | 84% |
| Keep everything | 199 of 199 (100.0%) | 0 of 2400 (0.0%) | 92% |

The tool score at the Zhang pilot threshold keeps only 108 of 199 real spacings here. The evidence score and the cutoff margin keep all of them with the same thresholds.

## Checks made after the result

These are post hoc and sit in [posthoc.json](posthoc.json). They do not change the registered verdict. They change how far it reaches.

**Why candidates were left out.** Of 24,339 Zhang candidates, 5,094 had an endpoint in the edge margin and 4,342 had an endpoint 2 to 3 px from a column. That band was declared ambiguous in advance. The evidence score keeps 1,571 of them and clears 2,771.

| If every band candidate is counted as | Real kept | Spurious cleared |
|---|---:|---:|
| left out (registered) | 98.4% | 97.0% |
| spurious | 98.4% | 89.0% |
| real | 51.2% | 97.0% |

Counted as spurious, the result still clears the bar. Counted as real, it does not: the score rejects most detections that sit 2 to 3 px off a column. Those are likely real columns located badly in a noisy frame, and whether such a spacing should be trusted is a judgement the truth here cannot make. On the second series the same bounds are 48.1% kept if all 578 band candidates are real, and 92.5% cleared if all are spurious.

**What kind of loss this is.** All 1,386 real Zhang spacings, and all 199 on the second series, were bright enough to pass the 0.25 cutoff after smoothing (median margin +0.27). They count as changed because smoothing moved a site by more than the 1 px link. Filtering first returned no endpoint in either series, in 28,181 candidates. So this study validates the rejection of noise peaks in bulk crystal. It does not test the cutoff losses that the ten experimental frames show, and those remain unvalidated.

## What this does and does not show

It shows that label-free warnings can work on experimental images: on two bulk SrTiO₃ series from two groups, a single-image score decides which changed spacings to keep with few errors.

It does not show the same for other specimens.

- Both series are perfect bulk crystal. Real spacings have one length, which is why pair length alone clears 91%. A defect, an interface or a particle edge is not tested, and the ten frames that defeated the earlier warnings are particles on a support.
- Every real spacing here still cleared the cutoff after smoothing by the margin test, so cutoff losses are not tested.
- The 25 frames of a block are registered in sequence before the five test frames are set aside. Test frames do not enter the mean image, but their shifts carry into the alignment of the reference frames after them.
- "Evidence score at zero" keeps scores strictly above zero. 4,119 spurious Zhang candidates score exactly zero, so with zero included it would clear 16.3%, not 46.7%.
- The comparison of column widths 2.5, 3.0 and 3.5 px on the pilot was not saved. Raw confidence is missing from the per-block ranking table that the protocol asked for.
- The protocol lock lists this study's own files. It does not pin `trust-118/trust118.py`, `tool118.py`, `repair.json` or the starter finder, which the scripts import.
- Most spurious spacings here are a noise peak next to a real column. That is an easier negative than a real column that a fitted reference left out.
- One field of view per series. The candidates are noise replicates of the same few hundred columns.
- Truth is the lattice. A real column off the lattice would count as spurious.
- Thresholds come from the same acquisition as the Zhang test blocks. The second series is the only check of transfer, and it is one block.
- Starter finder only. The Zhang frames are resampled from 21.76 to 15.625 pm per pixel.
- The earlier acquisition check ran the starter on 100 of the Zhang frames for another question. Per-spacing warnings had not been scored on either series.

Nothing in `trust-118` or `app-118` changed because of this study.

## Reproduce

Offline, NumPy only, from saved rows:

```
python -E -B verify.py
```

It checks the protocol lock and the output hashes and rebuilds `results.json` byte for byte.

From the images (NumPy and SciPy). Making `stack.npy` also needs `h5py`. Set `ZHANG118` to a folder with `S2_2.ser` and `S2.emi` from [Zhang et al.](https://doi.org/10.18126/1H93-N56I), and `VASUDEVAN118` to a folder with `stack.npy` made by `uncertainty/prepare_stack.py` from `STO-stack.h5` of [Vasudevan and Duscher](https://zenodo.org/records/8190744), CC BY 4.0. Both files are checked by SHA-256.

```
python -E -B pilot.py
python -E -B run.py
python -E -B analyze.py
python -E -B posthoc.py
```
