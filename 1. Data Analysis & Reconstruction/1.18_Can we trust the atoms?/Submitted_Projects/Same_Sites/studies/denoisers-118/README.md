# Do other denoisers keep the measurements?

16 December 2026 · Same Sites 6ae30d9 · Private · An addition to the archived record

The [challenge](https://github.com/DL4EM/michack3-trustworthy-atoms) suggests comparing denoisers. The archived study tested one. This runs a median filter and a Wiener filter through the same fixed finder, with a control for the order of scaling and filtering. The [protocol](PROTOCOL.md) was [hashed](protocol.lock.json) before any detection was produced. Settings were fixed in advance and nothing was tuned.

**Result.** Neither filter keeps measurements better than Gaussian smoothing. The control turned up something else: on the ten experimental frames, 19 of the 32 spacings that the archived Gaussian arm loses are measurable when the image is filtered before the finder scales it. The other 13 are lost in both orders, and the filtered-first order loses no others. The spacing error is the same either way.

## The order of scaling and filtering

The archived arm calls the finder with σ = 1. The [finder](../pairs/evidence/Learned/starter_fast.py) scales the raw image to its 1st and 99th percentiles, filters the scaled image and keeps local maxima above 0.25. Peaks are lowered by the filter while the cutoff stays on the unfiltered scale. Filtering first and scaling afterwards puts the 0.25 cutoff on the filtered image.

| Ten experimental frames | Measurable of 514 | Lost against raw | Gained | Error on shared pairs (px) |
|---|---:|---:|---:|---:|
| Raw | 482 | | | 0.372 |
| Gaussian, archived order | 455 | 32 | 5 | 0.222 |
| Gaussian, filtered first | 474 | 13 | 5 | 0.222 |

The error column uses the 442 pairs measurable in all five arms. The archived study used the 450 pairs shared by raw and its Gaussian arm, which gives 0.374 for raw. The archived counts are reproduced exactly: 482, 455, 450 shared, 32 lost, 5 gained, 0.374 and 0.222 px. So the archived finding stands for the pipeline as the starter ships it. Part of it belongs to the cutoff and not to smoothing. On the 404 synthetic parents the filtered-first arm also measures more spacings, 7.6 more per parent [6.4, 8.9]. On Wei the two orders are nearly the same, 17,947 against 17,945.

## All arms

Shared-pair error uses the pairs measurable in every arm. Yield is the share of images with F1 of at least 0.8. Precision, recall and position error for each arm are in [results.json](results.json).

**404 held-out synthetic parents**, 4,848 images, 212,064 reference spacings, 156,243 shared.

| Arm | F1 | Yield | Missing | Extra | Measurable | Lost | Gained | Shared error (px) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 0.829 | 0.726 | 22,334 | 91,441 | 182,518 | | | 0.611 |
| Gaussian, archived | 0.956 | 0.974 | 22,454 | 2,995 | 185,249 | 11,951 | 14,682 | 0.364 |
| Gaussian, filtered first | 0.959 | 0.973 | 18,671 | 5,113 | 188,323 | 9,703 | 15,508 | 0.364 |
| Median 3×3 | 0.927 | 0.882 | 20,446 | 23,360 | 186,930 | 12,567 | 16,979 | 0.459 |
| Wiener 5×5 | 0.919 | 0.917 | 33,901 | 12,410 | 170,901 | 16,870 | 5,253 | 0.630 |

**Ten experimental frames**, 514 reference spacings, 442 shared. Every arm has a yield of 1.

| Arm | F1 | Missing | Extra | Measurable | Lost | Gained | Shared error (px) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | 0.944 | 25 | 56 | 482 | | | 0.372 |
| Gaussian, archived | 0.927 | 51 | 51 | 455 | 32 | 5 | 0.222 |
| Gaussian, filtered first | 0.939 | 36 | 51 | 474 | 13 | 5 | 0.222 |
| Median 3×3 | 0.938 | 36 | 52 | 471 | 12 | 1 | 0.268 |
| Wiener 5×5 | 0.942 | 32 | 51 | 475 | 15 | 8 | 0.382 |

**Wei**, 94 images, 27,804 reference spacings, 9,739 shared.

| Arm | F1 | Yield | Measurable | Lost | Gained | Shared error (px) |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 0.286 | 0.202 | 12,378 | | | 0.809 |
| Gaussian, archived | 0.583 | 0.436 | 17,947 | 945 | 6,514 | 0.467 |
| Gaussian, filtered first | 0.591 | 0.447 | 17,945 | 947 | 6,514 | 0.467 |
| Median 3×3 | 0.461 | 0.330 | 16,234 | 1,634 | 5,490 | 0.596 |
| Wiener 5×5 | 0.612 | 0.447 | 17,652 | 1,528 | 6,802 | 0.477 |

## The registered rule

A denoiser keeps measurements better than Gaussian if it measures more spacings per parent than the filtered-first Gaussian and its error on shared pairs is not worse by more than 0.02 px.

| On the synthetic parents | Measurable per parent | Error difference (px) | Rule |
|---|---:|---:|---|
| Median against Gaussian | −3.45 [−6.01, −0.64] | +0.093 [+0.091, +0.095] | not met |
| Wiener against Gaussian | −43.12 [−46.27, −40.12] | +0.262 [+0.257, +0.267] | not met |
| Gaussian, filtered first, against raw | +14.37 [+11.94, +16.91] | −0.246 [−0.249, −0.242] | met |
| Median against raw | +10.92 [+9.14, +12.82] | −0.153 [−0.156, −0.150] | met |
| Wiener against raw | −28.75 [−33.07, −24.67] | +0.015 [+0.012, +0.018] | not met |

On the ten frames no arm measures more spacings than raw, and the intervals are wide. Median and both Gaussian orders lower the error there; Wiener does not. On Wei, Wiener is level with Gaussian (error −0.046 [−0.088, +0.007], count difference inside the noise) and the median is worse. Wiener's result therefore reverses between the synthetic parents and Wei.

Every arm that lowers the error still loses spacings that raw could measure: 12 to 32 on the ten frames. The trade the archived study describes is not special to the Gaussian.

## Limits

- Starter finder only. The U-Net weights are not in the repo.
- One fixed setting per filter. A wider median or another Wiener window might behave differently.
- Synthetic columns are procedural. References on experimental images are fitted or annotated positions.
- The filtered-first control was planned as a control. Its effect on the ten frames was not predicted, and ten frames give wide intervals: 0.8 fewer spacings per frame than raw, interval −1.8 to +0.6.
- `scipy.signal.wiener` pads with zeros. On a perfectly flat test image that produced five edge detections with confidence near 0.99. No cohort image failed or was dropped. A count made after scoring shows the border is not what costs Wiener its spacings on the synthetic parents: 519 of its 16,870 lost spacings have an endpoint within 3 px of the border, about 3%, against 8% of all reference spacings ([posthoc.json](posthoc.json)).
- Confidence is not compared between arms. Filtering inflates the starter's noise estimate.
- The [trust tool](../trust-118/README.md) was fitted on drops from the archived Gaussian arm. It has not been checked on the other arms.

## Run

```
python -E -B detect.py    # images only, opens no reference
python -E -B score.py     # checks the archived counts, then scores
python -E -B posthoc.py   # counts added after scoring
python -E -B verify.py    # hashes and byte-for-byte reproduction
```

NumPy and SciPy only, on CPU.
