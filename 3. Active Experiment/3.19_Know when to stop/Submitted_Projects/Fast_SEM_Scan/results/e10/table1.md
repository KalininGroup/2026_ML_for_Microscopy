# Table 1 (E1): carbide area fraction, leave one specimen out

| Predictor | Macro MAE (pp) | MAE AsCast (pp) | MAE Q980_0h_WC (pp) | MAE Q980_9h_AC (pp) | Macro IoU | Regions within 5 pp | Cost | Cost incl. bse_low first |
|---|---|---|---|---|---|---|---|---|
| starter fitted: training_mean | 14.26 | 17.91 | 8.33 | 16.53 | n/a | 0/12 | 419,430 | 419,430 |
| starter fitted: always_low | 20.06 | 17.66 | 29.61 | 12.90 | 0.446 | 3/12 | 419,430 | 419,430 |
| starter fitted: always_high | 20.97 | 16.71 | 33.72 | 12.48 | 0.497 | 2/12 | 10,905,190 | 10,905,190 |
| starter fitted: random_upgrade | 19.48 | 14.68 | 30.07 | 13.69 | 0.483 | 4/12 | 5,662,310 | 5,662,310 |
| starter fitted: quality_gate | 22.35 | 19.69 | 33.67 | 13.69 | 0.468 | 1/12 | 5,662,310 | 5,662,310 |
| starter otsu: training_mean | 14.26 | 17.91 | 8.33 | 16.53 | n/a | 0/12 | 419,430 | 419,430 |
| starter otsu: always_low | 15.67 | 15.41 | 18.87 | 12.72 | 0.480 | 3/12 | 419,430 | 419,430 |
| starter otsu: always_high | 14.41 | 15.28 | 18.54 | 9.40 | 0.566 | 4/12 | 10,905,190 | 10,905,190 |
| starter otsu: random_upgrade | 14.43 | 14.84 | 19.23 | 9.21 | 0.552 | 5/12 | 5,662,310 | 5,662,310 |
| starter otsu: quality_gate | 15.09 | 15.28 | 18.18 | 11.81 | 0.525 | 3/12 | 5,662,310 | 5,662,310 |
| unet_bse_low (seed 0) | 2.43 | 3.31 | 1.06 | 2.90 | 0.851 | 12/12 | 419,430 | 419,430 |
| unet_bse_high (seed 0) | 0.98 | 0.83 | 0.94 | 1.17 | 0.891 | 12/12 | 10,485,760 | 10,905,190 |
| unet_se_low (seed 0) | 3.25 | 7.08 | 0.70 | 1.99 | 0.808 | 10/12 | 419,430 | 838,861 |
| unet_se_high (seed 0) | 1.97 | 4.22 | 1.02 | 0.65 | 0.875 | 10/12 | 10,485,760 | 10,905,190 |

Forced answer: all 12 regions answered (coverage 1). MAE and IoU are means over the regions of a specimen, then over specimens (the starter's summarize()). Within 5 pp means error <= 5 pp.
U-Net rows: outer models, seed 0; mask = p > 0.5 of the cached mean probability over 8 test-time transforms, standard 1024 crop; one view per row.
Cost: dwell_microseconds_times_registered_crop_pixels (the starter's Replay proxy; not time or dose); mean over regions of a specimen, then specimens. Starter rows already pay for bse_low. U-Net rows: 'Cost' is the single view; a Replay always acquires bse_low first, which gives the last column.
IoU is limited by view-to-label offsets of up to about 20 pixels in some regions.
Macro MAE (pp) over seeds [0, 1, 2], mean (min-max): unet_bse_low 3.09 (2.43-3.60); unet_bse_high 1.18 (0.98-1.29); unet_se_low 5.31 (3.25-6.49); unet_se_high 2.19 (1.97-2.43).
PREREGISTRATION.md sha256 8fa5131b6426421d420442663d35464d21ada5ae94e1df9eed084d64511adc25; evaluated 2026-12-14T19:31:31-05:00 (2026-12-15T00:31:31+00:00 UTC).
