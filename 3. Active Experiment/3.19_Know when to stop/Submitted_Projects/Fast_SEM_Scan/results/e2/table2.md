# Table 2 (E2): multi-view fusion, leave one specimen out

Outer models, seed 0; forced answer, all 12 regions.

| View set | Macro MAE (pp) | MAE AsCast (pp) | MAE Q980_0h_WC (pp) | MAE Q980_9h_AC (pp) | Mean signed error (pp) | Regions within 5 pp | Pixel-fused regions | Macro IoU | Cost charged | Cost with SE free |
|---|---|---|---|---|---|---|---|---|---|---|
| 1. bse_low | 2.43 | 3.31 | 1.06 | 2.90 | -0.49 | 12/12 | n/a (one view) | 0.851 (12/12) | 1.00 (419,430) | 1.00 (419,430) |
| 2. bse_low+se_low | 1.48 | 1.87 | 0.61 | 1.97 | +0.09 | 12/12 | 12/12 | 0.851 (12/12) | 2.00 (838,861) | 1.00 (419,430) |
| 3. bse_low+bse_high | 1.47 | 1.79 | 0.92 | 1.71 | -0.37 | 12/12 | 12/12 | 0.881 (12/12) | 27.67 (10,905,190) | 27.67 (10,905,190) |
| 4. bse_low+se_low+bse_high | 1.14 | 1.23 | 0.67 | 1.54 | -0.24 | 12/12 | 12/12 | 0.876 (12/12) | 28.67 (11,324,621) | 27.67 (10,905,190) |
| 5. bse_low+se_low+bse_high+se_high | 1.03 | 1.29 | 0.60 | 1.21 | +0.06 | 12/12 | 12/12 | 0.876 (12/12) | 55.33 (21,810,381) | 27.67 (10,905,190) |

Macro MAE (pp) over seeds [0, 1, 2], mean (min-max): 1. bse_low 3.09 (2.43-3.60); 2. bse_low+se_low 3.00 (1.48-4.33); 3. bse_low+bse_high 1.53 (1.47-1.58); 4. bse_low+se_low+bse_high 2.16 (1.14-3.22); 5. bse_low+se_low+bse_high+se_high 1.87 (1.03-2.76).

Diagnostic, not the preregistered estimate: mean of the per-view fractions for every region, whether or not the alignment passed (seed 0).

| View set | Fraction-mean MAE (pp) |
|---|---|
| 1. bse_low | 2.43 |
| 2. bse_low+se_low | 1.94 |
| 3. bse_low+bse_high | 1.60 |
| 4. bse_low+se_low+bse_high | 1.48 |
| 5. bse_low+se_low+bse_high+se_high | 1.55 |

Forced answer: all 12 regions answered (coverage 1). MAE, IoU, signed error and cost are means over the regions of a specimen, then over specimens (the starter's summarize()). Within 5 pp means error <= 5 pp; signed error = predicted - reference.
Fusion (PREREGISTRATION.md section 5): each added view's probability map is aligned to the bse_low map by the integer shift with the highest normalised cross-correlation within +-32 px, and if every pair's peak is at least 0.3 and not on the edge of the search window the aligned maps are averaged per pixel (border pixels not covered by a shifted view use the mean of the views that do cover them) and the fraction is the share of fused pixels with p > 0.5. If any pair fails that test, the estimate is the mean of the per-view fractions and no fused map is produced (no IoU for that region).
No signed-bias correction is applied.
The masks were drawn using both SE and BSE contrast, so a gain from fusing them may partly reflect how the labels were made.
IoU is limited by view-to-label offsets of up to about 20 pixels in some regions.
Macro IoU uses only the regions that have a fused map (pixel-fused, or the single view for set 1); their number is in parentheses.
Cost: low-view units = the set's cost divided by the same region's bse_low cost, averaged as above; in parentheses the raw cost in dwell_microseconds_times_registered_crop_pixels (the starter's Replay proxy; not time or dose). Charged: every view pays its own charge, as Replay charges. SE free: se_low costs nothing when bse_low is in the set and se_high nothing when bse_high is in the set (as if recorded in the same scan).
PREREGISTRATION.md sha256 8fa5131b6426421d420442663d35464d21ada5ae94e1df9eed084d64511adc25; evaluated 2026-12-14T19:52:11-05:00 (2026-12-15T00:52:11+00:00 UTC).
