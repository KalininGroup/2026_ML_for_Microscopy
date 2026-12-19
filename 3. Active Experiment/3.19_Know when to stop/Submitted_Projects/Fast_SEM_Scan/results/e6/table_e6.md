# E6: false carbide pixels by true phase, leave one specimen out

Outer models, seed 0, view bse_low; standard crop; mask = p > 0.5. Counts are summed over the regions of a group before shares are formed.

## False positives by true class (specimen x field type)

| Specimen | Field | True class | FP px | FP share (%) | Non-carbide area (%) | Enrichment | FP share, bulk k=2 (%) | Area, bulk k=2 (%) | Enrichment, bulk k=2 | FP share, bulk k=5 (%) | Area, bulk k=5 (%) | Enrichment, bulk k=5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AsCast | Detail | Austenite_AsCast | 31,442 | 37.0 | 25.0 | 1.48 | 38.5 | 25.5 | 1.51 | 40.7 | 26.4 | 1.54 |
| AsCast | Detail | FreshMartensite_AsCast | 53,543 | 63.0 | 75.0 | 0.84 | 61.5 | 74.5 | 0.83 | 59.3 | 73.6 | 0.81 |
| AsCast | Overview | Austenite_AsCast | 3,526 | 4.9 | 61.8 | 0.08 | 6.8 | 64.5 | 0.11 | 17.6 | 69.2 | 0.25 |
| AsCast | Overview | FreshMartensite_AsCast | 68,878 | 95.1 | 38.2 | 2.49 | 93.2 | 35.5 | 2.63 | 82.4 | 30.8 | 2.67 |
| Q980_0h_WC | Detail | SecondaryCarbides_Q980 [H5] | 81 | 0.4 | 6.1 | 0.06 | 0.4 | 6.2 | 0.07 | 0.6 | 6.3 | 0.09 |
| Q980_0h_WC | Detail | TemperedMartensite_Q980_pure | 17,511 | 77.0 | 83.7 | 0.92 | 67.2 | 83.6 | 0.80 | 47.5 | 83.2 | 0.57 |
| Q980_0h_WC | Detail | RetainedAustenite_Q980_0h | 5,139 | 22.6 | 10.1 | 2.23 | 32.4 | 10.3 | 3.16 | 51.9 | 10.5 | 4.95 |
| Q980_0h_WC | Overview | TemperedMartensite_Q980_inclSecCarb [H5] | 79,764 | 99.9 | 66.9 | 1.49 | 99.8 | 65.9 | 1.51 | 99.6 | 64.0 | 1.56 |
| Q980_0h_WC | Overview | RetainedAustenite_Q980_0h | 99 | 0.1 | 33.1 | 0.00 | 0.2 | 34.1 | 0.01 | 0.4 | 36.0 | 0.01 |
| Q980_9h_AC | Detail | SecondaryCarbides_Q980 [H5] | 0 | 0.0 | 13.2 | 0.00 | 0.0 | 13.3 | 0.00 | 0.0 | 13.4 | 0.00 |
| Q980_9h_AC | Detail | TemperedMartensite_Q980_pure | 11,481 | 100.0 | 86.8 | 1.15 | 100.0 | 86.7 | 1.15 | 100.0 | 86.6 | 1.15 |
| Q980_9h_AC | Overview | TemperedMartensite_Q980_inclSecCarb [H5] | 16,072 | 100.0 | 100.0 | 1.00 | 100.0 | 100.0 | 1.00 | 100.0 | 100.0 | 1.00 |

## Signed fraction error split into near-boundary and bulk pixels (per region)

| Specimen | Region | FP px | FN px | Signed error (pp) | Near k=2 (pp) | Bulk k=2 (pp) | Near k=5 (pp) | Bulk k=5 (pp) |
|---|---|---|---|---|---|---|---|---|
| AsCast | AsCast_Detail_Nital | 84,272 | 39,642 | +4.26 | -0.25 | +4.50 | -0.65 | +4.90 |
| AsCast | AsCast_Detail_Vilella | 713 | 49,133 | -4.62 | -0.90 | -3.72 | -2.29 | -2.33 |
| AsCast | AsCast_Overview_Nital | 31,333 | 48,694 | -1.66 | +0.42 | -2.07 | +0.71 | -2.36 |
| AsCast | AsCast_Overview_Vilella | 41,071 | 12,584 | +2.72 | +1.02 | +1.70 | +2.28 | +0.44 |
| Q980_0h_WC | Q980_0h_WC_Detail_Nital | 16,494 | 6,764 | +0.93 | +0.11 | +0.82 | +0.28 | +0.64 |
| Q980_0h_WC | Q980_0h_WC_Detail_Vilella | 6,237 | 4,416 | +0.17 | +0.19 | -0.02 | +0.33 | -0.15 |
| Q980_0h_WC | Q980_0h_WC_Overview_Nital | 50,158 | 31,607 | +1.77 | +0.13 | +1.64 | +0.51 | +1.26 |
| Q980_0h_WC | Q980_0h_WC_Overview_Vilella | 29,705 | 15,343 | +1.37 | +0.35 | +1.02 | +1.00 | +0.37 |
| Q980_9h_AC | Q980_9h_AC_Detail_Nital | 7,105 | 39,227 | -3.06 | +0.07 | -3.13 | +0.14 | -3.20 |
| Q980_9h_AC | Q980_9h_AC_Detail_Vilella | 4,376 | 108 | +0.41 | +0.19 | +0.21 | +0.36 | +0.05 |
| Q980_9h_AC | Q980_9h_AC_Overview_Nital | 9,381 | 57,218 | -4.56 | -0.74 | -3.82 | -1.93 | -2.64 |
| Q980_9h_AC | Q980_9h_AC_Overview_Vilella | 6,691 | 44,250 | -3.58 | -0.66 | -2.92 | -1.72 | -1.86 |

Spread over seeds [0, 1, 2] (bse_low, all pixels), min-max: Q980_0h_WC Detail, SecondaryCarbides_Q980: false-positive share 0.3-0.4 %, enrichment 0.05-0.07; Q980_0h_WC Overview, TemperedMartensite_Q980_inclSecCarb: false-positive share 98.6-99.9 %, enrichment 1.47-1.49; Q980_9h_AC Detail, SecondaryCarbides_Q980: false-positive share 0.0-0.0 %, enrichment 0.00-0.00; Q980_9h_AC Overview, TemperedMartensite_Q980_inclSecCarb: false-positive share 100.0-100.0 %, enrichment 1.00-1.00. Signed error per region: largest range over seeds 6.83 pp (AsCast_Overview_Nital).

Class to carbide, as in the starter's prepare() (src/reliable_sem/download.py): the label is mask colour (255, 0, 255), class EutecticCarbides_all; the other classes (Austenite_AsCast, FreshMartensite_AsCast, TemperedMartensite_Q980_inclSecCarb, SecondaryCarbides_Q980, TemperedMartensite_Q980_pure, RetainedAustenite_Q980_0h) are not carbide.
FP = predicted carbide, true class not carbide; FN = predicted not carbide, true class carbide. FP share = the class's share of the group's false positives; area = the class's share of the group's non-carbide pixels (same zone); enrichment = FP share / area. Blank = undefined (no false positives in the zone, or the class has no pixels there). [H5] = the class named in H5 for that field type.
Near k / bulk k: Euclidean distance to the nearest pixel of the other label class <= k / > k px (k = 2 is the training ignore band, k = 5); image edges are not boundaries. Signed error = (FP - FN) / region pixels x 100; near and bulk parts use the same denominator and sum to it.
IoU is limited by view-to-label offsets of up to about 20 pixels in some regions.
Test labels are used here for diagnosis only, after all decisions were final.
PREREGISTRATION.md sha256 4a8e31bf6d947a351876182a74218889d832d5458fd1c32f11c5578288d07e82; evaluated 2026-12-15T00:58:47-05:00 (2026-12-15T05:58:47+00:00 UTC).
