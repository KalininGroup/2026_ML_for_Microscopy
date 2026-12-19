A = results_exh, B = results_lso. Runs matched on (volume, start point); intervals are bootstrap over volumes.

| method | shared runs | identical runs | A: success (95% CI) | B: success (95% CI) | B − A (points, 95% CI) | A: images | B: images | volumes where B / A is higher |
|---|---|---|---|---|---|---|---|---|
| pd_phys | 2560 | 606 | 78.1% (66.4-88.8) | 78.7% (67.8-88.5) | +0.6 (-5.8 to +8.9) | 15.6 | 17.2 | 3 / 19 of 40 |
| pd_phys without vol_10, vol_25 | 2432 | 606 | 82.2% (71.3-91.8) | 77.8% (66.4-88.0) | -4.4 (-7.6 to -1.9) | 15.5 | 17.1 | 1 / 19 of 38 |
| pd_phys, volumes with the same refine band in A and B | 1920 | 495 | 83.0% (70.6-93.5) | 80.4% (67.7-91.4) | -2.6 (-4.5 to -1.0) | 15.5 | 17.4 | 1 / 14 of 30 |
| phys_hill | 2560 | 2138 | 64.8% (53.8-75.1) | 69.4% (58.5-79.5) | +4.6 (-1.8 to +12.8) | 19.4 | 19.5 | 7 / 2 of 40 |
| phys_hill without vol_10, vol_25 | 2432 | 2137 | 68.2% (57.9-77.9) | 67.8% (56.6-78.3) | -0.4 (-3.7 to +2.4) | 19.3 | 19.5 | 5 / 2 of 38 |
| phys_hill, volumes with the same refine band in A and B | 1920 | 1920 | 70.6% (58.7-81.3) | 70.6% (58.7-81.3) | +0.0 (+0.0 to +0.0) | 19.7 | 19.7 | 0 / 0 of 30 |

Refine band differs between A and B in 10 volumes: vol_08, vol_09, vol_10, vol_13, vol_21, vol_25, vol_26, vol_29, vol_33, vol_37.
