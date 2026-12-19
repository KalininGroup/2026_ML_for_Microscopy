# Failure analysis

Produced by `scripts/failure_analysis.py`. One row per scan: `results/failure_analysis.csv`.
Combined detector, streamed line by line, threshold tau = 0.5000168718397554. Delays are in scan lines. "Measurable" is the organizers' label `first_observable_line`: the first line where the damaged image differs from the healthy one by more than 0.3 nm.

### Validation scans (50)

| Damage type | Scans | Caught | Raised by spike check / TipNet | Median delay after onset | Median delay after the change is measurable | Caught on the onset line or the next |
| --- | --- | --- | --- | --- | --- | --- |
| gradual blunting | 10 | 9 | 0 / 9 | 70 | 54 | 0 |
| abrupt fracture | 10 | 9 | 8 / 1 | 1 | 1 | 8 |
| double tip | 10 | 7 | 5 / 2 | 1 | 1 | 5 |
| debris pickup | 10 | 8 | 7 / 1 | 1 | 1 | 7 |
| **Gradual** (blunting) | 10 | 9 | 0 / 9 | 70 | 54 | 0 |
| **Abrupt** (fracture, double tip, debris) | 30 | 24 | 20 / 4 | 1 | 1 | 20 |

Gradual blunting, scan by scan (val):

| Scan | nm per pixel | Onset | Measurable from | Alarm | Delay | Delay after measurable | True apex radius at the alarm, nm | Radius at the end of the scan, nm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scan_val_021 | 1 | 831 | 832 | 838 | 7 | 6 | 3.17 | 24.75 |
| scan_val_034 | 5 | 206 | 208 | 215 | 9 | 7 | 2.49 | 13.69 |
| scan_val_033 | 5 | 895 | 896 | 920 | 25 | 24 | 7.92 | 14.09 |
| scan_val_004 | 5 | 840 | 861 | 909 | 69 | 48 | 15.82 | 20.02 |
| scan_val_044 | 5 | 802 | 818 | 872 | 70 | 54 | 6.28 | 10.49 |
| scan_val_010 | 1 | 495 | 509 | 601 | 106 | 92 | 9.67 | 10.32 |
| scan_val_039 | 1 | 626 | 652 | 746 | 120 | 94 | 19.2 | 19.2 |
| scan_val_006 | 1 | 182 | 252 | 312 | 130 | 60 | 9.91 | 13.56 |
| scan_val_014 | 5 | 654 | 717 | 996 | 342 | 279 | 11.91 | 11.91 |
| scan_val_041 | 1 | 555 | 608 | missed |  |  |  | 32.07 |

Damage type on the 33 caught scans (val): the exact type is right in 30; gradual versus abrupt is right in 32.

### Training scans (150)

| Damage type | Scans | Caught | Raised by spike check / TipNet | Median delay after onset | Median delay after the change is measurable | Caught on the onset line or the next |
| --- | --- | --- | --- | --- | --- | --- |
| gradual blunting | 30 | 25 | 1 / 24 | 51 | 28 | 0 |
| abrupt fracture | 30 | 27 | 22 / 5 | 1 | 1 | 22 |
| double tip | 30 | 16 | 14 / 2 | 1 | 1 | 14 |
| debris pickup | 30 | 28 | 24 / 4 | 1 | 1 | 24 |
| **Gradual** (blunting) | 30 | 25 | 1 / 24 | 51 | 28 | 0 |
| **Abrupt** (fracture, double tip, debris) | 90 | 71 | 60 / 11 | 1 | 1 | 60 |

Gradual blunting, scan by scan (train):

| Scan | nm per pixel | Onset | Measurable from | Alarm | Delay | Delay after measurable | True apex radius at the alarm, nm | Radius at the end of the scan, nm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scan_train_029 | 5 | 783 | 784 | 785 | 2 | 1 | 3.55 | 33.74 |
| scan_train_042 | 5 | 160 | 161 | 165 | 5 | 4 | 3.03 | 23.21 |
| scan_train_026 | 1 | 447 | 448 | 453 | 6 | 5 | 3.52 | 32.84 |
| scan_train_084 | 1 | 407 | 408 | 413 | 6 | 5 | 3.34 | 27.31 |
| scan_train_033 | 5 | 463 | 464 | 478 | 15 | 14 | 5.43 | 20.29 |
| scan_train_111 | 5 | 742 | 743 | 759 | 17 | 16 | 4.82 | 27.35 |
| scan_train_125 | 5 | 423 | 431 | 444 | 21 | 13 | 11.12 | 29.35 |
| scan_train_040 | 5 | 375 | 376 | 399 | 24 | 23 | 4.71 | 25.64 |
| scan_train_048 | 5 | 918 | 919 | 942 | 24 | 23 | 7.57 | 26.37 |
| scan_train_073 | 5 | 895 | 907 | 924 | 29 | 17 | 7.37 | 23.12 |
| scan_train_131 | 5 | 767 | 774 | 798 | 31 | 24 | 9.39 | 32.76 |
| scan_train_055 | 5 | 714 | 715 | 752 | 38 | 37 | 6.98 | 19.04 |
| scan_train_121 | 1 | 683 | 692 | 734 | 51 | 42 | 6.94 | 23.33 |
| scan_train_092 | 5 | 187 | 208 | 241 | 54 | 33 | 15.27 | 18.47 |
| scan_train_145 | 5 | 857 | 871 | 918 | 61 | 47 | 25.23 | 25.23 |
| scan_train_059 | 1 | 774 | 815 | 838 | 64 | 23 | 11.62 | 33.56 |
| scan_train_053 | 1 | 308 | 324 | 374 | 66 | 50 | 11.61 | 33.44 |
| scan_train_144 | 1 | 414 | 418 | 486 | 72 | 68 | 11.82 | 29.82 |
| scan_train_138 | 1 | 369 | 370 | 460 | 91 | 90 | 34.71 | 34.71 |
| scan_train_016 | 1 | 788 | 861 | 889 | 101 | 28 | 18.68 | 24.95 |
| scan_train_126 | 5 | 256 | 276 | 360 | 104 | 84 | 25.99 | 31.07 |
| scan_train_147 | 1 | 240 | 244 | 351 | 111 | 107 | 14.32 | 17.65 |
| scan_train_025 | 1 | 338 | 355 | 472 | 134 | 117 | 29.91 | 29.91 |
| scan_train_054 | 1 | 671 | 678 | 807 | 136 | 129 | 11.7 | 11.7 |
| scan_train_143 | 5 | 375 | 432 | 538 | 163 | 106 | 14.46 | 18.36 |
| scan_train_011 | 1 | 332 | 343 | missed |  |  |  | 13.84 |
| scan_train_017 | 5 | 378 | 423 | missed |  |  |  | 32.58 |
| scan_train_022 | 1 | 705 | 846 | missed |  |  |  | 33.4 |
| scan_train_109 | 1 | 607 | 608 | 531 |  |  |  | 21.45 |
| scan_train_127 | 1 | 921 | 922 | missed |  |  |  | 16.42 |

Damage type on the 96 caught scans (train): the exact type is right in 82; gradual versus abrupt is right in 94.
