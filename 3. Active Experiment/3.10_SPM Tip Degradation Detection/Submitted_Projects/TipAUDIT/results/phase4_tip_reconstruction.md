# Phase 4 - blind tip reconstruction (public bead scans)

Width of the tip along the scan line, 5 nm below its apex. The blind estimate is an outer bound, so it can only be wider than the true tip, never narrower; before the alarm it is also limited by the 5 nm grid it is computed on.

| Scan | Damage type | Alarm line | Estimated before | Estimated after | True before | True after |
| --- | --- | --- | --- | --- | --- | --- |
| scan_train_040 | gradual blunting | 399 | 14 nm | 28 nm | 6 nm | 30 nm |
| scan_train_050 | abrupt fracture | 671 | 13 nm | 65 nm | 6 nm | 36 nm |
| scan_val_046 | double tip | 529 | 11 nm | 14 nm | 6 nm | 6 nm |
| scan_train_104 | debris pickup | 630 | 15 nm | 54 nm | 6 nm | 46 nm |
