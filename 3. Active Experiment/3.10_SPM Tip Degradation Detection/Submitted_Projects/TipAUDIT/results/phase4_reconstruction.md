# Phase 4 - reconstruction on simulated scans (truth known)

32 simulated scans, streamed through CombinedDetector. Values are mean / median RMSE in nm over scans, official formulas. Lower is better.

## Surface (all damaged classes)

| Scans | No reconstruction (organizers' default) | Organizers' baseline detector | Levelled only | Ours | Ours with the true radius |
| --- | --- | --- | --- | --- | --- |
| all | 3.49 / 1.74 | 2.79 / 0.72 | 3.05 / 0.72 | 2.71 / 0.69 | 2.57 / 0.50 |
| gradual blunting | 2.26 / 1.59 | 1.18 / 0.34 | 1.59 / 0.31 | 1.26 / 0.29 | 0.53 / 0.19 |
| abrupt fracture | 1.73 / 1.37 | 1.03 / 0.57 | 1.11 / 0.58 | 1.03 / 0.52 | 0.49 / 0.48 |
| double tip | 3.61 / 1.51 | 3.13 / 0.86 | 3.24 / 0.88 | 3.06 / 0.86 | 3.10 / 0.86 |
| debris pickup | 6.36 / 6.31 | 5.83 / 5.30 | 6.25 / 6.31 | 5.50 / 4.19 | 6.17 / 6.20 |

## Tip radius (classes 1-2)

| Scans | Nominal 2 nm (organizers' default) | Organizers' baseline detector | Ours | Geometric mean of the two (not used) |
| --- | --- | --- | --- | --- |
| classes 1-2 | 16.61 / 15.01 | 12.14 / 9.81 | 13.59 / 12.62 | 12.40 / 10.95 |
| gradual blunting | 17.90 / 14.91 | 11.44 / 9.69 | 14.38 / 14.48 | 12.60 / 11.98 |
| abrupt fracture | 15.32 / 15.99 | 12.84 / 10.73 | 12.80 / 11.19 | 12.19 / 10.17 |

Alarms on these scans: 20 of 32 after the onset, 1 premature, 11 missed.
