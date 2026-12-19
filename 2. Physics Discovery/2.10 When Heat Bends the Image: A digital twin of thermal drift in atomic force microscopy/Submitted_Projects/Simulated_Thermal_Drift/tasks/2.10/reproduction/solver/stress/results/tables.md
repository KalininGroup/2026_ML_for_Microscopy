# Stress test tables (rebuilt from results/final_summary.json)

SIMULATION ONLY. Extra test run after the final result; it does not change the headline 108 -> 6.3 nm.

Control: no correction 124.6 [108.0, 141.8] nm, correction 6.0 [4.9, 7.2] nm. Calibration: 11343 s = 3.15 h once. 160 scans per row (40 instruments x 4 programmes).

Planned cases: 17 HOLDS, 4 DEGRADES, 1 BREAKS.

| Case | Drift left, nm [95% interval] | No correction, nm | Median left | Scans worse than none | Word |
|---|---:|---:|---:|---:|---|
| C0 control | 6.0 [4.9, 7.2] | 124.6 | 5.0 % | 0.0 % | HOLDS |
| T1 temperature-dependent (realistic) | 6.2 [5.1, 7.4] | 126.6 | 5.1 % | 0.0 % | HOLDS |
| T2 temperature-dependent (strong) | 8.0 [6.2, 10.3] | 129.5 | 5.7 % | 0.0 % | HOLDS |
| R1 radiation+convection (realistic) | 5.6 [4.6, 6.6] | 111.5 | 5.1 % | 0.0 % | HOLDS |
| R2 radiation+convection (strong) | 4.9 [4.0, 5.9] | 90.2 | 5.9 % | 0.0 % | HOLDS |
| M1 room drift (realistic) | 8.1 [6.9, 9.3] | 124.9 | 6.8 % | 0.6 % | HOLDS |
| M2 room drift (strong) | 11.2 [9.6, 13.0] | 126.0 | 9.9 % | 0.0 % | HOLDS |
| W1 warm start, 30 min rest | 9.9 [7.6, 12.7] | 122.7 | 6.8 % | 0.6 % | HOLDS |
| W2 warm start, 10 min rest | 8.3 [6.9, 9.8] | 115.2 | 6.9 % | 1.2 % | HOLDS |
| D1 1D frame (20 cells) | 6.0 [4.9, 7.2] | 125.6 | 5.0 % | 0.0 % | HOLDS |
| D2 1D frame + holder (20+12 cells) | 5.8 [4.7, 6.9] | 117.5 | 5.1 % | 0.0 % | HOLDS |
| L1c sensor lag S1 20 s, in calibration | 8.2 [7.0, 9.5] | 124.6 | 6.7 % | 0.0 % | HOLDS |
| L1a sensor lag S1 20 s, after calibration | 61.0 [51.3, 72.0] | 124.6 | 47.7 % | 4.4 % | DEGRADES |
| L2c sensor lag all 60 s, in calibration | 23.0 [19.2, 27.2] | 124.6 | 18.3 % | 1.2 % | DEGRADES |
| L2a sensor lag all 60 s, after calibration | 157.0 [135.8, 181.2] | 124.6 | 128.1 % | 65.0 % | BREAKS |
| X1c heater pick-up S1,S2 0.02 K/W, in calibration | 6.0 [4.9, 7.2] | 124.6 | 5.0 % | 0.0 % | HOLDS |
| X1a heater pick-up S1,S2 0.02 K/W, after calibration | 6.8 [5.6, 8.2] | 124.6 | 5.6 % | 0.0 % | HOLDS |
| X2c heater pick-up all 0.06 K/W, in calibration | 6.0 [4.9, 7.3] | 124.6 | 4.9 % | 0.0 % | HOLDS |
| X2a heater pick-up all 0.06 K/W, after calibration | 10.7 [8.7, 13.0] | 124.6 | 8.6 % | 0.0 % | HOLDS |
| O1a constant offset S1 +2 K, S3 -1 K, after calibration | 6.0 [4.9, 7.2] | 124.6 | 5.0 % | 0.0 % | HOLDS |
| A1 all physics together (realistic) | 10.0 [8.6, 11.4] | 111.2 | 10.5 % | 1.9 % | DEGRADES |
| A2 all physics + sensor faults after calibration | 57.2 [47.4, 68.1] | 112.9 | 49.4 % | 6.9 % | DEGRADES |
| Z1a dose: sensor lag S1 5 s, after calibration | 15.8 [13.1, 18.6] | 124.6 | 11.7 % | 0.0 % | DEGRADES |
| Z2a dose: sensor lag S1 10 s, after calibration | 31.0 [25.9, 36.6] | 124.6 | 23.4 % | 1.2 % | DEGRADES |
| Z3a dose: sensor lag S1 40 s, after calibration | 111.0 [94.2, 130.0] | 124.6 | 90.0 % | 40.6 % | BREAKS |
| Z4 dose: room drift +-1.0 K and 1 K/h | 9.4 [8.2, 10.7] | 124.5 | 8.8 % | 0.6 % | HOLDS |
| Z5 dose: room drift +-3.0 K and 4 K/h | 14.2 [11.9, 17.0] | 125.3 | 11.9 % | 3.1 % | DEGRADES |
| Z6 dose: warm start, 2 min rest | 8.4 [7.0, 9.9] | 110.4 | 7.7 % | 1.9 % | HOLDS |
| Z7 dose: temperature dependence x6 | 11.2 [8.1, 15.5] | 137.3 | 6.8 % | 0.0 % | HOLDS |
| Z8 dose: radiation+convection x10 areas | 4.4 [3.7, 5.1] | 55.9 | 9.5 % | 0.0 % | HOLDS |
| Z9a dose: heater pick-up all 0.2 K/W, after calibration | 30.6 [25.4, 36.2] | 124.6 | 23.5 % | 0.0 % | DEGRADES |

## Against no-calibration alternatives (extra time per scan; re-visit assumed 20 s)

| Method | Extra time per scan | C0 | M2 | W1 | L1a | A1 |
|---|---:|---:|---:|---:|---:|---:|
| No correction | 0 s | 124.6 | 126.0 | 122.7 | 124.6 | 111.2 |
| Sensor correction (frozen) | 0 s (3.15 h once) | 6.0 | 11.2 | 9.9 | 61.0 | 10.0 |
| wait 10 min | 600 s | 16.68 | 19.94 | 13.19 | 16.68 | 13.49 |
| wait 10 min + correction | 600 s | 1.81 | 8.05 | 3.81 | 1.85 | 6.58 |
| 2 re-visits, straight line, after scan | 40 s | 45.56 | 45.98 | 45.02 | 45.56 | 42.90 |
| re-visits every 64 s, after scan | 180 s | 2.05 | 2.05 | 2.04 | 2.05 | 2.10 |
| re-visits every 64 s, live | 180 s | 35.32 | 35.32 | 35.07 | 35.32 | 35.94 |
| correction + re-visits, after | 180 s | 1.27 | 3.18 | 2.32 | 2.87 | 2.67 |
| wait 10 min + 2 re-visits, straight line | 640 s | 1.22 | 2.59 | 1.15 | 1.22 | 1.54 |

Correction against each alternative in the control (mean difference of drift left, nm [95% interval]; BETTER = correction has less drift):

- wait 10 min: -10.66 [-14.91, -6.61] BETTER
- wait 10 min + correction: 4.22 [3.15, 5.40] WORSE
- 2 re-visits, straight line, after scan: -39.54 [-46.00, -33.44] BETTER
- re-visits every 64 s, after scan: 3.98 [2.92, 5.13] WORSE
- re-visits every 64 s, live: -29.30 [-34.94, -24.26] BETTER
- correction + re-visits, after: 4.76 [3.68, 5.94] WORSE
- wait 10 min + 2 re-visits, straight line: 4.80 [3.66, 6.03] WORSE

## Facts used in the paper

- Sensor 1 lag appearing after calibration: 5 s -> 15.8 nm DEGRADES; 10 s -> 31.0 nm DEGRADES; 40 s -> 111.0 nm BREAKS; 20 s -> 61 nm; no correction 125 nm.
- Realistic physics changes (temperature-dependent links and expansion, radiation, drifting room, warm start, 1D chains): T1 6.2, T2 8.0, R1 5.6, R2 4.9, M1 8.1, M2 11.2, W1 9.9, W2 8.3, D1 6.0, D2 5.8 nm, all HOLDS.
- All realistic physics together: 10.0 nm DEGRADES; with sensor faults after calibration 57 nm.
