# Phase 2: which signals react to the onset?

Produced by `.\py.cmd scripts\phase2_signals.py` on the 150 training scans (30 clean, 30 per damage class). Validation scans are not used.

Each signal is used **alone** as a simple alarm. The threshold lets 1 of the 30 clean scans false-alarm. A cell is the share of damaged scans caught within that many lines of the true onset, not counting scans where the alarm had already fired too early.

Modes: `spike` = this line against all earlier lines; `level5` / `level20` = median of the last 5 / 20 lines against older lines.

## Top 30 of 132 (signal, mode) pairs

| Signal | Mode | Within 3 | Within 10 | Within 30 | Within 100 | Blunting (100) | Fracture (10) | Double tip (10) | Debris (10) | 1 nm/px (100) | 5 nm/px (100) | Fired too early |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `innov_signed` | spike | 38 % | 38 % | 38 % | 38 % | 3 % | 47 % | 33 % | 70 % | 47 % | 30 % | 10 % |
| `innov_rms` | spike | 28 % | 28 % | 28 % | 28 % | 13 % | 40 % | 23 % | 33 % | 40 % | 17 % | 12 % |
| `innov_fsigned` | spike | 25 % | 25 % | 25 % | 26 % | 7 % | 27 % | 27 % | 40 % | 37 % | 15 % | 9 % |
| `innov_frac` | spike | 25 % | 25 % | 25 % | 25 % | 7 % | 23 % | 30 % | 40 % | 35 % | 15 % | 8 % |
| `innov_signed_edges` | spike | 22 % | 22 % | 22 % | 23 % | 3 % | 33 % | 23 % | 30 % | 28 % | 18 % | 15 % |
| `step_signed` | spike | 22 % | 22 % | 22 % | 22 % | 7 % | 30 % | 23 % | 30 % | 27 % | 18 % | 8 % |
| `line_change` | spike | 18 % | 18 % | 18 % | 19 % | 13 % | 20 % | 17 % | 23 % | 22 % | 17 % | 15 % |
| `xline_side` | spike | 17 % | 17 % | 17 % | 18 % | 3 % | 20 % | 20 % | 27 % | 20 % | 15 % | 8 % |
| `acf_side_vs_ref` | level5 | 15 % | 16 % | 16 % | 16 % | 13 % | 13 % | 17 % | 20 % | 15 % | 17 % | 12 % |
| `acf_side_vs_ref` | spike | 15 % | 15 % | 16 % | 16 % | 13 % | 13 % | 17 % | 20 % | 15 % | 17 % | 11 % |
| `acf_side_vs_ref` | level20 | 0 % | 14 % | 16 % | 17 % | 13 % | 13 % | 17 % | 20 % | 17 % | 17 % | 17 % |
| `coverage` | spike | 12 % | 13 % | 15 % | 16 % | 13 % | 13 % | 17 % | 20 % | 15 % | 17 % | 4 % |
| `coverage` | level5 | 12 % | 13 % | 15 % | 16 % | 13 % | 13 % | 17 % | 20 % | 15 % | 17 % | 7 % |
| `convex_p99_s2` | level20 | 0 % | 12 % | 14 % | 17 % | 20 % | 17 % | 7 % | 23 % | 13 % | 20 % | 9 % |
| `convex_p99_s1` | spike | 12 % | 13 % | 13 % | 13 % | 13 % | 13 % | 7 % | 20 % | 13 % | 13 % | 3 % |
| `coverage` | level20 | 0 % | 12 % | 12 % | 15 % | 13 % | 13 % | 17 % | 17 % | 13 % | 17 % | 2 % |
| `line_corr` | spike | 13 % | 13 % | 13 % | 13 % | 0 % | 17 % | 17 % | 20 % | 13 % | 13 % | 8 % |
| `xline_side_vs_ref` | spike | 12 % | 12 % | 13 % | 14 % | 3 % | 13 % | 17 % | 20 % | 13 % | 15 % | 12 % |
| `convex_p99_s1` | level5 | 10 % | 12 % | 13 % | 13 % | 13 % | 13 % | 7 % | 20 % | 13 % | 13 % | 2 % |
| `band_0` | spike | 12 % | 12 % | 12 % | 13 % | 13 % | 10 % | 10 % | 20 % | 10 % | 17 % | 3 % |
| `band_0` | level5 | 11 % | 12 % | 12 % | 12 % | 10 % | 10 % | 10 % | 20 % | 8 % | 17 % | 2 % |
| `curv_asym_s2` | spike | 10 % | 11 % | 13 % | 13 % | 13 % | 10 % | 7 % | 20 % | 12 % | 15 % | 5 % |
| `slope_frac` | spike | 10 % | 11 % | 12 % | 13 % | 13 % | 10 % | 7 % | 20 % | 13 % | 13 % | 12 % |
| `slope_frac` | level5 | 9 % | 11 % | 12 % | 13 % | 13 % | 10 % | 7 % | 20 % | 13 % | 13 % | 12 % |
| `concave_p99_s1` | spike | 10 % | 12 % | 12 % | 12 % | 13 % | 7 % | 7 % | 20 % | 10 % | 13 % | 3 % |
| `skew` | level5 | 10 % | 10 % | 11 % | 13 % | 13 % | 13 % | 10 % | 17 % | 12 % | 15 % | 18 % |
| `band_0` | level20 | 0 % | 10 % | 12 % | 12 % | 10 % | 10 % | 10 % | 20 % | 8 % | 17 % | 5 % |
| `flat_frac` | level20 | 0 % | 10 % | 10 % | 12 % | 3 % | 7 % | 13 % | 20 % | 15 % | 10 % | 5 % |
| `convex_p99_s1` | level20 | 0 % | 9 % | 12 % | 13 % | 13 % | 13 % | 3 % | 20 % | 13 % | 13 % | 2 % |
| `skew` | spike | 9 % | 9 % | 10 % | 13 % | 13 % | 10 % | 10 % | 17 % | 12 % | 15 % | 18 % |
