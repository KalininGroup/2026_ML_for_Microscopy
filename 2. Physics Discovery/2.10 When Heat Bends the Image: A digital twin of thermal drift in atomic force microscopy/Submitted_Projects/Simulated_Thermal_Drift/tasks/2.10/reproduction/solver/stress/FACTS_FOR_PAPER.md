# Facts for the 2.10 paper (extra stress test; SIMULATION; all numbers from results/final_summary.json unless noted)
Label as: "extra stress test run after the frozen final result; it does not change the headline". Owner writes the prose.

1. Replay of the original final setting with the original simulator: 108.0 -> 6.31 nm (results/repro.json); new unbroken control on 40 new instruments: 124.6 [108.0, 141.8] -> 6.0 [4.9, 7.2] nm.
2. 22 planned cases (40 instruments x 4 temperature programmes each; calibration on the changed instrument, 3 runs): 17 HOLDS, 4 DEGRADES, 1 BREAKS (words defined in PLAN.md before the run).
3. HOLDS (error at most about 2x): temperature-dependent conductance and expansion (6.2 nm; 3x stronger 8.0), radiation and convection to the room (5.6; 3x 4.9), drifting room (+-0.5 K, 0.5 K/h: 8.1; +-1.5 K, 2 K/h: 11.2), warm start (30 min rest 9.9; 10 min 8.3), 1D heat-equation frame / frame + holder (6.0 / 5.8), heater pick-up and constant sensor offset (6.0-10.7).
4. Breaks only with the sensors themselves: lag of the main sensor 20 s appearing after calibration 61 nm (DEGRADES); all four sensors 60 s lag after calibration 157 nm, worse than no correction (125 nm) (BREAKS). If the lag is present during calibration the error is 8.2 nm (one sensor) or 23 nm (all four).
5. Dose: lag of sensor 1 after calibration 5 s -> 15.8 nm, 10 s -> 31, 40 s -> 111 (BREAKS). Room drift +-3 K and 4 K/h -> 14.2 (DEGRADES).
6. All realistic physics together: 10.0 nm (DEGRADES, median 10.5% of drift left); plus sensor faults after calibration: 57 nm (DEGRADES).
7. No-calibration alternatives, control: wait 10 min 16.7 nm (+600 s per scan); 2 re-visits straight line 45.6 (+40 s); live re-visits every 64 s 35.3 (+180 s); re-visits every 64 s interpolated after the scan 2.05 (+180 s); wait 10 min then 2 re-visits 1.22 (+640 s). The correction (6.0 nm, live, +0 s per scan, 3.15 h of calibration once) beats the first three and loses to the last two. State this plainly.
8. Combining sensors and re-visits (after the scan) keeps the error at 1.3 nm (control), 3.2 (strong room drift), 2.9 (sensor 1 slow after calibration), 4.1 (all sensors slow after calibration).
9. Calibration cost: mean 11343 s (3.15 h) for the three runs; re-visit time of 20 s is an assumption.
10. Limits to state: simulation only; sizes assumed (PLAN.md has the reasons); only temperature holds scored; sensor faults placed on the most useful sensor or all; re-visits assumed ideal; no creep or tip wear; the simulator verified in results/verify.txt.
Figure: fig_stress.png (one panel, all cases, reference lines for no correction, wait 10 min, unbroken correction).
