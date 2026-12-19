# Scientific Contribution — Challenge 1.14 Force Curve Reconstruction

**Problem.** High-speed WaveMode force spectroscopy produces large data cubes (up to 262,144 curves × 612 samples per scan direction). Storing fewer samples per curve is only useful if reconstruction preserves curve shape and the physical quantities extracted from it.

**Contribution.** A leakage-free benchmark on all 9 official real Nanosurf WaveMode files (4,947,850,798 bytes) comparing linear, PCHIP and cubic-spline interpolation with low-rank ridge-PCA reconstruction, under uniform and training-derived (pivoted-QR D-optimal) importance sampling, at 50/25/10/5% retained samples — evaluated not only on curve error but on peak repulsive force and adhesion magnitude in calibrated nN.

**What was evaluated.** 73,728 held-out curves per method/mask/fraction (2,359,296 curve-method-mask evaluations), 9 files × 2 scan directions × 4 row-band folds; RMSE, nRMSE, R², measurement MAE/bias, paired win rates, estimated payload and runtime.

**What the results show.**
- At 25–50% retained, uniform cubic spline is best (50%: RMSE 0.0235 nN).
- At 10%, results are mixed: PCA RMSE 0.1820 vs cubic 0.1883 nN, but cubic has lower peak (0.0926 vs 0.1112 nN) and adhesion (0.0562 vs 0.1404 nN) errors.
- At 5%, uniform PCA reduces RMSE to 0.3689 nN vs 0.9121–0.9501 nN for baselines and peak MAE to 0.1426 nN vs 0.3423–0.4383 nN; PCA beats PCHIP on 92.15% of curves.
- At 5%, importance sampling lowers PCA RMSE to 0.2470 nN (better than uniform PCA on 80.32% of curves) and adhesion MAE to ~0.177 nN, at a small peak-MAE cost (0.1609 nN).
- 5% retention reduces estimated raw curve payload by ~95%.

**What the results do not show.** No universal method superiority; no instrument acquisition-time or hardware savings; no generalization beyond these polymer WaveMode files; importance masks are harmful to local interpolators and to PCA at ≥10%.

**Limitations.** Offline subsampling only; force is calibrated WaveMode NMA interaction force (not quasi-static spectroscopy); PCA fitted per file/direction; rank cap 16 and fixed fold sizes are design choices; anomalous oscillatory pixels give extreme errors (worst PCA RMSE 7.03 nN); raw-data redistribution rights not established. See `LIMITATIONS_AND_ASSUMPTIONS.md`.

**Evidence.** `docs/RESULTS.md`; `results/summary_method.csv`, `paired_comparisons.csv`, `data_size.csv`, `failure_cases.csv`; `figures/Fig01`–`Fig06` with source CSVs; `tests/`; `notebooks/force_curve_reconstruction_walkthrough.ipynb`.

**Experimental validation still needed.** Acquire curves at reduced sampling on the instrument (controller-level), measure actual storage/transfer and acquisition-time savings, test on additional samples/probes, and compare against independent quasi-static force spectroscopy.
