# When can the next heated AFM scan start?

**The proposed contribution is a bound on the next raster’s positional repeatability from heater history and lagged holder readings.** I found no published AFM demonstration of this specific one-sided test at every exposure under bounded calibration error. The [organizer’s brief](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/2.%20Physics%20Discovery/2.10%20When%20Heat%20Bends%20the%20Image%3A%20A%20digital%20twin%20of%20thermal%20drift%20in%20atomic%20force%20microscopy) encourages repeated cycles and requires a separate heating programme. The 1 nm tolerance is a study choice.

### Closest precedents

- [Marinello et al. (2011)](https://doi.org/10.1088/0957-0233/22/9/094016) found that position could continue drifting after local temperature stabilized. [Vorbringer-Dorozhovets & Manske (2015), §2](https://www.imeko.org/publications/wc-2015/IMEKO-WC-2015-TC6-176.pdf#page=2) reported about 2 and 3.5 h to achieve ≤20 mK stability on two long-range AFMs. Their [2016 paper, p. 1](https://www.euspen.eu/knowledge-base/ICE16-P1.60.pdf#page=1) recommends using recorded AFM and environmental signals to decide when to start. A stability band differs from an absolute rise above equilibrium.
- [Osechinskiy et al., EP 4134680 A1, ¶81](https://data.epo.org/publication-server/rest/v1.2/patents/EP4134680NWA1/document.pdf#page=14) describe waiting at temperature setpoints until measured Z drift is low, with optional XY checks. This is a patent disclosure. In dimensional metrology, [Mian, Fletcher & Longstaff (2019)](https://doi.org/10.1016/j.measurement.2018.11.034) used a thermal finite-element model to predict inspection readiness at a 1.5 µm tolerance. Those experiments establish a precedent for tolerance-dependent timing.

### What the model can prove

Under identical future heating the forced responses cancel. For residual heat state x, thermal dynamics A and signed displacement map Pᵀ, require

    max over exposure times t of ‖Pᵀ exp(At) x‖₂ ≤ 1 nm.

This is a timed version of [output admissibility](https://doi.org/10.1109/9.83532). [Positive interval observers](https://doi.org/10.1016/j.automatica.2016.07.043) also have established theory. Nonnegative stage heating from equilibrium gives nonnegative thermometer responses. If every permitted unit heat impulse contributes at most K times its lagged probe reading to the future displacement norm, integration and the triangle inequality give the same bound for the history. Signed displacement need not decay monotonically.

For the [specified 5% calibration class](ROBUST.md), let U be the baseline-corrected northeast rise plus a simultaneous error allowance, in kelvins. **A sufficient model test is U ≥ 0 and 54.865 nm/K × U ≤ 1 nm.** A negative U signals inconsistency. A large U is inconclusive. This assumes the carried 1 Hz filter, fixed coordinate origin and first exposure at least 96.0041015625 s after restart. The [four-probe refinement](../cooling/METHOD.md) bounds slow modes and a common rate multiplier using earlier readings. Unmodeled heat, independent link changes or unbounded bias drift can invalidate both rules.

### Operator comparison

In the [earlier 768 simulated comparisons](HEATER_REVIEW.md), the simpler four-probe rule averaged **303.12 s** of extra waiting with zero early starts. The setup-derived **414 s** fixed wait had four early starts and missed the 1% upper-risk screen. A qualified empirical trigger averaged **292.54 s** with one 1.00356 nm excursion. Zero observed failures still gave a 0.389% one-sided 95% upper limit. These results support an advantage over that fixed wait. They do not establish the fastest adaptive rule or validate the new refinement.

For an [instrument test](pricing/DECISION.md), freeze a fixed wait, calibrated temperature trigger, short-window decay estimate and measured drift-rate trigger. Charge reference scans and deferrals. Check every raster against independent XYZ metrology and report valid repeats per hour.
