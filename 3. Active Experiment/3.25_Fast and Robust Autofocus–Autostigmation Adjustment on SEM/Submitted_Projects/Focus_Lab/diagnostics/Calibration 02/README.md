# Does the optimizer warning change the SEM result?

**Keep the original estimate and disclose the warning.** The higher-precision calibration converged. It reproduced every primary move and both search paths for all 50 affected starts. A repeat noise draw exposed one decision that depends on the calibration.

This is a numerical sensitivity check for Challenge 3.25, conducted after seeing the paired results. The [original experiment](../Probe%20325/README.md) remains unchanged. The [audit plan](Protocol.md) specifies how we chose the replacement fit before scoring it.

## What changed

The controller predicts a first move from two focus probes. We compare the remaining distance after using a simulated outward probe with the distance after using its recorded counterpart. A negative difference means the simulated input put the controller closer to the expert setting. The unit counts grid steps across focus and two stigmators. It has no common physical length.

| Analysis | Volumes | Mean difference in grid steps | Dates with smaller residual |
|---|---:|---:|---:|
| Original, including volume 02 | 40 | −0.502309 | 7 of 7 |
| Volume 02 refitted in double precision | 40 | −0.502309 | 7 of 7 |
| Volume 02 excluded | 39 | −0.496323 | 7 of 7 |

The primary comparison covers 3,424 starts. We kept the other 39 volumes fixed. In volume 02 the recorded mean was 2.56 and the simulated mean was 2.14 before and after refitting. All 50 primary synthetic frames changed slightly. Across those frames, 0.0716% of pixels changed by one gray level. No command, movement path or exact-stop outcome changed. The two schedules reached the exact target at 45 and 24 of the 50 starts, respectively.

The original rule still passes. The absolute mean exceeds 0.10 step, at least six dates agree and every mean after omitting one date remains negative (−0.576 to −0.246). The acquisition dates may share specimens. These checks support the paired simulator result only. They do not establish better performance on hardware.

## The exception

Of 200 extra start and noise combinations, one changed. At zero-based index 36, draw 1, start (2, 0, −1), just 46 of 150,544 pixels changed by one gray level. The predicted X offset crossed −0.5, going from −0.49217 to −0.51027. The controller rounds and negates that estimate, so the first move changed from (−3, 0, 1) to (−3, 1, 1). The residual rose from one to two grid steps.

| Search schedule | Original endpoint | Refit endpoint | Images before → after |
|---|---|---|---:|
| Unit steps | (0, 0, 0) | (−1, −1, 0) | 13 → 21 |
| Coarse then fine | (0, 0, 0) | (−3, −3, −1) | 18 → 25 |

Both exact stops became wrong stops from the same first action. This counts as one affected input. The repeat's seven-date mean moved from −0.506964 to −0.506556. The other three repeats did not change. The trials share images and calibration, so these counts cannot estimate a general failure rate.

## Why the optimizer stopped

Only volume 02 of the 40 archived fits had an abnormal exit. The released [SEM-FASTGym fitting code](https://github.com/zzy-kevin/SEM-FASTGym/blob/95d5048c8623050ba747a8a16940952c23c87350/sem_fastgym/oob_synth.py#L181-L310) mixes single and double precision. We repeated it with the original 125 inner images, including the reference. The reader blocked all 218 outer images. We obtained identical parameters, 12 accepted iterations and 57 likelihood evaluations.

The last accepted point was evaluation 17. Forty further trials produced no accepted step. The solver returned that accepted parameter vector with a loss of 16.32180883013739 from trial 57. Recomputing the loss at the returned vector gives 16.32180872837509. The renderer uses the calibration parameters. The reported loss is diagnostic only.

**The arithmetic reversed a step comparison.** Keeping the same rounded spectra and frequency basis, we evaluated the move from point 17 to trial 18. The mixed-precision calculation reported an increase of 4.12 × 10⁻⁷ in the loss. Double precision found a decrease of 3.49 × 10⁻⁸. All six nonzero fractions tested along that step gave opposite signs. This identifies a precision problem near the minimum. We did not isolate a particular floating-point operation.

| Fit | Stop condition | Largest absolute gradient component on the same double-precision objective |
|---|---|---:|
| Original | Abnormal | 6.40 × 10⁻⁵ |
| Raise line-search limit from 20 to 100 | Relative loss | 6.40 × 10⁻⁵ |
| Double arithmetic, original rounded inputs | Gradient | 6.99 × 10⁻⁹ |
| Double precision throughout, original start | Gradient | 6.97 × 10⁻⁹ |
| Double precision from archived endpoint | Relative loss | 3.34 × 10⁻⁷ |

The longer search cleared the warning but left a similar gradient. For the primary refit, central differences agreed with the analytical gradient to within 7.27 × 10⁻⁹. Both diagnostics passed the 10⁻⁶ limits. All three double-precision runs produced the same single change in the extra trials. None of these tests proves a global optimum. See [SciPy's stopping criteria](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html).

## How much could one volume change the conclusion?

Volume 02 has weight 1/49 because its date has seven volumes and the study weights all seven dates equally. We enumerated the 343 integer commands allowed at each of its 50 starts. Even choosing the best or worst possible command separately at each start keeps the seven-date mean between −0.546 and −0.273. These are arithmetic bounds with the other 39 volumes fixed.

The stricter leave-one-date-out rule has a limit. If every affected move were as bad as possible and we also dropped 8 October, the mean could reach +0.022. No tested refit came close to this scenario. The numerical result stands for the fits we tested. We have not checked double-precision refits for the other 39 volumes.

## Evidence and reproduction

* [Fit diagnostics](fits.json), [original optimizer trace](original-trace.csv) and [loss along the rejected step](line.csv)
* [Results by draw](draws.csv), [individual moves](actions.csv), [native simulator outcomes](native.csv) and [date means and bounds](check.json)

We rebuilt the 64-tree model on the other 33 volumes and held out the seven from 29 March. The 25-image cap, seeds, real probe partner, cached scores and later observation rules stayed fixed. All 250 original rendered images matched their archived hashes and features. The simulator replay verified 50 starts × 5 draws × 2 fits × 2 schedules = 1,000 paths. All 407 entries in the original checksum manifest passed before and after the audit.

From this directory, run `python -I -B verify.py` for a read-only check of the saved evidence with the standard library. To reproduce the simulations, work in a separate copy of this directory alongside the unmodified Probe 325 folder. Follow that study's environment and cache instructions. Set TRAVEL_ROOT, SEM_DATA and SEM_WORK as described there. Set PROBE_PARENT if the original folder is elsewhere. The audit used Python 3.12.12, NumPy 2.2.6, SciPy 1.18.1, scikit-learn 1.10.0 and OpenCV 5.1.0. Exact numerical reproduction may depend on the platform.

```powershell
python -I -B refit.py
python -I -B diagnose.py
python -I -B replay.py
python -I -B native.py
python -I -B verify.py
```

[SEM-FASTGym V1.0 data, Zhang et al.](https://doi.org/10.5281/zenodo.25042491) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
