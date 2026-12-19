# Sensitivity check for volume 02

This is a numerical audit of existing results for Challenge 3.25. We already know the results, including the exclusion analysis. Keep the original estimate and outputs intact.

1. Reproduce the original fit on the 125 permitted frames. Check every source hash and log every likelihood evaluation. Identify the last accepted step and any unsuccessful trial steps.
2. Keep the same initial vector, handedness, objective and data. Increase only the line search allowance to 100. Then use double precision throughout the likelihood, first with rounded spectra and basis, then with unrounded inputs. Use tight tolerances for the double precision fits. Check the derivative numerically. Restart the unrounded fit at the archived solution as an additional diagnostic.
3. The primary numerical check uses the unrounded double precision fit from the original start. Require a normal stop, a finite result, maximum absolute gradient below 1e-6 and central difference disagreement below 1e-6. Check a possible noise threshold before choosing a difference step. Report any failure. Do not select fits by controller performance.
4. Replay the original and the alternative fits on the same 50 starts and five matched noise draws, with the original training partition and 25-image cap. Compare raw pixels, actions, first-jump residuals, paths and exact stops in both schedules. Draw 0 remains primary. Recalculate the original seven-date rule. Report any changed decisions even if the primary estimate stays the same.
5. Bound the primary statistic and each leave-one-date-out mean over every allowed first action on volume 02, with all other results fixed. This is a sensitivity bound, not a population confidence interval.

This check supplies no new specimens or independent validation.
