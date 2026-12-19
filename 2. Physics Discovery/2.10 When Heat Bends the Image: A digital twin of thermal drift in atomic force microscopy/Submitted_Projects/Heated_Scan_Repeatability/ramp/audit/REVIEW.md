# Independent audit of the 20F cold ramp

**The registered comparison passed.** On simulated holders with one 25% corner-contact loss and a 3 mK absolute bound on measured temperature rise, the signed-contrast rule flagged 820 of 1,024 changed presentations by second five. The common-rate rule flagged 690 and the point envelope flagged 540. The paired gain over common rate was 12.695 percentage points, with a 95% holder bootstrap interval of 10.645–14.844 points. The preregistered lower bound needed to exceed 10 points. No rule flagged a healthy holder through second 20 at either error allowance. Each allowance used the same 256 independent holders. The exact one-sided 95% upper limit for a given rule and allowance is 1.1634% on this distribution.

## Practical reading

An operator could flag an inconsistent heater response for inspection during the programmed ramp. All rules used the same simultaneous four readings once a second from a cold start. All consumed the same 20 s record. At 3 mK and 25% loss the average warning time with misses charged 20 s was 4.65 s versus 8.08 s for the common-rate rule. This is a difference in detection delay. Actual time saved, safer restarts and recovered scans were not measured.

The four sites are repeated alternatives within each of 256 independent holders. Signed found one extra site by 5 s on 80 holders, two on 22 and three on 2. The remaining 152 tied. Signed retains every common-rate alert by construction. The lack of reversals follows from that nesting.

| Loss and allowance | Point by 5 s | Common by 5 s | Signed by 5 s | Signed by 20 s | Missed by signed at 20 s |
|---|---:|---:|---:|---:|---:|
| 10%, 1 mK | 44 | 53 | 72 | 799 | 225 |
| 25%, 1 mK | 716 | 908 | 972 | 1,024 | 0 |
| 50%, 1 mK | 1,024 | 1,024 | 1,024 | 1,024 | 0 |
| 10%, 3 mK | 15 | 16 | 20 | 367 | 657 |
| 25%, 3 mK | 540 | 690 | 820 | 1,015 | 9 |
| 50%, 3 mK | 1,023 | 1,024 | 1,024 | 1,024 | 0 |

Each row represents 1,024 changed presentations. At 25% loss and 3 mK the signed five-second counts in SW, SE, NW and NE order were 243, 214, 212 and 151 out of 256. Seven NE and two SE cases remained undetected by second 20. At 10% loss and 3 mK only 10 SE and nine NE cases were detected even by second 20. The common-rate rule already found every 50% loss by second five. These boundaries preclude treating silence as assurance that calibration holds.

## Scope and information

The cold apparatus, known 0.5 K/s ramp, nominal common passive graph, exact 1 Hz sampling and specified discrete lags matter. The common thermal rate multiplies both forcing and thermal relaxation. The 36 independent gains on the input and the one common thermal rate stay fixed throughout the record and are each in [0.95, 1.05]. A lost contact reduces both its heater forcing and diagonal leakage. The error bound applies after removing the cold baseline. A bound on each absolute temperature read alone would not justify that same bound on their difference. Errors of the same shape were reused across matched cases and allowances.

The detector proposes contrasts using the four public corner locations and three candidate losses before generating any cases. It has no access to a case's actual loss, affected corner, gains, clock or error signs. This is a targeted model-consistency check. A contradiction can have other causes, including unexpected initial temperature, errors outside the stated bound, incorrect lag or an invalid thermal model. The result does not identify the faulty site.

## Verification

The verifier checked the source, closure and trial manifests and the frozen contrasts against the log and final archive. It reconstructed the nominal graph, capacities, source strengths and lag parameters. For holder indices 0, 1, 127 and 255 it recomputed all 13 physical traces with an augmented state matrix exponential in physical coordinates. The maximum discrepancy across these 52 traces was 6.67 × 10⁻¹⁴ K or less. It also computed the nominal per-source response matrices with this direct method at all nine thermal rates.

The check of signed bounds is independent of LP optimality. For a nonnegative ramp in this passive network the step response matrix has derivative in time given by a nonnegative heat propagator times a nonnegative source. Its integrated response therefore increases with the common rate. For a modal eigenvalue λ the ramp response is the integral from 0 to t of (1 − exp(−rλu))/(2λ). Its second derivative in r has magnitude at most min(λt³/6, 1/(0.95³λ²)). The verifier propagated the absolute bound through the positive sensor lag, then applied the linear interpolation remainder on each rate interval. For each contrast it formed the signed coefficient of each source first and chose the source endpoints according to sign. A contrast with absolute weights summing to at most one preserves the per-reading error bound. The resulting intervals are conservative necessary checks. Passing them does not exhibit a single physical source vector satisfying every observation. The numerical padding is a convention, without a formal floating-point proof.

All 240 contrasts passed the weight and zero-future-coefficient checks. Independent successive intersection of the allowed rate intervals reproduced all 19,968 first-warning decisions including sentinel 21. All 24 outcome rows and all 12 paired comparisons matched. The 10,000 saved multinomial rows each summed to 256. Reapplying those integer weights at the whole-holder level reproduced the percentile interval and gate. No new random draws, LP fits, study imports or hardware use. The single low-priority worker finished on its first attempt in 0.583 CPU s.
