# Independent 17P review · Should the operator wait four seconds per return?

**No demonstrated reason to give up four seconds of specimen trace.** The proposed four-second stop failed its absolute power criterion and failed to improve on the strongest two-second methods. For the registered six-second response window, all four paired intervals include zero and exclude the requested ten-point improvement. The numerical audit passed.

## Matched comparison

All four primary conditions use the same 512 simulated holders. Each scan costs 272 s and 19,267 addresses. A correct warning had to come first, follow an affected patch and arrive within 84 s of the true onset. After a six-second response, at least 20 s had to remain at the first complete row. The control below is the leading method from 78 alternatives on the two-second central and capped schedules. The bootstrap reselected the strongest alternative within every draw.

| Imposed motion, 0.06 nm/s | Four-second fusion | Best two-second control | Paired gains / reversals | Difference in points [95% bootstrap] |
|---|---:|---:|---:|---:|
| Contact-specific | 397 | 405, Bayesian | 22 / 30 | −1.56 [−4.30, +0.98] |
| Contact-specific with lag | 395 | 407, Bayesian | 22 / 34 | −2.34 [−5.27, +0.39] |
| Continuous ramp | 361 | 354, fusion | 17 / 10 | +1.37 [−0.59, +3.32] |
| Continuous ramp with lag | 357 | 347, fusion | 24 / 14 | +1.95 [−0.39, +4.10] |

Each leading two-second method used a central pause. The lowest conservative exact lower limit across the registered two-second rival tests was −6.63 points. With the favorable threshold stress test, the limiting lower bound fell to −15.73. None of the named groups cleared its relative margin.

With fusion fixed, four-second versus two-second stops gained only 3, 8, 7 and 10 warnings. The three-second clock with fusion gave 397, 393, 359 and 360. The stronger of the two other four-second placements gave 397, 403, 351 and 350 at their leading scores. No timing or estimator was uniquely superior.

## Cost and limits

The four-second design has 130.4 s of specimen trace, compared with 132.4 s for three seconds and 134.4 s for two. The additional cost relative to two seconds is 2.98% of trace. The predicted 1.52% increase in independent white-noise SD is a model calculation. No specimen image-quality change was measured.

The two- and four-second approaches issued at identical times. The four-second design could observe a complete affected visit on only 491 holders, versus 502 on the shorter design. Both could observe a portion of a continuous ramp in all 512. The final four-second alert arrived at 237.1 s. A six-second response left 20.671 s from the next complete row, with only 87.5 ms of additional response tolerance before advancing another row. The corresponding response tolerance was 6.80625 s total with three-second stops and 6.7125 s with two-second stops.

All ten quiet checks passed. The largest one-sided 95% false-warning upper limit was 3.04%, and no registered fit failed. All four primary sensitivity lower limits were below 80%, ranging from 66.21% to 74.29%.

## Two diagnostic failures outside the calibration menu

- **Motion stops with acquisition.** When the programmed motion stopped during the added delay, four-second fusion detected only 7/512 instead of 397/512. Exactly 390 previously detected cases were lost, with zero newly detected. For comparison, two-second central fusion detected 36 and two-second capped fusion detected 47. Additional waiting is informative only to the extent that motion accumulates during the pause.
- **Restart discontinuity.** A 0.05 nm step after an individual pause longer than 50 ms produced 7/512 false warnings on four-second central fusion, 18/512 on three-second central fusion and 32/512 on two-second central fusion. For the two-second stop the upper limit reached 8.30%. The capped and uniform schedules had no pause long enough to trigger this intervention. Their jump-case observations were identical to baseline and should not be presented as evidence of detecting or correcting a jump.

Both diagnostics are separate from the formal gates. The apparent two-second cost advantage cannot justify an unconditional recommendation for a physical microscope.

## Verification

The verifier checked 176 fit, 1,024 calibration and 512 test holders, 120 response comparisons, 1,165 nominal score contrasts, 7,456 threshold-bin comparisons and all 12 exported prefix fits. On two archived holders it reconstructed 132 observation packets. The imposed waiting bias spanned 0.020, 0.030 and 0.040 nm peak-to-peak for two, three and four seconds. The largest discrepancy across intervention reconstructions was below 10⁻¹⁴ nm. Both raw holders shared the same fault direction and had opposite nuisance signs. These raw checks do not independently reconstruct every simulated holder.

The first reviewer stopped before loading scores on an outdated expectation of five exported schedules. The corrected reviewer checked all six. The original sources and log are in first_check. The study was unchanged and never repeated. See AMENDMENT.md, receipt.json, stress.json, threshold_review.json and comparison.json.
