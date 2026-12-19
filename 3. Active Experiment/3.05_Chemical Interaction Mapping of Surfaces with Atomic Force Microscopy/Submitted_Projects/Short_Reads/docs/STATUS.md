# Autonomous development status (read this first when you are back)

**English** | [中文](STATUS_CN.md)

Last update: P13 done; numbers in the reports corrected after an independent audit.

## Current queue

| # | Task | Status | Result |
|---|---|---|---|
| A | P12 coarse scan + reallocation | Done, not adopted | Won only 3 of 10 pairs, see [report](../reports/allocation/README.md) |
| B | P14 self-calibrated confidence | Done | At 0.01 Hz noise, coverage 95–99 % (pointwise) and 86–99 % (whole curve) without ground truth; too narrow without noise, too conservative at high noise. See [report](../reports/selfcal/README.md) |
| C | P15 precision stopping (your idea) | Done, prototype | A 4 meV target stops in 4–13 s (the fixed scheme needs 25.6 s), actual error 0.9–1.2 meV; a 3 meV target stops at 4 s and 40 s for the two seeds; for ≤1.5 meV it correctly answers "not reachable"; too conservative at high noise. See [report](../reports/precision/README.md) |
| D | P16 physical model of the background | Done | Does not follow the macroscopic van der Waals 1/d law; the exponential form fits best (λ ≈ 5 Å, error 4 meV); about 2.2 meV lies beyond the 30 Å cut-off. See [report](../reports/bulk_model/README.md) |
| E | P13 synthetic-sample validation | Done | Sampling, confidence (coverage 96.7 % and 99.6 % at realistic noise) and apex separation all carry over to a new sample; the new bottleneck is the far tail in the inversion, 59 % of which can be corrected. See [report](../reports/synthetic/README.md) |
| F | English submission document | Waiting to write together | – |

## Done (main branch)

P4–P11, see [README](../README.md) and [DEVELOPMENT](DEVELOPMENT.md). Best result: 0.576 meV at 25.6 s (smoothed reference).

## Log

- Started P12: spend about 1.5 s on an 8×8 coarse scan at 4 heights to estimate, per height, the signal strength, texture, read noise and spatial scale; then use the GP posterior variance and the sensitivity of the SJ inversion to decide how many points each layer gets and how long each point dwells.
- P12 done: coarse scan + planning won only 3 of 10 pairs, not adopted. Lesson: planning needs a reliable error predictor, so P14 comes first.
- P14 done: the error bars were too narrow because errors in neighbouring far-field layers are highly correlated. Estimating the inter-layer correlation from leave-one-out residuals gives about 95 % coverage at realistic noise without ground truth.
- P15 done: precision stopping works. It saves a lot of time for loose targets; the plateau of about 0.8–1.1 meV in actual error is systematic, and with the "refinement floor" the loop does not over-claim precision, but coverage for a 2 meV target is still insufficient.
- P16 done: the bulk background follows an exponential decay (λ ≈ 5.05 Å), not the 1/d van der Waals form of a macroscopic tip; as a by-product, the far cut-off bias was quantified at about 2.2 meV.
- P13 done: the whole pipeline holds on the synthetic sample (0.12 meV, coverage 97–100 %, apex error about 5 %). New finding: the largest error in the absolute potential comes from the zero-tail assumption of SJ (10.8 meV); exponential extrapolation lowers it to 4.4 meV; on CoPc this correction is about 17 meV.
- pipeline.py gained an `--absolute` option that outputs the tail-corrected potential. A 12.8 s scan gives λ = 6.07 Å and a shift of −16.9 meV at Z = 0, consistent with the dense data.
- An independent agent checked every number in every report against the CSVs and found 10 issues: the "4–13 s" of P15 holds only for the 4 meV target; the tail values of P13 and P16 looked contradictory but are two different quantities; and several statements were overstated. All fixed.

## When you are back

1. Read this file and the stage table in the [README](../README.md) first.
2. Write the English submission document together. Suggested storyline: short-dwell inversion + layer-change waits → wide GP → apex/background separation → current-based drift gauge → self-calibrated confidence → precision stopping; plus the two findings on the texture floor and the far tail.
3. Possible next steps: fix the GP noise term with repeated reads to improve the over-conservative band at high noise; choose each round between "refine" and "repeat far-field measurements"; lateral drift.
- P17 done: the inversion formula is fixed. On the synthetic sample, the error from the inversion drops from 10.8 meV to 0.0003 meV (verified with an independent forward model, not circular). The absolute CoPc potential at Z = 0 is about 35 meV deeper.
- P18: found the root cause of the over-wide error bars at high noise (degenerate far-field GP fits). A physical floor "length ≥ height" halves the band at high noise and keeps it trustworthy, but makes it over-confident at medium noise, so it is kept as an option, not the default.
- P19: the statistical-confidence item is done. A method that uses no ground truth gives full coverage of the 95 % whole-curve band without noise, at 0.01 Hz, at 0.05 Hz and on the synthetic sample, with half-width 3–5 meV, at the cost of being conservative.
- Plugged the P19b band into precision stopping (observation only): full coverage at 33×33, 88–100 % at 17×17; 9×9 is too coarse and failed once, so the scan should reach at least 17×17 before stopping.
