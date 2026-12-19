# Safeguard audit: summary

Simulation-only stress tests. Two benchmarks, reported separately and never
pooled. Design frozen in `PROTOCOL.md` (time and hashes in `FREEZE.txt`)
before any new endpoint was computed. All numbers below are in `results.json`
and are reproduced by `safeguard.py --verify`. Rates are family-weighted
percentages with 95% family-bootstrap intervals; native renderer unless stated.
`changed3` is the equal mean of the epsilon, hopping and both backgrounds.
`stable` (fixed material) is always separate.

## Answer

No fixed cut learned from familiar fields was a remedy under an unseen
simulation condition (a reversed numerical path in `paths`, an absent solver
in `third`). Remedy means false calls controlled at 5% (upper interval
limits, `changed3` and `stable`) while keeping at least 50% of true 0.02
degree changes. Count: 0 of 15 rule/detector/calibration combinations in
`paths` and 0 of 28 in `third`, in both renderers. In `paths` (native) no
rule was even controlled on the reversed path, whatever the sensitivity.

On the reversed numerical path the obstacle is the score, not the calibration.
With hindsight on the reversed-path labels, the best single cut that holds 5%
in both contexts keeps 8.0% of true changes for the original detector
(re-optimised interval 4.1 to 14.8) and 4.3% for the mixed detector (1.7 to
14.6). At the zero cut on the familiar path the same detector finds 90.7%.
Allowing a rule to also reject extreme scores (a band) gives 8.0% and 7.7%.

## Part 1. Primary risk, recomputed independently (`paths`, original, cut 0)

| False calls, same twist | UA (self) | U0 | D | D minus U0 |
| --- | ---: | ---: | ---: | ---: |
| Three changed backgrounds | 4.84 | 3.95 | 24.42 | +20.47 [17.36, 23.73] |
| Fixed material (`stable`) | 0.44 | 3.16 | 81.26 | +78.11 [62.32, 91.11] |

All 11 families move in the same direction in both rows. Every stored value
matches to 1e-12. The 24.42% is not uniform across backgrounds. Under D it is
62.1% for epsilon only, 5.9% for hopping only and 5.3% for both (U0: 6.7,
2.9, 2.3). Point values from the registered summary; no new intervals.

## Part 2. `paths`: thresholds learned on U0, other families only

Original detector. Each row is evaluated on held-out families.

| Rule (cut) | U0 changed3 | U0 stable | U0 sensitivity | D changed3 | D stable | D sensitivity | U0 / D verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| zero (0) | 3.95 [1.81, 6.82] | 3.16 [0.38, 6.94] | 90.7 | 24.42 [19.55, 29.71] | 81.26 [65.23, 94.68] | 85.0 | indeterminate / violated |
| q95 (-1.15 to -0.43) | 5.24 [2.50, 8.96] | 3.66 [0.57, 7.83] | 93.0 | 27.32 [21.96, 33.26] | 83.07 [67.16, 96.00] | 87.5 | indeterminate / violated |
| registered safer (2.49) | 1.25 [0.20, 2.99] | 2.21 [0.00, 6.00] | 79.5 | 13.49 [9.28, 18.31] | 65.43 [47.46, 81.82] | 69.3 | indeterminate / violated |
| cell95 (2.63 to 4.71) | 0.86 [0.00, 2.55] | 1.52 [0.00, 4.55] | 48.0 [40.7, 56.0] | 2.95 [0.41, 7.16] | 26.96 [12.75, 42.93] | 26.3 | controlled / violated |
| maxneg (4.91 to 4.95) | 0.02 [0.00, 0.06] | 0.00 | 28.2 | 0.27 [0.00, 0.69] | 9.52 [2.39, 19.19] | 11.3 | controlled / indeterminate |

- Across families on familiar physics: a nominal 5% cut is not guaranteed
  (q95 5.24, upper limit 8.96; worst family-by-context cell 38%). The
  conservative worst-cell cut is controlled and costs 43 points of
  sensitivity (90.7 to 48.0, just under the floor).
- On the reversed path: every familiar cut fails or is empty. The most
  conservative cut familiar data can motivate still calls 9.5% of unchanged
  material and finds 11.3% of true changes.
- Hindsight ceiling under D: 8.0% (4.1 to 14.8) with both contexts; 41.8%
  (32.0 to 54.2) if the fixed-material context is ignored, with 40.1% false
  calls there. Fixed material is the binding constraint.
- Overlap check (`strict`, at least 4 families and 468 blocks left): no
  verdict on D improves. maxneg becomes violated (stable 17.6 [7.8, 28.0]).
- Uniform renderer: same conclusion, ceiling 5.4% (3.2 to 8.5). The only
  controlled rule there is mixed maxneg, at 1.9% sensitivity.

## Part 3. `third`: solver HF absent from all training (separate experiment)

| Detector (familiar solvers) | Zero cut, HF changed3 | q95, HF changed3 / sensitivity | cell95, HF changed3 / sensitivity | Hindsight ceiling on HF |
| --- | ---: | ---: | ---: | ---: |
| frozen (LMF) | 31.7 [26.4, 37.8] | 25.4 [19.8, 31.8] / 77.7 | 9.7 [5.5, 14.4] / 55.7 | 27.5 (6.8 to 52.4) |
| mixed (LMF, HF2) | 38.5 [31.4, 46.7] | 22.5 [15.4, 30.8] / 69.0 | 6.7 [2.9, 11.4] / 24.9 | 13.3 (3.6 to 46.3) |
| only (HF2) | 29.7 [21.1, 38.9] | 23.6 [14.9, 33.2] / 50.8 | 2.1 [0.1, 5.1] / 7.3 | 14.1 (7.5 to 30.6) |
| pooled (LMF, HF2) | 29.9 [24.1, 36.5] | 11.6 [7.1, 16.9] / 68.0 | 0.4 [0.1, 0.8] / 14.7 | 49.97 (41.5 to 64.7) |

- Fixed material is not the problem here: HF `stable` false calls at the zero
  cut are 0.7 to 1.6%. The failure sits in the changed backgrounds. This is
  the opposite pattern to `paths`, one more reason not to merge the two.
- Control alone is achievable (pooled cell95 0.4%, maxneg in all detectors),
  but only at 0.2 to 14.7% sensitivity.
- The pooled ceiling sits at the floor (49.97%). It does not decide either
  way, and it needs HF labels to find. Ceilings are unstable across families.
- Uniform renderer: a useful hindsight cut exists for frozen (68.6, 42.3 to
  79.6) and pooled (59.4, 41.7 to 71.9). No familiar rule finds it. Closest:
  pooled q95, 7.5 [3.8, 11.8] false calls, 69.1 sensitivity, indeterminate.

## Why a threshold cannot fix it

A cut moves along one score. It can only trade false calls for misses at the
rate the score allows. Under the reversed path, unchanged-material scans get
scores as high as true angle changes, so the two overlap heavily (hindsight
ceiling 8%). Calibration data from the familiar path contain no such
negatives: 9.5% of reversed-path unchanged scans exceed even the largest
familiar negative. No quantile of familiar data can anticipate that shift.
This describes the tested detectors and simulations. Protection has to come from
evidence beyond this one score, or from reporting the call as conditional on
the simulation choice.

## Wording to correct in the write-up

1. "A threshold fixed in advance reduced false alarms from 493 to 66" holds
   on the path and solver used to build the detector. Under the reversed path
   the same cut leaves 13.5% and 65.4% (fixed material). Say so next to it.
2. "Training across two physical models improved transfer to the second
   model": the second model was in that training set. Call it recovery after
   exposure, not transfer. On the absent third solver the registered summary
   gives AUC 0.757 for the two-model detector against 0.805 for the original
   (difference -0.048, interval -0.084 to -0.008), and 38.5% false calls.
3. Do not describe the path effect as arising "when one or both other
   parameters change". It is the unchanged and epsilon-only backgrounds.
4. "Pooled beats mixed" on HF is true for ranking and for the ceiling. It is
   not a safe operating point: 29.9% false calls at zero.
5. Real devices: 0.06065 is the sealed blind error and is worse than the
   constant 1.05 (0.045). Keep later projected or re-evaluated angles out of
   that sentence and do not call them recovered. The published angles are the
   authors' reports, not ground truth, and were not re-checked in this audit.
6. No statement here supports physical hysteresis or any device claim.

## Limits

Eleven and twelve families are the effective sample sizes. Folds share
calibration families. Coordinates were used in earlier development. The
support-filtered subset was not analysed. Hindsight ceilings are optimistic
by construction. One labelling change was made after the first run (JSON key
`remedy` renamed `controlled_and_floor`, with remedy lists restricted to the
unseen arm as the protocol defines). No rule, endpoint or number changed.

## Run

    python -I safeguard.py --paths <paths dir> --third <third dir> --out results.json
    python -I safeguard.py --paths <paths dir> --third <third dir> --out results.json --verify

numpy and the standard library only. One thread, about 30 seconds. Inputs are
read in place. Files: `PROTOCOL.md`, `FREEZE.txt`, `safeguard.py`,
`results.json`, `SUMMARY.md`.
