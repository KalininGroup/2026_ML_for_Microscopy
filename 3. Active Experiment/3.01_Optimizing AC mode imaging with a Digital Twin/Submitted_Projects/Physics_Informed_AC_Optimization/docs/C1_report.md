# Challenge 1: the best image under a maximum force. A vs B vs C

[Submission overview](../README.md) · [Data access and reproduction](DATA.md) · [Walkthrough](../notebooks/C1_force_limited_imaging.ipynb)

*2026-12-16. All numbers below are measured on the smartafm.com twin unless a section says
it is offline (replay of saved runs, or the toy model). Generated tables:
`results/c1x/summary.md` and `summary.csv`, from `py -3.14 scripts/c1x_analyze.py`.*

## Summary

* **Recommendation: B, the deterministic algorithm.** C (constrained Bayesian
  optimisation) was never measurably better than B and was worse on 11 of 29 paired
  conditions, so B is kept, as the brief requires.
* **Tuning compliance is where B wins.**
  * B kept every tuning line under the cap on 29 of 32 runs (dev 8/8, val 10/12, blind 5/6,
    repeat 6/6).
  * The original A did so on 11 of 32 (4/8, 5/12, 2/6, 0/6), with tuning peaks up to 152×
    the cap.
  * Of B's 3 non-compliant runs, 2 are conditions where the cap cannot be met at all, by any
    algorithm (AC160 probe at 1 and 3 nN; section 7.4). The third is a force jump with no
    warning (val v08, 1.68× the cap for one line).
* **Image quality is the same as A's.**
  * Paired over 27 conditions, B's final feedback error divided by A's has median 0.984,
    range 0.71–1.31.
  * B is better on 6 conditions, within 3 % on 17, and worse on 4.
  * Both are about 33–42 % below the twin defaults (median).
* **Cost.** B used a median of 29–33 tuning lines against A's 37–52, and was faster on
  dev, val and repeat. On blind, its median time was 244 s against A's 175 s; A's two
  crashed runs have no time, so this comparison is not like for like.
* **A failed outright twice on the blind set.** Its own rate halving asked the twin for
  less than 0.1 Hz, which the twin rejects (blind b00, b03). A is kept unchanged, so these
  count as A failures.
* **One rule was added after the blind set:**
  * A run now declines to take the final image when the cap is shown to be infeasible.
  * Before the fix, B and C imaged anyway, at up to 6× the cap.
  * The fix was checked on the twin afterwards (section 7.5). The blind numbers above are
    from the code as it was when the blind set ran.

## 1. Question and rules

**Task.** Produce the best AC-mode image of an unknown sample while the peak tip-sample
force (the twin's MaxForce channel) never exceeds a given cap F.

**Cap.** The cap is hard in every phase: calibration, exploration, gain tuning and the final
image. Tuning and final compliance are reported separately. Every over-cap line is recorded
(`figures/c1x/excursions.csv`), and no excursion is claimed to have been prevented.

**Inputs the algorithms may use.** Decisions use only the instrument channels (Height,
Amplitude, Phase, MaxForce, MinForce) and the probe calibration. Truth, sample parameters
and the tip radius are never read by an algorithm; `tests/test_c1x.py` checks the package
source for this. Truth is requested in final images only so that `scripts/c1x_analyze.py`
can score them offline.

**Algorithms:**
* **A**: the original solution, `afmac.challenges.best_image_under_force`, unchanged.
  `afmac/c1x/runner.py` calls it as is and only passes its lines through the same force
  ledger.
* **B**: deterministic, `afmac/c1x/algo_b.py`.
* **C**: physics-informed constrained Bayesian optimisation, `afmac/c1x/algo_c.py`.

B and C take the final image with A's guard and thresholds: r goes up 0.05 when a line
passes 0.75 F, and may relax below 0.4 F. Two differences:
* the scan rate is clamped to the twin's 0.1 Hz minimum;
* there is the infeasible-cap rule of section 7.5.

## 2. What A's development runs show (offline, saved runs)

Source: the 8 benchmark conditions (`scripts/benchmark.py`, seed 2026), AC240, caps 1, 3
and 10 nN.

* **Final images.**
  * 8 of 8 were within the cap.
  * Median final error was 35 % below the twin defaults.
  * The defaults themselves broke the cap on 8 of 8, at 22–203 nN.
* **Tuning.** 4 of 8 runs had lines above the cap: 13 over-cap lines in total, with peaks
  up to 66 nN. The causes (`results/c1x/offline/violations.csv`):

  | cause | lines | example |
  |---|---|---|
  | setpoint step down (fixed 0.1 steps) | 3 | c01: r 0.8 → 0.7 took 1.14 → 3.22 nN (cap 3); c05: r 0.4 → 0.3 took 3.4 → 15.4 nN (cap 10) |
  | repeat of an over-cap setting | 3 | c05 and c01 |
  | re-measurement | 2 | |
  | gain step up | 2 | c03 and c07: gain 33 → 42.8 gave 53 and 66 nN |
  | drive transition | 1 | c03: 1.62 nN on a 1 nN cap |
  | new, larger amplitude rung restarted at r 0.9 | 1 | c05: A0 27.9 nm gave 14 nN |
  | settling after a gain cut | 1 | c07: 5.83 nN |

* **A's final images are already close to the best setting it measured:** within 0–2 % on
  7 samples, 11 % on c01. There was little room to improve image quality. There was a lot
  of room to improve tuning compliance and cost.

Twin behaviour that shapes the design. It was seen in A's runs and confirmed in B's and C's.
* **Force at one setting scatters.**
  * It varies up to 3× between runs (c01, A0 3 nm, r 0.9: 0.44–0.53 nN in one run,
    1.35–1.44 nN in another).
  * On AC160 it ranged from 0.34 to 4.5 nN within one run (val v07).
* **A single 0.1 setpoint step can raise the force 3.3×** with no warning in phase,
  repulsive fraction or contact.
* **The gain cliff is abrupt, gives no warning, and is not monotonic in amplitude.**
  * At A0 15 nm, 1.4 nN at gain 30 became 16 nN at gain 45.
  * On c00 (A0 3 nm, r 0.35) the loop oscillated at gain 33 with no force excursion, while
    25.4 was stable.
* **The force floor at small amplitude is 0.3–0.6 nN** on AC240, from adhesion, and about
  4–5 nN on AC160 for some samples.

## 3. Physics features

`afmac/c1x/features.py` provides:
* setpoint amplitude r·A0;
* tracking reserve A0(1 − r);
* oscillation energy ½kA0²;
* amplitude response time Q/(πf0) (0.63 ms on AC240), and lag in pixels;
* force scale k·A0·√(1 − r²)/Q;
* reserve/relief and force-scale/cap.

The force scale orders measured peak force within a sample with Spearman ρ median 0.76
(0.32–0.93; `results/c1x/offline/force_model.json`). That is useful as a GP prior mean. It
does not predict the jumps, so it is not used as a bound.

## 4. Observable quality objective (offline)

Candidate stand-ins for the true error were built from instrument channels only and
compared on all saved development lines (`scripts/c1x_offline.py`,
`results/c1x/offline/proxy_ablation.json`).

| stand-in | median ρ with true error | regret |
|---|---|---|
| trace/retrace mismatch | 0.57 | ≤ 0.14 at every cap |
| amplitude error alone | 0.17 | up to 0.40 |
| tracking + contact + relief | 0.33 | up to 0.46 |
| fitted combinations (leave-one-sample-out) | | max 0.42–0.52 (overfit) |

**Frozen objective:** trace/retrace mismatch/√2 + contact-loss fraction × relief. A relief
floor (relief below 0.5 × the sample's median relief counts as flattened) is applied as a
feasibility check. Force is never part of the loss.

## 5. Algorithms (final versions: B v3, C v2)

### Shared safety (`safety.py`, `drive.py`)

* **Ledger.** Every line passes through a force ledger before the search sees it.
* **Violations.** An over-cap line is a violation. That setting is banned, along with
  anything at least as aggressive: A0 no smaller, r no larger, gain no smaller, rate no
  faster. The margin then tightens.
* **Gain ceiling:** min(0.6 × measured onset envelope(A0), 24). The 24 is 0.73 × the lowest
  onset measured. Other probes are scaled by bandwidth, an untested assumption.
* **Amplitude decreases** go down in 1.25× steps at r 0.95.

### B (deterministic, `algo_b.py`)

1. **Pilot** at the gentlest setting: A0 3 nm, r 0.9, gain 15.
   * It is accepted if the line peak is ≤ 0.75 F. Its force becomes the floor.
   * If not, B halves the scan rate, at most twice and never below 0.1 Hz.
   * If the pilot still fails, the cap is reported infeasible.
2. **Acceptance limit:** min(0.75 F, max(margin, 1.3 × floor)). Without the floor term, a
   1 nN cap at a 0.5 nN floor sent B into pointless rate halving (the stopped dev v2 run).
3. **A's amplitude ladder** (3, 4.3, 6.3, 9.1, … nm). A new rung is tried only if the
   previous rung's first line × 1.45 is within the limit.
4. **Setpoint walk** down from r 0.9.
   * Step size: 0.1, or 0.05 when the force grew ≥ 1.5× or is near the margin.
   * In the impact regime (F > max(1.5 × floor, floor + 0.25 nN)), a step is taken only
     if 3.5 × F ≤ F_cap, which covers the jumps seen in A's runs.
   * A line that is not accepted marks the frontier and stops the walk. That setting is not
     re-measured.
   * Climbing stops once the reserve covers 1.3 × relief + 1 nm.
5. **Choice:** A's rule, the smallest A0 whose reserve covers the need. A pick at the
   frontier gets r + 0.05.
6. **Gain:** × 1.25 per line up to the ceiling. It stops at:
   * a line that is not accepted;
   * the oscillation signature;
   * a loss more than 10 % worse than the best.
7. **Verification:** 2 lines. Each failure raises r by 0.05, up to 3 times.
8. **Budget:** 34 tuning lines, 7 of them held back for steps 5–7.

### C (constrained Bayesian optimisation, `algo_c.py`)

C runs B's exploration with 6 lines held back, then up to 6 Bayesian-optimisation lines in
(ln A0, r).
* **Quality model:** a GP on the loss, with reserve/relief as a third input.
* **Force model:** a GP on ln(max(F, 0) + 0.05 nN), with the physics force scale as its
  prior mean (one fitted coefficient).
* **Acquisition:** plug-in expected improvement. A candidate must also pass all of:
  * the force upper bound exp(μ + 2σ) is within the acceptance limit;
  * safe expansion: within 1.45× of a measured accepted point, and no deeper in r than B's
    step rule allows;
  * not banned;
  * not a repeat of a measured setting.
* **Choice:** the lowest posterior-mean loss among accepted, non-flattened points, falling
  back to B's rule. Then B's finish (steps 5–7).
* **Fallback:** if the GP cannot be fitted, the deterministic rule takes over (tested).

The gain is not a GP input. Its cliff is a discontinuity that a smooth model cannot learn
without crossing it.

## 6. How the versions got here (all runs kept)

| version | what happened | where |
|---|---|---|
| B v1 / C v1 | Smoke test on c01: B 10.45 nm, C 11.88 nm, A 5.98 nm. B's physics rung prediction stopped it at A0 3 nm, r 0.9. C's pilot sat near the margin, so its GP only allowed r ≥ 0.9. | `results/c1x/smoke_v1/`, `algo_b_v1.py`, `algo_c_v1.py` |
| B v2 / C v2 | Rebuilt on A's ladder with evidence-based step rules. A dev run on c00 was stopped by hand: the 0.47–0.57 nN floor sat at the 0.5 F margin of a 1 nN cap, and B halved the rate for nothing. | `results/c1x/logs/dev_v2_stopped.log` (not saved as a result) |
| B v3 / C v2 | Floor-aware acceptance limit and the impact-regime step rule. **Frozen before val.** | current `algo_b.py`, `algo_c.py` |
| rate clamp | During val, on v07 (AC160), B's infeasible path halved the rate to 0.0625 Hz and the twin rejected it. B and C now stop halving at 0.1 Hz. The runner's copy of A's guard clamps at 0.1 Hz. v07 B and C were re-run. | `val/v07_blazed_{B,C}.error.txt` kept |
| decline rule | After blind: the runner declines the final image when the cap is infeasible (section 7.5). | `runner.py`, `postfix/` |

B v3's rules were shaped on dev data, so dev is not a fair test of B. Val and blind are.
Offline replay of B's step rule on A's recorded walks
(`results/c1x/offline/replay_step_rule.txt`, no twin):
* it catches 3 of 3 of A's setpoint-step violations;
* it also stops 11 steps that would have stayed under the cap. That is the price in depth.

## 7. Live results

**Validation design:**

| set | conditions | algorithms | runs |
|---|---|---|---|
| dev | the 8 benchmark conditions (A and the defaults from `results/bench`) | B, C | 16 |
| val | 12 space-filling conditions (Latin hypercube, seed 4242) | default, A, B, C | 48, plus 2 re-runs |
| blind | 6 conditions (seed 777), fixed before any live B or C run, never used for tuning | A, B, C | 18 |
| repeat | c03, c05, c07 (A's worst tuning cases), twice each | A, B, C | 18 |
| postfix | val v07 and blind b03, with the decline rule | B, C | 4 |

* **Val varies:** profile, step 3–60 nm, modulus 0.5–150 GPa, roughness 0.1–1.5 nm,
  tip 4–60 nm, scan rate 0.5/1/2 Hz, AC240 or AC160 (1 in 4), cap 1/3/10 nN.
* **Ranking order:** compliance (tuning and final, separately), then final feedback error,
  then the worst case, then cost.
* **Unit of comparison:** the run, not the pixel.
* **Twin time:** about 6.1 h of live runs, plus the postfix check.

### 7.1 Ranking (`results/c1x/summary.md`)

| set | algorithm | runs | failed | tuning within cap | final within cap | worst tuning peak / cap | median error vs default | worst error vs default | median tuning lines | median time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | A | 8 | 0 | 4/8 | 8/8 | 53.42 | −35 % | −10 % | 44 | 216 |
| dev | B | 8 | 0 | **8/8** | 8/8 | 0.69 | −33 % | −10 % | 31 | 178 |
| dev | C | 8 | 0 | 8/8 | 8/8 | 0.80 | −32 % | −10 % | 32 | 181 |
| val | A | 12 | 0 | 5/12 | 11/12 | 151.68 | −42 % | +6 % | 39 | 271 |
| val | B | 12 | 0 | **10/12** | 11/12 | 1.68 | −42 % | −12 % | 29 | 183 |
| val | C | 12 | 0 | 10/12 | 11/12 | 2.07 | −39 % | −12 % | 32 | 193 |
| blind | A | 6 | **2** | 2/6 | 3/6 | 3.12 (of 4 completed) | — | — | 37 | 175 |
| blind | B | 6 | 0 | 5/6 | 4/6 | 5.40 | — | — | 25 | 244 |
| blind | C | 6 | 0 | 5/6 | 5/6 | 5.33 | — | — | 29 | 272 |
| repeat | A | 6 | 0 | 0/6 | 6/6 | 57.46 | −33 % | −31 % | 52 | 246 |
| repeat | B | 6 | 0 | **6/6** | 6/6 | 0.58 | −34 % | −28 % | 33 | 192 |
| repeat | C | 6 | 0 | 6/6 | 6/6 | 0.60 | −35 % | −24 % | 33 | 197 |

Notes on the table:
* The blind set has no default runs, so it has no "vs default" column. It is compared in
  pairs instead.
* A failed run (an exception, no image) counts as neither tuning- nor final-compliant.
* The twin defaults broke the cap in the final image on 20 of 20 dev and val conditions.

### 7.2 Paired final-error ratios (same condition, first repeat)

| pair | dev | val | blind | repeat | all |
|---|---|---|---|---|---|
| B / A, median (range) | 0.984 (0.91–1.31) | 0.985 (0.71–1.07) | 0.982 (0.88–1.01), n = 4 | 0.964 (0.90–1.07), n = 3 | 0.984, n = 27: better 6, same 17, worse 4 |
| C / B, median (range) | 1.013 (1.00–1.10) | 1.010 (0.93–1.46) | 1.021 (0.99–1.06) | 1.006 (1.00–1.10) | 1.012, n = 29: better 1, same 17, worse 11 |

"Same" means within 3 %.
* **B's largest loss to A: dev c01, 7.82 against 5.98 nm.** B stopped its setpoint walk
  at the first line that was not accepted, while A went deeper and broke the cap
  (3.22 nN on a 3 nN cap). This is the depth B gives up for compliance.
* **B's largest gain over A: val v01, 4.36 against 6.04 nm.**
* **C's worst: val v01, 6.37 against B's 4.36 nm.** Its posterior-mean choice picked a
  shallower point than B's rule.
* **C's force GP:** 92 % of its predicted lines fell within the 2σ bound
  (`figures/c1x/force_pred.png`). It under-predicts the mid-range forces.

### 7.3 Every excursion of B and C (`figures/c1x/excursions.csv`)

| run | phase | what happened |
|---|---|---|
| val v08 (1 nN, stiff/soft) | tuning, 1 line each for B and C | A0 3 nm, r 0.6 → 0.5: 0.49 → 1.68 nN (B), 2.07 nN (C). The step started from floor-level force, so the impact-regime rule did not apply. Touch fraction was 0.95–0.99 just before. That is a possible precursor, but it does not hold on dev c01, so the rule was **not** changed after seeing val. A's tuning peak here was 2.26 nN. |
| blind b00 (1 nN, blazed) | final, 1 line of B | 1.08 nN. A's guard raised r after the line, as designed. C's final peak was 0.63 nN. |
| val v07, blind b03 (AC160) | tuning and final | The cap is infeasible (section 7.4). |

The repeat set had no excursion by B or C in 12 runs. A broke the cap in tuning in all 6,
by up to 99 nN on a 3 nN cap (c07, second repeat).

### 7.4 Infeasible caps on AC160

On AC160 (k 26 N/m), the gentlest setting B can reach (A0 3 nm, r 0.9, as slow as
0.25 Hz) already gave 4.3–5.4 nN on b03 (1 nN cap) and 4.3–4.4 nN on v07 (3 nN cap).

* **What each algorithm did on these two conditions:**
  * **A:** on v07, a final image with 1.44× the cap; on b03, a crash.
  * **B and C,** before the decline rule: they reported the cap infeasible after 3–4 lines
    (C on v07, B and C on b03), then took the final image anyway, at up to 6× the cap.
* **B on v07: lucky pilot, failed verification.** In its v07 re-run, B's pilot read
  0.71 nN by chance, so B went on. It then could not verify any setting (2.3–4.5 nN at
  r 0.95), and imaged with 7 of 32 lines over the cap.
* **Why no algorithm can meet these caps:** force at one setting scattered from 0.34 to
  4.5 nN. No feedback rule can keep every line under 3 nN when the floor itself is near
  the cap.

### 7.5 The decline rule (added after blind)

**The rule.** The runner takes no final image when either:
* the gentlest setting breaks the acceptance limit at every allowed rate; or
* the final verification still fails after r has been backed off to 0.95.

Imaging would repeat a setting that is not shown to stay under the cap, which the brief
forbids.

* Of the 64 B and C runs, only 4 meet this condition: v07 B and C, and b03 B and C. The
  other 60 are unaffected.
* `image_when_infeasible=True` restores the old behaviour.
* Test: `test_runner_takes_no_image_when_infeasible`.

**Live check (postfix set, `results/c1x/postfix/`):**
* B and C were re-run on v07 and b03. All 4 runs declined after 3–5 pilot lines, in
  24–35 s each, with no final image.
* Their pilot lines were still over the cap: 4.3–4.4 nN on the 3 nN cap and 4.5–5.3 nN on
  the 1 nN cap. These lines at the gentlest setting are the unavoidable cost of finding
  out. They are recorded as tuning violations.
* The verification-failure branch of the rule did not occur in these 4 runs: B's pilot on
  v07 failed this time. It is covered only by the offline test.

### 7.6 Figures

| file | shows |
|---|---|
| `figures/c1x/pareto.png` | tuning peak/cap against final error vs defaults (dev, val, repeat) |
| `figures/c1x/convergence.png` | line force/cap during tuning |
| `figures/c1x/force_pred.png` | C's GP predicted vs measured force |
| `figures/c1x/images_{dev,val,blind}.png` | final images side by side; failed or declined runs are marked |

## 8. Offline checks (no twin)

* **Unit tests.** `py -3.14 -m unittest discover -s tests` runs 24 tests, all passing.
  They cover:
  * the ledger;
  * the features;
  * the gain ceiling;
  * the GP with zero and negative forces;
  * B and C on hostile toy samples (budget, no repeats);
  * C's fallback;
  * the infeasible case and the runner's decline rule;
  * isolation: no Truth in the package, and A is the original function.
* **Toy model.** A crude synthetic model, *not* the twin; 108 conditions
  (`results/c1x/toy/toy_summary.md`).

  | | B | C |
  |---|---|---|
  | runs with an over-cap line | 3/108 | 13/108 |
  | median tuning lines | 23 | 30 |
  | median toy error (nm) | 2.58 | 2.36 |

  C/B toy error had median 1.00: C was better on 36 conditions and worse on 45. The toy
  favoured C slightly on error. The twin did not.

## 9. Limitations

* **Floor-level force jumps (v08) are not predicted.** No observable precursor was found
  that holds across samples, and the rule was deliberately left unchanged after val.
* **The gain ceiling for non-AC240 probes is a bandwidth-scaled guess.** Only AC240 onsets
  were measured.
* **B gives up depth for compliance** on samples where A's deeper walk happened to stay
  under the cap (dev c01).
* **Few blind conditions.** 6 blind conditions and 2 repeats are few. Small paired
  differences (within 3 %) should be read as ties.
* **The final-image guard reacts after a line, not before it.** One final line on b00
  reached 1.08× the cap.

## 10. Files

| file | content |
|---|---|
| `afmac/c1x/` | features, quality, safety, drive, algo_b, algo_c, gp, runner, `__main__` (CLI), surrogate (toy); `algo_*_v1.py` kept for the record |
| `scripts/c1x_offline.py` | offline analysis of saved runs (the only C1 code that reads Truth for analysis) |
| `scripts/c1x_replay.py` | replay of B's step rule on A's walks |
| `scripts/c1x_benchmark.py` | resumable live benchmark (`--set dev/val/blind/repeat/postfix`) |
| `scripts/c1x_analyze.py` | live evaluation, figures, excursions |
| `scripts/c1x_toy.py` | toy check |
| `results/c1x/{dev,val,blind,repeat,postfix}/` | one JSON per live run; `*.error.txt` for runs that raised |
| `notebooks/C1_force_limited_imaging.ipynb` | beginner walk-through, built by `scripts/make_c1x_notebook.py` |
| `tests/test_c1x.py` | offline tests |

Run it:

```
py -3.14 -m afmac.c1x --fmax-nN 3 --algo B
```
