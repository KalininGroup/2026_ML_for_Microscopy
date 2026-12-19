# Lab log

Append-only. One entry per major decision, run, ablation or failure mode. Newest at the bottom.
Every claim cites a run or a file path. Where a number was not measured, it says **not measured** —
never inferred.

Companion to [`decisions.md`](decisions.md): that file holds the *decision* and its
consequence-if-wrong, this file holds the *run* that produced it. `D-nnn` references link them.

**Conventions.** Items are minted by `ch_team.simulate.draw(n, level, profile, seed=...)`, which
calls the organisers' own `params_for` / `PROFILES` / `LEVELS`; only the seed is ours (range 7000+,
disjoint from the organisers' 2026). Near-hit = |Δθ| ≤ 0.021, |Δε| ≤ 1.0001, exact w0/w1, matching
`cascade_hunters.score`. Runtimes are Apple M1, 8 cores.

**Standing gaps** (carried until closed, listed here so they are not silently forgotten):
- **G-1 — levels.** Everything below except entry 1 was measured at `level="hard"` only. No
  easy/medium synthetic numbers exist yet. The competition weights easy 1 : medium 2 : hard 3, so
  the weighted score cannot be stated from our own benchmarks. **Not measured.**
- **G-2 — cover2s.** We emit no σ yet, so 2σ coverage is **not measured** anywhere below. The
  organisers' scorer prints `-` for it.
- **G-3 — reproducibility of inline runs.** Entries 4-12 were run as inline `python -c`, so the
  seed is recorded but the command is not re-runnable from a path. Entries 2-3 use committed
  scripts. Promote the inline studies to `scripts/` before relying on them in the writeup.

---

## 2026-12-15 — 1. Baseline reproduced on dev

**Decided.** Take 0.842 (test) as the bar and treat dev as a smoke test only. Alternative ruled
out: tuning on dev — rejected after the bootstrap below.

**Command.** `python -m cascade_hunters.score cascade-hunters/submissions/baseline_dev.csv`,
and the live matcher via `scripts/make_submission.py --split dev --baseline`. Organisers' seed.

**Metrics (dev, n=60).** near-hit easy **0.95** / medium **0.75** / hard **0.85**; exact 0.90 /
0.55 / 0.70; mean |Δθ| 0.005 / 0.015 / 0.010; mean |Δε| 0.00 / 0.10 / 0.05; **overall 0.833**
(README states 0.833 dev, 0.842 test — reproduced exactly). cover2s **not measured** (G-2).
Per-profile near-hit (easy/medium/hard), via `harness.by(sub, key="profile")`:

| profile | easy | medium | hard |
|---|---|---|---|
| miscalibrated | 0.83 | 0.33 | 0.80 |
| mixed | 1.00 | 0.75 | 0.60 |
| noisy-tip | 1.00 | 1.00 | 1.00 |
| warm-broad | 1.00 | 1.00 | 1.00 |

Runtime: 1.6 s to render all 86 candidates, then ~0 per item.

**Failure modes.** Dev bootstrap 95 % interval **0.729-0.933** (`harness.bootstrap`, 2000 draws) —
dev cannot resolve anything below ~0.10. On dev the baseline scores hard (0.85) *above* medium
(0.75), impossible in expectation; pure 20-per-level noise. → D-010, D-026.

---

## 2026-12-15 — 2. Oracle axes: the ceiling

**Decided.** The axis fit is the entry; do not invest in features or a richer matcher to raise
near-hit. → D-015, later D-030. Alternative ruled out: improving the matcher — ruled out because
the stock matcher already saturates with correct axes.

**Command.** `python scripts/oracle_axes.py --n 80 --level hard --profile miscalibrated
--seed 7101`; same script `--n 60 --seed 7201` for the other three profiles.

**Metrics (hard only, G-1).** near-hit / exact:

| profile | null | true gate map | + true bias shift |
|---|---|---|---|
| miscalibrated (n=80) | 0.45 / 0.25 | 0.84 / 0.33 | **1.00 / 0.96** |
| mixed (n=60) | 0.50 / 0.30 | 0.88 / 0.42 | **1.00 / 0.97** |
| noisy-tip (n=60) | 1.00 / 0.90 | 1.00 / 0.90 | 1.00 / 0.90 |
| warm-broad (n=60) | 1.00 / 0.93 | 1.00 / 0.93 | 1.00 / 0.93 |

**Caveat.** Unpaired, single seed per row. Entry 7 shows this is ±0.08 at these sizes; the
gate-only column in particular should be read as ~0.87, not 0.84 (entry 8, paired n=100).

---

## 2026-12-15 — 3. Axis-accuracy sweep

**Decided.** Acceptance target `nu_rms` ≤ 0.02 (**later superseded**, D-024).

**Command.** `PYTHONPATH=scripts python scripts/axis_tolerance.py --n 60 --level hard
--profile mixed --seed 7301`.

**Metrics (hard/mixed, n=60).** Each axis parameter interpolated from truth (f=0) toward the
baseline's assumption (f=1):

| f | 0.00 | 0.05 | 0.10 | 0.20 | 0.35 | 0.50 | 0.75 | 1.00 |
|---|---|---|---|---|---|---|---|---|
| nu_rms | 0.000 | 0.009 | 0.019 | 0.038 | 0.067 | 0.096 | 0.144 | 0.192 |
| near | 1.00 | 1.00 | 0.97 | 0.95 | 0.92 | 0.80 | 0.62 | 0.57 |
| exact | 0.97 | 0.97 | 0.93 | 0.82 | 0.62 | 0.53 | 0.43 | 0.33 |

**Failure mode (identified later).** This sweep calibrated a threshold on a *one-dimensional* error
family that no real fit produces, and on a proxy blind to two of five parameters. Both flaws fed
D-016. → entry 5.

---

## 2026-12-15 — 4. Symmetry-based axis fit, v1

**Decided.** Fit the axes by minimising the particle-hole symmetry residual A(w,−ν) = A(−w,ν)
jointly over (v_cnp, c_nl, de0, gamma_tip); resolve the lever arm per template from each cascade's
own `nu_max`. → D-021, D-022, D-023.

**Alternatives ruled out.** (a) *Reset anchors at integer filling* — measured: ranking columns by
frame-to-frame change, only **17 %** of the twelve largest jumps fall within 0.1 of an integer
filling, offsets to 0.4; an order of magnitude too coarse (seed 8001, noise off). (b) *Sequential
per-parameter fitting* — measured: scanning `v_cnp` alone on a 0.25 V grid with the other terms
zeroed gives median |error| **5.02 V** versus **0.155 V** joint, 32× worse (seed 8101, n=15).
(c) *`edge_scale` alone for the lever arm* — biased −0.2517 V, because `nu_max` is 3.70 (×1),
3.80 (×13), 3.90 (×32), 4.00 (×40): 62 of 86 cascades never reach ν = 4.

**Command.** Inline (G-3), `simulate.draw(20,'hard','miscalibrated',seed=8101)` + `fit_axes`.

**Metrics.** nu_rms 0.1775 (baseline) → 0.0797 (symmetry only) → **0.0305** (+ per-template lever
arm); nu_max 0.3127 → 0.1408 → 0.0648; `dv_per_nu` bias −0.2517 → −0.0122 V. Runtime 0.55 s/item.
Near-hit **not measured** at this version except entry 5's confounded run.

---

## 2026-12-15 — 5. FAILURE: proxy improved, score regressed

**What happened.** v2 of the fit (smoothed objective, iterated symmetry↔lever-arm, 5 restarts)
improved nu_rms 0.0305 → **0.0191**, meeting D-016. End-to-end near-hit then *fell*.

**Command.** v1 end-to-end: inline, `seed=8201`, n=40/profile → miscalibrated 0.50 → 0.80,
mixed 0.60 → 0.85 (null → fit). v2 end-to-end: inline, **`seed=8301`**, n=25/profile →
miscalibrated 0.64 → 0.52, mixed 0.32 → 0.28, noisy-tip 1.00 → 0.96, warm-broad 1.00 → 1.00.
Runtime 4.43 s/item. cover2s **not measured**.

**Failure modes — three, all methodological.**
1. **Blind proxy.** `nu_rms` measures the *filling* axis; `gamma_tip` shifts the *energy* axis, so
   two of five fitted parameters lie in its null space. → D-024 supersedes D-016.
2. **Confounded comparison.** The fit version *and* the seed changed between the two runs, so the
   regression was unattributable. → D-026.
3. **Missed free signal.** `noisy-tip` 1.00 → 0.96 — a profile with no axis distortion, where a
   correction can only harm — was visible and not checked. → D-027.

---

## 2026-12-15 — 6. Ablation: which correction does the damage

**Command.** Inline (G-3), `seed=8201`, n=20/profile, arms share identical items.

**Metrics (hard, near-hit).**

| arm | miscalibrated | mixed |
|---|---|---|
| null | 0.55 | 0.70 |
| fit, gate only | 1.00 | 0.95 |
| fit, gate + bias | 0.65 | 0.65 |
| oracle, gate only | 1.00 | 1.00 |
| oracle, all five | 1.00 | 1.00 |

**Caveat.** n=20, single seed. Entry 8 repeats it paired at n=100; the gate-only rows there are
0.890/0.870, not 1.00 — these values were a favourable draw.

---

## 2026-12-15 — 7. Seed-variance check

**Command.** Inline (G-3), fixed arm (oracle, gate only), hard/miscalibrated, n=25, seeds
7101 / 8201 / 8301 / 8401 / 8501.

**Metrics.** near-hit **0.84 / 0.96 / 0.80 / 0.92 / 0.80**. Spread ±0.08 for an unchanged arm.

**Conclusion.** Resolves the entry-2-vs-entry-6 contradiction: both the 0.84 and the 1.00 were
draws from one distribution. Every single-seed n≈20-25 number in entries 2, 5 and 6 is
non-evidence. → D-026.

---

## 2026-12-15 — 8. Paired subset lattice, n=100

**Command.** Inline (G-3), seeds 8201+8301+8401+8501 × 25 = 100 hard/miscalibrated items,
identical items through all six arms, fit computed once per item.

**Metrics.** near-hit, paired Δ vs null with 95 % CI:

| arm | near | paired Δ |
|---|---|---|
| null | 0.530 | — |
| fit, gate only | 0.890 | +0.360 ± 0.113 |
| fit, gate + de0 | 0.880 | +0.350 ± 0.113 |
| fit, all five | 0.640 | +0.110 ± 0.130 |
| oracle, gate only | 0.870 | +0.340 ± 0.116 |
| oracle, all five | 0.990 | +0.460 ± 0.102 |

**Decided.** Ship gate-only; gate the bias axis off (D-025, later superseded by D-031). The fitted
gate correction is statistically indistinguishable from the perfect one (0.890 vs 0.870).

---

## 2026-12-15 — 9. Noise injection: the bar for `gamma_tip`

**Command.** Inline (G-3), oracle axes + N(0, σ) on true `gamma_tip`, paired n=100 (seeds
8201/8301/8401/8501), reference = oracle gate-only at 0.870.

**Metrics.** near-hit / paired Δ: σ=0 → 0.990/+0.120±0.064; 0.2 → 0.990/+0.120; 0.4 →
0.970/+0.100±0.059; 0.8 → 0.910/+0.040±0.073; 1.3 → 0.870/+0.000±0.084; 2.0 → 0.630/−0.240±0.105.

**Decided.** Bar of σ ≤ 0.4 (D-029, later superseded by D-031).

---

## 2026-12-15 — 10. `gamma_tip` residual distribution

**Command.** Inline (G-3), `cache.fit_many` over the same 100 items.

**Metrics.** |err| median **1.377**, q75 2.312, q90 3.254, q95 3.432, max 4.270; mean **+0.630**
(biased); std 1.777. **82 %** of items exceed the 0.4 bar, **33 %** exceed 2.0. corr(de0 err,
gamma err) = −0.07.

**Failure mode.** The residual is heavy-tailed, so a Gaussian σ=1.3 injection (entry 9, Δ=+0.000)
understates the damage of the real fit (entry 8, Δ=−0.25 vs gate-only). Median survivable, large
minority catastrophic. Not cross-parameter coupling. In the organiser's vocabulary this is
**imprecise**, not biased — relevant to the Task 3 verdict framing.

---

## 2026-12-15 — 11. Profile over `gamma_tip` instead of estimating it

**Decided.** `nuisance.match_profiled()` scans 11 values over [−2.5, 2.5] meV/ν, re-renders the
bias axis, scores all 86 templates and keeps each template's best — a profile likelihood over the
nuisance. → D-031, supersedes D-025 and D-029.

**Alternative ruled out.** *Averaging* over the grid (a marginal rather than profile likelihood):
0.920 vs 0.990. The correlation statistic is not a proper likelihood, so averaging dilutes the peak.
Also ruled out: improving the `gamma_tip` estimator — entry 10 shows a 3× improvement would be
needed, and profiling makes it unnecessary.

**Provenance.** `docs/prior_art.md` item 3, which we had drifted from: marginalise over the nuisance
rather than correcting by a point estimate.

**Command.** Inline (G-3), paired n=100, seeds 8201/8301/8401/8501, hard/miscalibrated.

**Metrics.** fit gate-only 0.890 → **profiled 0.990** (+0.100 ± 0.065); averaged 0.920
(+0.030 ± 0.044); oracle all-five 0.990. Profiling reaches the oracle ceiling exactly.
Runtime: 11 extra matcher passes per item, milliseconds. cover2s **not measured**.

---

## 2026-12-15 — 12. FAILURE: do-no-harm screen blocks promotion

**Command.** Inline (G-3), `seed=8201`, n=25 per profile, hard, paired, `cache.fit_many` + arms
{null, fit gate-only, profiled}.

**Metrics (hard, near-hit).**

| profile | null | gate-only | profiled | paired Δ (profiled − gate-only) |
|---|---|---|---|---|
| miscalibrated | 0.56 | 1.00 | 1.00 | +0.000 ± 0.000 (+0 items) |
| mixed | 0.64 | 0.92 | 1.00 | +0.080 ± 0.109 (+2 items) |
| **noisy-tip** | **1.00** | **0.88** | **0.88** | +0.000 ± 0.000 |
| warm-broad | 1.00 | 1.00 | 1.00 | +0.000 ± 0.000 |
| mean | 0.800 | 0.950 | 0.970 | |

**Failure mode.** `noisy-tip` regresses **1.00 → 0.88** (−3 items) under the fitted gate
correction. These items carry no axis distortion, so the fit is inventing corrections where none
exist. Profiling does not rescue it — the damage is in the gate fit, not `gamma_tip`. **Promotion
blocked per D-027.** The hard-tier mean of 0.970 is therefore not a promotable result.

**Next.** Select between nominal and fitted axes by best template correlation — model selection on
the matcher's own statistic, one extra pass. Then re-screen, then decide at n=400 (D-026).

**Task 3 caveat.** Everything above relies on exact particle-hole symmetry, which holds by
construction for pseudo-experiments (the ν<0 side *is* the mirror). On real samples strain and
disorder break it, so the symmetry objective may not transfer — the reset-anchor route (entry 4,
alternative a) may have to be revived for Task 3 despite being too coarse here.

---

## 2026-12-15 — 13. Infrastructure: fit cache

**Decided.** Cache fits keyed by (item content hash, hash of `nuisance.py` + `interfaces.py`), so a
code edit invalidates every entry. → D-028.

**Command.** `ch_team.cache.fit_many`, 16 items, hard/miscalibrated, seed 8201.

**Metrics.** cold **21.7 s** (1.36 s/item, 8 workers) vs 4.43 s/item single-process; warm
**0.003 s** (≈8300× faster); results bit-identical across calls. Source hash `e325e94618a5`.

---
## 2026-12-15 — 14. Selector: nominal vs fitted axes, and the decide-grade screen

**Decided.** `nuisance.match_best()` matches under *both* the nominal axes and the fitted axes and
keeps whichever gives the higher best-template correlation — model selection on the statistic the
matcher already optimises. → D-032.

**Alternative ruled out.** Trusting the fit unconditionally: entry 12 showed it costs 1.00 → 0.88 on
`noisy-tip`, a profile with no axis distortion where the nominal calibration *is* the truth.
Also ruled out: detecting "needs no correction" from the symmetry residual — not attempted, because
the correlation statistic is already aligned with the objective and needs no new threshold.

**Command.** `PYTHONPATH=scripts python scripts/screen.py --per-cell 33 --seed 9001`
(396 items, 33 per (level, profile) cell — this closes log gap G-1).

**Metrics.** near-hit, null vs selector, and the share of items where the fitted arm won:

| profile | easy null/sel/fit% | medium null/sel/fit% | hard null/sel/fit% |
|---|---|---|---|
| miscalibrated | 0.94 / 1.00 / 91 % | 0.73 / 1.00 / 100 % | 0.67 / 1.00 / 100 % |
| mixed | 0.97 / 1.00 / 97 % | 0.91 / 1.00 / 100 % | 0.55 / 1.00 / 100 % |
| noisy-tip | 1.00 / **0.94** / 58 % | 0.94 / 1.00 / 45 % | 1.00 / 0.97 / 64 % |
| warm-broad | 1.00 / 1.00 / 30 % | 1.00 / 1.00 / 15 % | 1.00 / 1.00 / 55 % |

Per level: null easy 0.977 / medium 0.894 / hard 0.803, **weighted 0.862**; selector easy 0.985 /
medium 1.000 / hard 0.992, **weighted 0.994**. Paired diff **+0.101 ± 0.032**. cover2s **not
measured** (G-2). Runtime 487 s for 396 items including fits (1.23 s/item, 8 workers, warm cache for
the hard/miscalibrated cells).

Sanity check: the null's weighted 0.862 on our own benchmark is close to the organisers' published
baseline of 0.842 on test, so the synthetic mixture is not wildly off the real one.

**Failure mode — promotion still blocked.** Worst cell is (easy, `noisy-tip`) at **−2 items**, which
is exactly D-027's blocking threshold. The selector reduced the `noisy-tip` damage but did not
eliminate it: on 58 % of easy noisy-tip items the fitted arm still wins the correlation contest and
is still wrong. The fitted arm wins *marginally* on items where nominal is correct, so the fix is a
margin — require the fitted score to exceed nominal by a threshold rather than merely tie-break —
with the threshold itself calibrated on self-minted items, not guessed.

**Task 3 caveat.** `warm-broad` shows the fitted arm winning on 15-55 % of items where it changes
nothing material; on real data, where no ground truth exists, that selection rate is the only
signal available for whether a fit should be trusted. Worth reporting as a diagnostic in the
writeup.

---

## 2026-12-15 — 15. Selection margin: calibration on a self-minted bank

**Decided.** Change `match_best` to take the fitted arm only if `s_fit > s_nom + δ`, with
**δ = 0.0225** (family A: plain nominal as the reference). → D-033. Before the first run, the choice
rule was written into the docstring of `scripts/calibrate_margin.py`: among δ whose worst cell is no
worse than −1 net item against null, keep those within 1 item of the best weighted near-hit, and take
the middle one.

**Alternatives ruled out.** (a) Guessing δ: the handoff ruled it out. (b) Family B, which compares
fitted against nominal *with* `gamma_tip` profiled, so both arms get equal bias-axis freedom: it gives
the same plateau and the same midpoint, so the pre-set tie-break picks A (fewer moving parts). (c)
Detecting "no distortion" from the symmetry residual: not attempted.

**Command.** `PYTHONPATH=scripts python scripts/calibrate_margin.py --per-cell 25 --seed 7701`
(300 items, 25 per (level, profile) cell, cells on seeds 7701..7954, disjoint from every earlier
seed). Per-item rows in `runs/calibrate_margin_rows_7701.json` (git-ignored, re-runnable).

**Metrics.** Reference arms, weighted near-hit: null 0.818, nominal + profiled γ 0.878, always-fitted
0.983 (worst cell hard/noisy-tip −1). Median of `s_fit − s_nom`, [p10, p90]:

| profile | easy | medium | hard |
|---|---|---|---|
| miscalibrated | +0.072 [−0.000, +0.111] | +0.195 [+0.108, +0.264] | +0.424 [+0.254, +0.519] |
| mixed | +0.089 [+0.019, +0.134] | +0.139 [+0.079, +0.255] | +0.264 [+0.178, +0.427] |
| noisy-tip | +0.003 [−0.044, +0.032] | +0.008 [−0.042, +0.056] | −0.006 [−0.042, +0.024] |
| warm-broad | −0.018 [−0.051, −0.005] | −0.012 [−0.055, −0.002] | +0.004 [−0.016, +0.030] |

Family A sweep: δ = 0 → weighted 0.988 (+39 net vs null); δ = 0.0025 to 0.045 → **0.990 (+40)**;
δ = 0.0475 to 0.05 → 0.985 (+38). Worst cell vs null is +0 at every δ. Fitted-arm share falls from
67 % (δ = 0) to 56 % (δ = 0.0225). Family B: same plateau 0.000..0.045. cover2s **not measured**
(G-2). Runtime 415 s, all fits cold, 8 workers.

**Failure mode — this bank under-constrains the lower edge.** At δ = 0, no cell on this bank showed the
(easy, noisy-tip) damage seen on seed 9001 (−2 there, +0 here). So the calibration measures where a
margin *starts costing* real corrections (above 0.045, in the distorted profiles, where the margin
sits at +0.07 to +0.42). It does not measure how large δ must be to stop the noisy-tip false
positives. The noisy-tip p90 margin is +0.03 to +0.06, so δ = 0.0225 still lets roughly 10-25 % of
noisy-tip items choose fitted. Whether that is enough has to be shown on the 9001 screen and a fresh
bank (entry 16), not assumed from here.

**Task 3 caveat.** δ is in units of the baseline matcher's correlation and depends on the noise
level of synthetic maps. On real data the score scale differs, so this δ does not transfer as a
number. The transferable part is the rule: penalise the arm with more freedom, by an amount
calibrated on maps where the truth is known.

---

## 2026-12-15 — 16. Margin confirmed on two banks; refactor equivalence; submission path end to end

**Decided.** Promote the δ = 0.0225 selector (D-033). Accept the symmetry-objective speed refactor
(`prepare_map` / `map_coordinates`, written by a parallel session) as output-equivalent. Ship the
D-018 tolerance-box rule at T = 0, the identity (D-034). Alternatives ruled out: shipping
T = 0.002, the pre-set pick on bank 7701, which did not replicate (below); reverting the refactor,
which is unnecessary because it reproduces every fit exactly.

**Command.**
- `PYTHONPATH=scripts python scripts/screen.py --per-cell 33 --seed 9001` (pre-refactor code, hash `78d1f16d4c40`)
- `PYTHONPATH=scripts python scripts/screen.py --per-cell 33 --seed 9501` (fresh bank, cells 9501..9754; run under both `78d1f16d4c40` and the refactored `b1451c91ac4f`)
- `PYTHONPATH=scripts python scripts/paired_fit_compare.py --seed 9501 --per-cell 33 --before 78d1f16d4c40 --after b1451c91ac4f`
- `PYTHONPATH=scripts python scripts/calibrate_temperature.py --per-cell 25 --seed 7701 --fit-source 22971a3da4da`, then `--per-cell 33` at seeds 9001 and 9501
- `python scripts/make_submission.py --split dev --out submissions/scratch_dev.csv`; `--split test --out submissions/test_v1_margin.csv`

**Metrics.** Weighted near-hit, paired on identical items:

| bank | null | margin 0 (D-032) | **margin 0.0225** | margin − margin 0 | worst cell vs null, margin 0 → 0.0225 |
|---|---|---|---|---|---|
| 9001 (n=396) | 0.862 | 0.994 | **1.000** | +0.008 ± 0.009 (+3 items) | easy/noisy-tip −2 → **+0** |
| 9501 (n=396), fresh | 0.832 | 0.995 | **1.000** | +0.005 ± 0.007 (+2 items) | easy/noisy-tip −1 → **+0** |

Per level on 9501 under margin 0.0225: easy 1.000 / medium 1.000 / hard 1.000 (null 0.985 / 0.924 /
0.720). Selector − null +0.124 ± 0.032. Fitted-arm share on noisy-tip falls to 15-30 % (it was
45-64 % at margin 0 on 9001). The 9501 null (0.832) is close to the published test baseline (0.842).
cover2s **not measured** (G-2). 396/396 hits is a ceiling, not an error rate: the one-sided
rule-of-three bound on the error rate is ~0.8 %.

*Refactor equivalence* (9501, 396 items, before vs after): |v_cnp after − before| is **0.0 for every
item**; median nu_rms 0.0244 / 0.0244, nu_max 0.0468 / 0.0468, paired Δ nu_rms +0.00000; screen
table identical cell by cell. Runtime cold 772 s → **410 s** (1.9×, matching the parallel session's
microbenchmark of 5,222 objective calls per fit). 8 test-item fits were written under `78d1f16d4c40`
at 18:49:4x-52, during the parallel session's edit, and differ from both versions (v_cnp ~1e-5 V,
gamma_tip up to 1.3). They come from an intermediate code state, and neither the CSV nor any screen
uses them.

*Temperature (D-018 rule).* Net items vs T = 0:

| T | 7701 | 9001 | 9501 |
|---|---|---|---|
| 0.002-0.01 | +2 | 0 | 0 |
| 0.02 | +1 | 0 | −1 |
| 0.03 | +1 | −2 | −1 |
| 0.05 | −2 | −5 | −2 |

*Submission path.* Dev (organisers' 60, never used for tuning): near-hit easy 1.00 / medium 1.00 /
hard 1.00, overall **1.000** (baseline 0.833); exact 1.00 / 0.95 / 0.95. Test: 240 rows, ids
unique, no blanks, θ 1.00-1.10, ε 4-10, w0w1 {0.7: 51, 0.8: 122, 0.9: 67}; 270 s fitting, 8
workers. A rebuild from the committed code reproduces `submissions/test_v1_margin.csv` byte for byte
(that rebuild used cached fits; cold-refit determinism is shown by the equivalence run above).

**Failure modes.** (1) The confirm banks sit at ceiling, so they cannot show a T > 0 gain; the
+2 on 7701 is two hard items and is not replicated, so T stays 0. Harm starts at T ≈ 0.02-0.03 on
every bank. (2) Two sessions wrote into one tree. A mid-run edit to `nuisance.py` switched the cache
key during the test run, and only the cache-key design (D-028) made the provenance recoverable.
(3) Dev 60/60 cannot resolve error rates below ~5 %.

**Task 3 caveat.** All 1.000s are on pseudo-experiments built by the same generator the method
inverts, with exact particle-hole symmetry. They bound nothing about real samples (see entry 12).

---

## 2026-12-15 — 17. Paired comparison with C's pipeline; A's fit on real data

**Decided.** Nothing is promoted on this branch. Recorded: on identical fresh items, A's and C's
pipelines are two independent methods that both reach near-hit 1.000; C leads on exact hits and
on lever-arm accuracy; seeding C with A's axes changes nothing; A's fit does not yet transfer to
real data. The merge decision is to be agreed jointly with C (their request) and is not taken here.

**Context.** `origin/c/inference` (`d6e6046`, owner C) turned out to be active, not unassigned as
the handoff said. It carries its own joint 5-axis template-correlation search, the D-018 rule and
sigmas. The two pipelines estimate axes independently: A by particle-hole symmetry of the map
(template-free apart from each template's `nu_max`), C by maximising template correlation.

**Command.**
- `PYTHONPATH=src python scripts/ac_export.py --per-cell 33 --seed 9801 --out runs/ac_9801.json` (a/axis-fit, fit hash `b1451c91ac4f`; bank 9801 fitted cold, 396 items in 265 s, `nuisance.py` md5 unchanged over the run)
- `PYTHONPATH=$HOME/ch-c-inference/src python scripts/ac_run_c.py runs/ac_9801.json` (read-only worktree of `origin/c/inference` at `d6e6046`; every map hash checked against phase 1)
- `PYTHONPATH=$HOME/ch-c-inference/src python scripts/ac_axes.py runs/ac_9801.json`
- A's `fit_axes` on `wong2020/fig1c_low_res` and `oh2021/fig1c` (inline; to be promoted to a script with the Task 3 work)

**Reading rule (written before the run).** A's axes earn a place in C's pipeline only if C fed A's
axes beats C alone by >= +2 net near-hit items with no (level, profile) cell at <= -2. Exact hits
and cover2s are reported, not decisive.

**Metrics.** Seed 9801, n = 396 (33 per level x profile cell), identical items in every arm:

| arm | near e/m/h | weighted | exact e/m/h | cover2s | s/item |
|---|---|---|---|---|---|
| A (shipped: margin 0.0225, T = 0) | 1.000 / 1.000 / 1.000 | **1.000** | 0.917 / 0.962 / 0.947 | — | ~1 fit + 0.04 |
| C alone (`infer(pe)`) | 1.000 / 1.000 / 1.000 | **1.000** | 0.985 / 1.000 / 0.970 | 1.000 | 1.09 |
| C fed A's axes | 1.000 / 1.000 / 1.000 | 1.000 | 0.985 / 1.000 / 0.970 | 1.000 | 1.08 |
| C fed true axes (ceiling) | 1.000 / 1.000 / 1.000 | 1.000 | 0.992 / 1.000 / 0.970 | 1.000 | 1.06 |

Paired vs C alone: A near +0, exact **−17**; C+A near +0, exact +0; C+true near +0, exact +1.
Zero near misses in all 12 cells for every arm. Reading: **A's axes do not measurably help C.**
Even true axes buy C one exact hit, so C's axis search is at its ceiling on this generator.

*Axis recovery*, median |recovered − true| (all / hard), share of items where A is closer:

| field | A | C | A hard | C hard | A closer |
|---|---|---|---|---|---|
| v_cnp [V] | 0.0102 | 0.0151 | 0.0110 | 0.0184 | 57 % |
| dv_per_nu [V/ν] | 0.1053 | **0.0306** | 0.1053 | **0.0203** | 16 % |
| c_nl [V/ν²] | 0.0024 | 0.0021 | 0.0021 | 0.0026 | 47 % |
| de0 [meV] | 0.0200 | 0.0235 | 0.0205 | 0.0378 | 61 % |
| gamma_tip [meV/ν] | 0.1651 | 0.0334 | 0.3205 | 0.0320 | 22 % |

A's gamma_tip is not an estimate by design (it is profiled at match time, D-031), so that row
does not count against A. On the lever arm, the parameter that matters most, C is ~3-5x closer.

*Real data, A's `fit_axes`:* `wong2020/fig1c_low_res` gives v_cnp +2.91 V, dv **13.29 V/ν**,
gamma +3.00 (at its bound), against the paper's calibration V_g_cnp 0.7 V, 9.48 V/ν (reading
accuracy ~0.5 V). C's log reports 10.90 V/ν on the same panel (at its +15 % bound). `oh2021/fig1c`
**crashes** (IndexError: a 188-row bias grid is assumed; the panel has 160).

**Failure modes.** (1) `edge_scale` seeds the lever arm from the gate span on the assumption that
the gate edges sit near ν = ±4. That holds only because the organisers' generator clips there;
wong2020's ±50 V span gives 50/3.8 ≈ 13.2, which is what A returned. This is a synthetic-only
shortcut in A's method. (2) A hard-coded bias-grid size. (3) Every arm is at near-hit ceiling, so
synthetic banks can no longer rank the methods on the score; only exact hits, sigma and real data
discriminate. (4) The comparison uses C's code as of `d6e6046` only.

**Two independent methods.** The methods share nothing but the theory templates (A uses only their
`nu_max`) and agree on near-hit for 396/396 fresh items. That agreement is the robustness argument
for the write-up; where they disagree on test items is where the risk is.

**Task 3 caveat.** Both 1.000s come from the generator both methods invert. C's real-data search
pushes the lever arm to its bound; A's fit currently fails on real scans outright. Neither is a
validated real-data axis estimate yet.

## 2026-12-15 — 18. Template-free gate axis for real STM maps (ν = ±4 band-insulator dips)

**Decided.** Add `src/ch_team/realaxes.py` as A's real-data axis path, separate from
`nuisance.fit_axes` (which stays the synthetic path, byte-identical; fit-cache hash still
`b1451c91ac4f`). It reads the lever arm and CNP off the data alone and refuses panels where it
cannot. Offered to D and C as an independent check on Task 3 axes; not wired into anyone's
pipeline. Alternative ruled out: patching `fit_axes` for real data. Its lever arm comes from a
gate-edge assumption and template scoring through the organisers' `Baseline` (fixed 188-row bias
grid), and neither transfers (entry 17).

**Method.** Past ν = ±4 the flat bands are full or empty, so zero-bias conductance shows a deep,
narrow band-insulator dip. With V_g(±4) = v_cnp ± 4 dv + 16 c_nl, the lever arm is
dv = (V+ − V−)/8 exactly (the quadratic term cancels); v_cnp = (V+ + V−)/2 assumes c_nl = 0. Signal:
mean dI/dV at |V_b| ≤ 3 mV over the mean at |V_b| ≤ 40 mV, per gate column. Rules: refuse with no
zero-bias contrast (median ratio < 0.5); edge candidates are local minima < 0.25; a pair must span
≥ 50 % of the gate range and bracket a CNP dip (< 0.5 within 0.5 ν of its midpoint); deepest pair
wins. Verdict "supported" needs both edges sharper than 0.25 ν and the CNP dip within 0.25 ν of
the midpoint, otherwise "provisional".

**Command.** `PYTHONPATH=src python scripts/real_gate_axis.py`; `pytest tests/test_realaxes.py`
(5 toy-map tests: recovery, c_nl cancellation, descending gate axis, one-sided refusal,
no-contrast refusal).

**Protocol.** The rules were adjusted while looking at the five dev panels; that is tuning against
the paper values, and the dev rows are not evidence. The file was then frozen (md5
`c05ec6f3cfe76f0734d7706bd114f4de`) and the three remaining calibrated panels run **once**. Pass
criterion fixed beforehand: lever arm within 3 % of the paper (about the ±0.5 V reading accuracy
of the organisers' calibration), or a refusal with a stated reason; a confident wrong answer fails.

**Metrics.** Lever arm vs the paper's calibration:

| set | panel | verdict | dv fit [V/ν] | paper | error | v_cnp fit / paper [V] |
|---|---|---|---|---|---|---|
| dev | wong2020 fig1c_low_res | supported | 9.400 ± 0.225 | 9.480 | −0.8 % | 1.36 / 0.70 |
| dev | wong2020 fig1c_high_res | refused (hole side only) | — | 9.480 | — | — |
| dev | oh2021 fig1c | supported | 12.009 ± 0.230 | 12.120 | −0.9 % | 3.72 / 3.50 |
| dev | choi2021natphys fig4a | provisional | 1.283 ± 0.046 | 1.287 | −0.3 % | 0.36 / 0.27 |
| dev | zhang2026 fig1b | refused (no contrast, spatially averaged) | — | 2.225 | — | — |
| **held-out** | wong2020 fig3a (device B, AB site) | provisional | 9.623 ± 0.469 | 9.790 | **−1.7 %** | −2.57 / −1.10 |
| **held-out** | wong2020 fig3b (9 T) | refused (median ratio 0.42) | — | 9.790 | — | — |
| **held-out** | oh2021 fig1d (ν ≈ −2..−3 only) | refused (edges out of range) | — | 12.120 | — | — |

Held-out: 3/3 pass; one estimate within 1.7 %, two correct refusals. For comparison on wong2020
fig1c_low_res: A's synthetic `fit_axes` 13.29 V/ν (+40 %); C's template search 10.90 V/ν (+15 %,
at its bound, C's log entry 2).

**Failure modes.** (1) Not independent ground truth: the papers' calibrations were probably read
off these same dips, so agreement shows we reproduce the authors' reading from the data, not that
either is right. (2) n = 1 held-out estimate; the −1.7 % is one number. (3) v_cnp is off by up to
1.5 V (0.15 ν) on fig3a because c_nl = 0 is assumed; the CNP dip (−1.50 V) is the better read
there, and a symmetry fit for c_nl at fixed dv is the obvious next step. (4) Every real lever arm
reads 0.3-1.7 % *low*: four of four in the same direction, which may be a systematic (dips sit
just inside the true edges, as clip_gate's columns do in the generator) and is worth one
sentence in the write-up. (5) Half-width sigmas are a resolution scale, not calibrated.

**Task 3 use.** These lever arms can pin C's `dv_rel_tol` per panel instead of the ±15 % free
range, which is exactly where C's search absorbed theory mismatch. That hand-off is D's and C's
to make.

## 2026-12-15 — 19. Tip gating measured from the data; effect on C's real-data fits

**Decided.** Add `fit_tip_gating` and `deshear` to `realaxes.py` (additions only; the frozen
`fit_gate_axis` from entry 18 is unchanged line for line). Report to C and D that C's gamma_tip
sits at its bound on every real panel. Nothing is wired into C's or D's code.

**Finding.** The nu = +-4 band-insulator gaps tilt against bias: features sit at
V_g = c + kappa*V_b. This is tip-induced gating, a shear of the whole (V_b, V_g) map. Neither the
organisers' generator nor C's 5-axis model contains it: their gamma_tip shifts energy in
proportion to filling, which leaves a fixed-filling (vertical) line where it is and so cannot
produce the tilt. The wong2020 panel metadata already notes that "tip-induced gating shifts features
with bias".

**Command.** `PYTHONPATH=src python -c "...fit_tip_gating..."` per panel (exploration, figures
below); `PYTHONPATH=$HOME/ch-c-inference/src python scripts/real_payoff_c.py`;
`pytest tests/test_realaxes.py` (8 tests; 3 new: recovers a known shear with the right sign and
deshear removes it, no shear is "unresolved", deshear does not mutate its input).

**Metrics.** Tilt per edge, least-squares slope of the gap-centre gate position over |V_b| <= 12 mV:

| scan | nu = -4 [V/mV] | nu = +4 [V/mV] | kappa | verdict |
|---|---|---|---|---|
| wong2020 fig1c_low_res | −0.139 ± 0.008 | −0.145 ± 0.009 | −0.142 ± 0.006 | supported |
| wong2020 fig1c_high_res (same device, 2nd scan) | −0.071 ± 0.014 | out of range | — | (gate axis refused) |
| wong2020 fig3a (device B) | −0.110 ± 0.008 | −0.092 ± 0.013 | −0.105 ± 0.007 | supported |
| oh2021 fig1c | −0.008 ± 0.007 | −0.028 ± 0.004 | −0.022 ± 0.004 | unresolved |
| choi2021natphys fig4a | −0.011 | −0.006 | −0.009 ± 0.001 | unresolved |

The same device's second scan replicates the sign at half the size: tip gating depends on the tip
state and setpoint, so it has to be measured per scan. *Closure test* (deshear by the measured
kappa, re-measure): wong2020 −0.142 → −0.021; oh2021 −0.022 → −0.050. The estimator therefore has a
systematic floor of ~0.03 V/mV, and tilts below 2 x 0.03 are "unresolved" and never corrected
(`KAPPA_FLOOR`, set from these dev panels).

*C's real-data fit, three arms* (C's pinned mode, dv_rel_tol 0.01, vcnp_tol 0.5; authors' angle
read only after the fit):

| panel (authors) | arm | theta (Δ) | eps | w | gamma_tip | max_p |
|---|---|---|---|---|---|---|
| wong2020 fig1c_low_res (1.06) | paper-pinned | 1.06 (+0.00) | 4 | 0.7 | −2.49 | 0.69 |
| | A-pinned | 1.06 (+0.00) | 4 | 0.7 | −2.49 | 0.62 |
| | A-pinned + deshear | 1.04 (−0.02) | 4 | 0.8 | **+0.26** | **0.90** |
| oh2021 fig1c (1.13) | paper / A-pinned | 1.08 (−0.05) | 8 | 0.7 | −2.48 | 1.00 |
| choi2021natphys fig4a (1.06) | paper / A-pinned | 1.06 (+0.00) | 9 | 0.7 | −2.49 / −2.47 | 0.90 / 0.83 |
| wong2020 fig3a (1.05) | paper-pinned | 1.08 (+0.03) | 10 | 0.7 | −2.49 | 0.91 |
| | A-pinned | **1.06 (+0.01)** | 9 | 0.7 | −2.49 | 0.88 |
| | A-pinned + deshear | 1.06 (+0.01) | 9 | 0.7 | −2.49 | 0.84 |

**Reading.** (1) C's gamma_tip is at its ±2.5 bound in every run but one: 11 of 12 runs, on all
four panels, under any axes. A parameter at its bound is a misspecification flag, not a
measurement; for Task 3 it should be reported as such. (2) Deshearing wong2020 fig1c moves gamma
off the bound (+0.26) and raises max_p 0.69 → 0.90, so on that scan part of what gamma absorbed
was the tilt. On fig3a deshearing changes nothing, so the tilt is not the whole story; the IPT
bias D measured (D-021 on D's branch: narrower windows, earlier resets) is the obvious other
candidate. (3) A's axes move theta toward the authors' angle on 1 of 4 panels (fig3a, +0.03 →
+0.01) and change nothing on the other three. That is modest and n = 4.

**Failure modes.** (1) The authors' angle is itself a measurement (±0.01-0.02°), and theta moves
in grid steps of 0.02, so single-step differences are within tolerance and do not rank arms.
(2) KAPPA_FLOOR and the gap-tracking window were set on the same panels they are reported on.
(3) Deshear holds the edge column outside the scan; that touches only |V_b| x kappa ≲ 1.7 V at
the gate ends. (4) C's code is as of `d6e6046`.

## 2026-12-15 — 20. Gate curvature is not identifiable on real maps; same-device reproducibility

**Decided.** Do not fit c_nl on real data; report v_cnp as the midpoint of the nu = +-4 edges under
c_nl = 0, with a stated systematic. Treat the cross-scan edge reproducibility as the calibration of
the lever-arm sigma. No code change.

**Command.** Inline exploration with `realaxes.fit_gate_axis`, `zero_bias_ratio` and `_dips` on the
panels below (numbers reproduced here; promote to a script if this is revisited).

**Metrics.** *Curvature from three anchors*, c_nl = (V+ + V− − 2 V0)/32 with V0 the CNP dip:

| panel | CNP half-depth region | width [ν] | c_nl resolution [V/ν²] (CNP and edge widths) |
|---|---|---|---|
| wong2020 fig1c_low_res | +0.0..+8.0 V | 0.85 | ±0.26 |
| oh2021 fig1c | −6.8..+6.6 V | 1.12 | ±0.42 |
| choi2021natphys fig4a | +0.32..+1.06 V | 0.58 | ±0.026 (at dv = 1.28) |
| wong2020 fig3a | −2.0..−1.5 V | 0.05 | ±0.12 (edge widths dominate) |

Every resolution is as large as or larger than a plausible curvature (the generator's hard range is
±0.1 V/ν² at dv ≈ 9.5). Zero-bias conductance at charge neutrality is suppressed over a range of
filling, not at a point, so the CNP is not a sharp anchor. Consequence: v_cnp = (V+ + V−)/2
carries a systematic 16|c_nl|, ~±1.6 V at dv ≈ 9.5. The fig3a "CNP error" in entry 18 (−2.57 vs
−1.10 V) sits inside it; the actual disagreement is the nu = +4 edge (A 35.9 V, paper 38.1 V), which
the verdict already flagged as broad (half-width 3.0 V).

*Same device, two scans* (no paper values used):

| device | edge | scan 1 | scan 2 | difference |
|---|---|---|---|---|
| wong2020 Device A | ν = −4 | −36.24 V (fig1c low_res) | −37.54..−36.00 V cluster (high_res) | ≤ 0.6 V |
| wong2020 Device A | CNP | 2.44 V | 1.18..2.44 V | ≤ 1.3 V |
| wong2020 Device B | ν = −4 | −41.06 V (fig3a, 0 T) | −42.50 V (fig3b, 9 T) | 1.4 V |
| wong2020 Device B | ν = +4 | 35.92 V | 36.52 V | 0.6 V |

Lever arm, device B: 9.62 (fig3a) vs 9.88 V/ν (fig3b, from its dips; the panel itself is refused
for low contrast), 2.7 % apart. Edges reproduce to 0.6-1.4 V (0.06-0.15 ν) between scans, i.e. a
lever-arm reproducibility of ~1-3 %, consistent with the quoted half-width sigma (±0.225 on 9.40 =
2.4 %). This is the first check that uses no paper calibration.

*"Device A" across papers.* Data-derived lever arms: wong2020 fig1c 9.40 ± 0.23, oh2021 fig1c
12.01 ± 0.23 V/ν, ~11 combined sigma apart. The difference D flagged in the metadata (9.48 vs 12.12,
`realdata.DEVICE_A` on D's branch) is in the data itself, so the two scans do not share a gate
configuration and should not be pooled as one device for the consistency check.

*Integer filling, oh2021 fig1d* (ν ≈ −3.6..−2.0): zero-bias suppression (superconducting-gap
region) spans ν_A ≈ −3.2..−2.4, and conductance jumps near ν_A ≈ −2.1. A's and the paper's
calibrations differ by 0.04 ν across this window, so it **does not discriminate** between them.

**Failure modes.** (1) Two devices, four scans: thin. (2) fig3b is at 9 T; a field can move gap
edges, so device B's 1.4 V is an upper bound on scan-to-scan scatter. (3) The high_res ν = −4 dip is
a 2.5 V-wide cluster, not a point.

## 2026-12-15 — 21. Lever arm at a second twist angle matches θ² scaling; unconverted real data

**Decided.** Record the twist-scaling test as the strongest validation of `realaxes.fit_gate_axis`,
and hand the inventory of unconverted public maps to D (data sourcing is D's lane). No code change
to `realaxes.py` (unchanged since `672533d`).

**Context.** Entries 18-20 validated the lever arm only against the papers' tick-label
calibrations (probably read off the same dips) and same-device reproducibility. The organisers
converted only selected figures from each source record; the records hold more gate maps.

**Test.** Full filling is n_s = 4/A_moire with A_moire ∝ 1/θ², so on one gate the lever arm scales
as θ². Wong et al. release Extended Data Fig. 4 maps from the same devices at other angles
(caption: a, Device B, 0.85°, 0.3 % strain; c, Device A, 1.21°, 0.2 % strain; both AA sites;
file-to-panel mapping inferred from bias range and setpoint). Predictions from each device's own
calibration: Device B 9.79 × (0.85/1.05)² = 6.42 V/ν; Device A 9.48 × (1.21/1.06)² = 12.35 V/ν.
The reference is the authors' topographic angle, independent of any gate reading. Pass criterion
fixed before the single run: within 5 %; a refusal is not a pass.

**Command.** `PYTHONPATH=src python scripts/real_twist_scaling.py --data ~/ch-data-scout/wong2020`
(downloads six plain-text files from Zenodo 3653524, CC BY 4.0, md5-checked; data not committed).

**Metrics.**

| map | predicted dv | fit | error | verdict |
|---|---|---|---|---|
| ext_fig_4b, Device A, 1.21° | 12.353 | 11.866 ± 0.407 | **−3.9 %** | supported; **PASS** |
| ext_fig_4a, Device B, 0.85° | 6.416 | — | — | refused (median ratio 0.44); not a pass |

Edges at −48.09 / 46.84 V; tip gating −0.071 V/mV (provisional). The caption says the 0.85° map
shows no cascade features, so its refusal is the honest outcome.

**Systematic.** Every lever arm so far reads low: −0.8, −0.9, −0.3, −1.7 % against paper
calibrations and −3.9 % against the θ² prediction (5 of 5). The likely cause is that the dip
minimum sits slightly inside the true ν = ±4 edge. Report it as a known bias of ~1-4 %; do not
correct it from five points.

**Unconverted public maps** (for D; not downloaded unless listed):
- Zenodo 3653524 (Wong 2020): `ext_fig_4a`/`4b` (used here); `ext_fig_2a-d`, `ext_fig_5c/5d`
  (5 MB each), `ext_fig_6`, not yet identified.
- Zenodo 5722484 (Oh 2021): `fig1f` (4.2 MB), `fig2e_*`, `fig2f_*`, `fig2g_1/2`, `fig4b_1/2/3`
  (2.6-6.2 MB), not yet identified.
- Zenodo 5173159 (Choi 2021, `data.zip` 60 MB, md5 `c218a01a2dda111eefca3947bbaa5b9e`, downloaded
  to `~/ch-data-scout/choi2021`): raw Nanonis 1D sweeps in folders Fig1c (102), Fig2f/g/h (202
  each), Fig3a (996), Fig4a (602; the organisers' panel), Fig4d (602), Fig4f (201), Fig4g/h/i
  (122 each). Captions not yet matched.

**Failure modes.** (1) n = 1 passing estimate. (2) The θ² law assumes the same gate capacitance
across a device and ignores strain (0.2-0.3 %), which changes A_moire at the 1 % level. (3) The
1.21° caption notes "a dip of unknown origin at E_F at all carrier densities"; the detector still
found sharp ν = ±4 edges and a centred CNP, but a persistent zero-bias dip is the kind of feature
that could mislead it elsewhere.

## 2026-12-15 — 22. θ² test on Choi 2021's raw folders: mostly fails; the lever arm is precise but biased low

**Decided.** Record the pre-registered result as it came out: 1 pass, 4 fails, 3 refusals. Revise
the claim for `realaxes.fit_gate_axis` from "within 4 %" to "reproducible to ~2 %, biased low by
1-10 % depending on device". The verdict "supported" means internally consistent (sharp edges,
centred CNP), not accurate; it cannot see a bias against an external reference. `realaxes.py`
unchanged (since `672533d`); no rule is altered after seeing these results.

**Data.** Zenodo 5173159 (Choi et al., Nat. Phys. 2021, CC BY 4.0, `data.zip` md5
`c218a01a2dda111eefca3947bbaa5b9e`): raw Nanonis point spectra, one bias sweep per gate. Captions
(arXiv:2102.02209) give one device and one graphite gate at several local angles: Fig4f/g/h/i
1.07° at 2/7/9.5/20 K, 0 T; Fig2f/g/h 1.23/1.17/1.15° at 8 T; Fig1c 1.32° at 7 T, AB site. The
organisers converted only Fig4a (1.06°).

**Command.** `PYTHONPATH=src python scripts/real_choi_twist.py --zip ~/ch-data-scout/choi2021/data.zip --work ~/ch-data-scout/choi2021/extracted`

**Loader check (before any test folder was fitted).** Reading lock-in X gave correlation 0.58 with
the organisers' Fig4a; they used Y (correlation 1.000000, ratio 1). Fixed, after seeing Fig4a
only: dI/dV = |X + iY|, phase-independent because the other folders come from other sessions;
correlation 0.99976 with their Fig4a, gate identical, bias within 1e-5 mV. Side effect: Fig4a reads
1.255 V/ν through this loader against 1.283 from the organisers' Y map, so the channel choice
alone moves the lever arm by −2.2 %.

**Protocol.** Each folder run once; pass = within 5 % of 1.287 × (θ/1.06)² (the organisers'
1.06° calibration); a refusal is not a pass.

**Metrics.**

| folder | θ | conditions | predicted | fit [V/ν] | error | result |
|---|---|---|---|---|---|---|
| Fig4f | 1.07° | 0 T, 2 K | 1.311 | — | — | refused (one-sided, −8..1.95 V) |
| Fig4g | 1.07° | 0 T, 7 K | 1.311 | 1.225 ± 0.020 | −6.6 % | **FAIL** (verdict supported) |
| Fig4h | 1.07° | 0 T, 9.5 K | 1.311 | 1.181 ± 0.027 | −9.9 % | **FAIL** (verdict supported) |
| Fig4i | 1.07° | 0 T, 20 K | 1.311 | 1.209 ± 0.018 | −7.8 % | **FAIL** (verdict supported) |
| Fig2f | 1.23° | 8 T | 1.733 | 1.785 ± 0.029 | +3.0 % | PASS (provisional) |
| Fig2g | 1.17° | 8 T | 1.568 | 1.478 ± 0.025 | −5.7 % | **FAIL** (provisional) |
| Fig2h | 1.15° | 8 T | 1.515 | — | — | refused (no contrast, 0.46) |
| Fig1c | 1.32° | 7 T | 1.996 | — | — | refused (no bracketing pair) |

Three fails carry the verdict "supported": confident wrong answers against this reference, the
failure the criterion was written to catch.

**Diagnosis (post hoc; explains, does not rescue).** Scan truncation is ruled out: at 1.07° the
ν = +4 dip sits at 4.8-4.9 V and conductance has recovered by 5.3 V, inside the −6..6 V scan.
Hole-side half-span (CNP − V(ν = −4))/4: Fig4a (1.06°, Nov 2020) 1.250; Fig4f (1.07°, Aug 2020,
2 K) 1.240; Fig4g (7 K) 1.225. So the method is consistent to ~2 % across sessions and
temperature on this device, and the fails decompose into (1) the method reading ~2.5 % below the
paper calibration already at 1.06° (part of it the lock-in channel), (2) the θ² step 1.06 → 1.07°,
only +1.9 %, which is inside the ±0.01° angle uncertainty (the test was nearly blind by design and
should have been seen as such before running), and (3) ~2 % between sessions. The 1.17° fail and
the 1.23° pass at 8 T straddle the band at −5.7 / +3.0 %.

**Revised summary of the lever arm (entries 18-22).** Against the paper calibrations: −0.3 to
−1.7 % (4 panels). Against θ²: −3.9 % (Wong 1.21°), +3.0, −5.7, −6.6, −7.8, −9.9 % (Choi).
Same-device reproducibility: ~2 %. Refused: 8 maps. Precise but biased low, by an amount that
depends on device and conditions and that the verdict does not detect.

**Failure modes and what would fix them.** (1) The bias: dips probably sit inside the true
ν = ±4 edges and move further in with temperature; a model of the gap shape, or locating the edges
rather than the minima, is the next thing to try, on held-out data. (2) The verdict should carry
an explicit "accuracy unverified" flag unless an external reference exists. (3) The θ² test needs
angle steps large enough that θ² changes by more than the angle uncertainty (≥ 0.05°).

## 2026-12-15 — 23. Tip gating vs the authors' per-pixel filling (Xiao 2026 QTM): refused, then a post-hoc fail

**Decided.** Narrow the tip-gating claim of entry 19. What is measured is the tilt of the ν = ±4
gap feature against bias; it is evidence of gating only as a **common-mode** tilt shared by both
edges (gating shifts every fixed-filling feature the same way, while a particle-hole-symmetric gap
shape would tilt the two edges oppositely). A single-edge tilt is not interpretable as gating. The
claim is not validated against an independent gating reference. `realaxes.py` unchanged.

**Data.** xiao2026 fig4a/fig4b (quantum twisting microscope; shared by the authors for this
hackathon, not openly licensed: read from the dataset cache, never committed). dI/dV(V_b, gate
step) with the authors' filling per pixel `nu_2d`, including their bias-gating correction; the
organisers' README calls it "a real case of the tip-gating distortion".

**Command.** `PYTHONPATH=src python scripts/real_xiao_tip.py`

**Pre-registered test** (criteria fixed before the run: κ same sign and within 25 % of the
reference; lever arm within 5 %; a refusal is not a pass). Both maps **refused** by
`fit_gate_axis`: at V_b = 0 the scan covers ν = −3.83..+5.11, so the ν = −4 edge is outside it and
no lever arm can be formed. That refusal is correct by the method's own logic, but it is not a
pass: neither lever arm nor tip gating is tested by it.

**Metrics.** Post-hoc single-edge test (designed after the refusal, labelled as such; criterion fixed before
running). Tilt of the ν ≈ +4 zero-bias feature alone, edge from our own dip, window ±5 steps:

| map | edge | our tilt [steps/mV] | authors' ν contour, same rows | global plane fit | result |
|---|---|---|---|---|---|
| fig4a | step 72.2 (ν +4.13) | −0.157 ± 0.012 (13 rows) | +0.0116 | +0.040 | **FAIL** (ratio −13.5) |
| fig4b | step 69.7 (ν +3.85) | −0.071 ± 0.025 (8 rows) | +0.0116 | +0.040 | **FAIL** (ratio −6.1) |

The authors' filling at the edge changes by only ±0.02 over |V_b| ≤ 12 mV (their bias gating is
strongly nonlinear: weak near zero bias, ~1.6 in ν over ±140 mV). Our feature tilts the opposite
way and by 6-13x more, so on this instrument the tracked tilt is dominated by the feature's own
shape in the (V_b, ν) plane, not by gating.

**What survives from entry 19.** On Wong both edges tilt with the same sign in two devices
(−0.139/−0.145 and −0.110/−0.092 V/mV), which is the common-mode signature of gating, and
deshearing wong2020 fig1c moved C's gamma_tip off its bound. That is consistent with gating, not
proof of it. `fit_tip_gating` already requires two agreeing edges for "supported", which matches
this logic; the single-edge test here was the wrong test and is recorded because it was run.

**Failure modes.** (1) No STM map with an independent gating reference exists in the challenge
data. (2) The QTM probe is momentum-selective, so its ν ≈ 4 feature need not be the
band-insulator gap that STM sees; the comparison across instruments is weak in both directions.

## 2026-12-15 — 24. Wong 2020 vs Oh 2021 ("Device A"): the same-gate picture fails at 3.6σ; reset comparison inconclusive

**Decided.** For the organisers' Task 3 question "do two measurements of one device agree", report:
the lever-arm ratio is inconsistent with one device on one gate at the reported twist angles
(3.6σ); the cascade-feature comparison is inconclusive because the reset extractor finds too few
resets on real maps. Nothing on B's branch was modified (read-only detached checkout of
`origin/b/features` at `c21028b`, worktree clean after the run; B credited for the extractor).

**Command.** `PYTHONPATH=$HOME/ch-b-features/src python scripts/real_wong_oh.py`

**Metrics.** *θ² consistency.* Same gate ⇒ dv_Oh/dv_Wong = (θ_Oh/θ_Wong)² = (1.13/1.06)² = 1.136.

| axis | dv Wong | dv Oh | ratio | vs 1.136 | implied angle at Oh's location (same gate) |
|---|---|---|---|---|---|
| A, data-derived | 9.400 ± 0.225 | 12.009 ± 0.230 | 1.278 ± 0.039 | **3.6σ** | 1.198 ± 0.018° (reported 1.13°) |
| paper calibration | 9.48 | 12.12 | 1.278 | — | 1.199° |

The ratio was already in the paper metadata; what the data add is that both lever arms are
measured independently of the tick labels (entry 18, within 1 % of each) and agree with them, so
the inconsistency is physical, not a calibration misreading. At least one of: same gate
capacitance, Oh's reported angle, or plain θ² scaling must fail. Candidate: Oh reports 0.4 %
heterostrain (Wong Fig. 1: none stated), which changes the moiré cell area and hence n_s; not
quantified here. Conditions also differ: Wong ~6 K, Oh 0.25 K; Wong's tilt resolved (−0.142
V/mV), Oh's not.

*Cascade features* (B's `prepare_real` → `find_resets`, defaults; agree = within 0.2 ν; rule fixed
before the run):

| filling axis | Wong resets (ν) | Oh resets (ν) | agree |
|---|---|---|---|
| paper | 0.40, 1.67 | −2.99, −0.05, 2.22 | 0/2 |
| A, data-derived | 0.33, 2.51 | −3.01, −0.07, 2.22, 1.88 | 0/2 |
| A + deshear (Wong) | 0.44 | as above | 0/1 |

4 pinned windows in each scan on every axis. Closest pair: Wong 2.51 vs Oh 2.22 (0.29 ν).

**Reading.** Inconclusive, not "disagree": the extractor detects 1-4 resets per real map where the
theory grid has ~7 clusters (B-8), and B's log marks `prepare_real` as "candidate, not yet
validated". Zero-bias minima (entry-24 exploration, inline) align only at the CNP (Wong +0.07,
Oh −0.03), and are confounded by temperature (Oh's 0.25 K superconducting / correlated gaps).

**Failure modes.** (1) The θ² test assumes the reported angles apply at the scanned spots; local
twist varies across a device. (2) Heterostrain is the obvious unmodelled term. (3) Reset
extraction on real data is B's open problem, and a better extractor could change the feature
verdict either way.

## 2026-12-15 — 25. Literature check: entry 24 compared two different devices; supersedes its premise

**Decided.** Entry 24's premise is withdrawn: the oh2021 panels (Fig. 1c, 1d) are *not* Wong 2020's
Device A, so its 3.6σ "same-gate" inconsistency and the implied 1.198° are void as a same-device
test (the two lever arms themselves stand). The same-device question is re-opened on Oh's Fig. 1f
(below), with a pass rule to be fixed in its own entry before that map is analysed. Tell D that
`realdata.DEVICE_A` on D's branch pools the same two different stacks (not edited here: D's lane).
This is the first entry that uses outside literature rather than the supplied files alone.

**Command.** `curl -sL -o ~/ch-data-scout/papers/oh2021/oh2021_arxiv.pdf https://arxiv.org/pdf/2109.13944`
(md5 f00735b8dcd2aae3a1d5e6bf59a1615a), text extracted with pypdf, `grep -n -i 'Device A\|Device B'`;
`curl -s https://zenodo.org/api/records/5722484` (file list); `curl -sL -o
~/ch-data-scout/oh2021_zenodo/fig1f "https://zenodo.org/records/5722484/files/fig1f?download=1"`
(md5 8c3ea5b80f0904d5290dfdad37fe1a39, matches the record). Three literature searches
(sample physics, THF/DMFT theory, STM calibration); only the quotes marked *verified*
below were checked against primary text here. Nothing outside `docs/` changed.

**Metrics.** No new fit numbers; **not measured**: the Fig. 1f test. Facts, with status:

| claim | source | status |
|---|---|---|
| "As Device B is Device A from Ref. 20 [Wong 2020]"; Oh Device A made with Elvacite instead of PMMA | Oh 2021 Methods, arXiv:2109.13944 | *verified* |
| Oh Device A: 1.13°, 0.4 % strain; Oh Device B: 1.06°, 0.1 % strain; Fig. 1f = "Same as d, except for Device B" | Oh 2021 Fig. 1 caption | *verified* |
| Wong Device A: λ ≈ 13.3 nm, 1.06°, **0.1 %** strain; angles "within ±0.01°" | Wong 2020, arXiv:1912.06145 | *verified* (corrects entry 24's "none stated") |
| Wong's ν ticks: "Equally spaced shaded bars are drawn over dips in the zero-bias conductance" | Wong 2020 ED Fig. 1 | *verified*: Wong's calibration is the same observable as `fit_gate_axis`, so entry 18's agreement with it is not independent |
| Cascades seen at 0.97–1.17° within Devices A and B | Wong 2020 ED caption | *verified* |
| Oh Fig. 1f: V_g −36.6..−10 V (134 × 0.2 V), V_s ±40 mV (401), ~0.2 K | Zenodo file, loaded | *verified* |
| Choi 2021 ν from Landau fans (ν = 0, ±4); θ from AA spacing at 2 K; high-T angles deduced from ν = ±4 | Choi Nat. Phys. SI §2 | unverified literature note |
| Choi Nature 2021: B = 0 gap features sit "below (in V_Gate) the expected gap position" | arXiv:2008.11746 | unverified literature note; a candidate cause of entry 22's low-biased lever arms |
| Tip/back-gate capacitance ratio ≈ 20 from tilted charging lines; setpoint-dependent | Choi 2019, arXiv:1901.02997 | unverified literature note; same size as our κ in filling units (≈0.014 ν/mV) |
| Twist disorder within one device: span 0.10–0.13°, σ ≈ 0.025° | Uri 2020, arXiv:1908.04595 | unverified literature note |
| Rai et al. PRX 2024 used CT-QMC, not IPT; IPT for THF is Călugăru et al. arXiv:2509.18256: μ(ν) off by ≤10 meV at ν ≈ 0.6–0.9, "more Mott-like", gaps not exactly at integers | 2309.08529, 2509.18256 | unverified literature note |
| THF-DMFT with 0.15 % strain + relaxation (Crippa, …, Wehling) gives the ±10 meV feature and particle-hole asymmetry absent from unstrained DMFT | arXiv:2509.19436 | unverified literature note |
| Ordering at ~15 K (ν = 0, −1) and ~10 K (ν = −2) in THF-DMFT; grid is at 11.6 K, data at 0.2–6 K | 2309.08529 | unverified literature note |
| No published quantitative THF-DMFT fit to Wong/Oh/Choi STM cascades; no SBI/emulator on TBG cascades | searches | unverified literature note (absence) |

**Reading.** (1) The organisers' question "whether Wong 2020 and Oh 2021 agree for one device" can
only be answered with Oh Device B, and the only Device B gate map is Fig. 1f, which the organisers
did not convert. (2) Entry 24's lever-arm numbers remain valid as two devices; the 3.6σ is then
expected (different stacks, different hBN), not a finding. (3) Edge-pinned ε and θ in C's real fits
(entry 19) are better read as model misspecification (strain, particle-hole asymmetry, 11.6 K vs
sub-6 K, IPT bias) than as physical values; this is a reading, not a measurement.

**Failure modes.** (1) Unverified literature notes can be wrong; each must be checked before it goes into a
team claim. (2) Fig. 1f spans ν ≈ −4.1..−1.3 on Wong's calibration, and at 0.2 K the
superconducting gap suppresses zero-bias conductance between ν = −2 and −3, so the zero-bias dip
observable used by `fit_gate_axis` is confounded there; the test design must allow for this.
(3) Same device does not mean same spot: with σθ ≈ 0.025°, the lever arm can differ by ~5 %
between locations.

## 2026-12-15 — 26. Pre-registration: same-device test on Oh 2021 Fig. 1f (Device B = Wong Device A)

**Decided.** Fix the test before Fig. 1f is analysed (only its axes have been read, entry 25). The
question is the organisers' "do two measurements of one device agree", asked of the lever arm,
which depends on the gate dielectric and the local angle, not on the cooldown's charge offset.

**Command.** `python scripts/real_oh_device_b.py ~/ch-data-scout/oh2021_zenodo/fig1f`
(written after this entry; data not committed). Detector: `realaxes.zero_bias_ratio` and
`realaxes._dips` with their frozen constants (`realaxes.py` md5 290a8480ff83ff0241e8c45d0bdfd8b6,
unchanged since 672533d). Bias V → mV and gate sorted increasing; no other processing.

**Metrics.** **not measured** yet. Rule, fixed here:

- *Reference.* Wong 2020 Device A, data-derived lever arm 9.400 ± 0.225 V/ν (entry 18). Tolerance
  for "same device": σ = 0.225 ⊕ 5 % twist disorder between spots (σθ ≈ 0.025°, entry 25)
  = 0.52 V/ν.
- *Estimator.* Integer comb: for dv in 6.00–15.00 V/ν (0.01 steps), with the offset c free, score
  = RMS over detected dips of the distance from (V_i − c)/dv to the nearest integer. Dips are
  every minimum `_dips` returns (depth below DEEP = 0.25); none removed by hand.
- *Verdicts.* INCONCLUSIVE if fewer than 3 dips, or if the best score exceeds 0.15 ν, or if more
  than one separate local minimum (more than 0.5 V/ν apart) scores ≤ 0.15 ν. Otherwise PASS if
  |dv_best − 9.400| ≤ 2σ = 1.04 V/ν, else FAIL. Reported but not a verdict: dv_best against Oh
  Device A's 12.009 V/ν (entry 18), and the dv range scoring within 0.05 ν of the best.

**Reading.** A PASS says the two papers agree on the device's gate response; a FAIL with a clean
comb says they do not (spot-to-spot angle beyond 5 %, or a changed gate stack). An INCONCLUSIVE is
not a pass.

**Failure modes.** (1) At ~0.2 K the superconducting gap (ν between −2 and −3) and the correlated
insulator can add zero-bias minima off the integers; the 0.15 ν cut and the ambiguity rule are
meant to turn that into INCONCLUSIVE, not a false verdict. (2) The span is only ~2.8 ν, so at most
3–4 integer dips can appear. (3) Combs at simple ratios of the true dv can also fit; the dv window
6–15 excludes ×½ and ×2 of 9.4 but not every ratio, hence the ambiguity rule.

## 2026-12-15 — 27. Same-device test on Oh Fig. 1f: INCONCLUSIVE (no dips); post-hoc consistent with Wong's calibration

**Decided.** Record the entry-26 verdict as INCONCLUSIVE and do not re-run with a loosened
detector (that would be a second, post-hoc test). The organisers' "one device" question stays
open on the lever arm; the post-hoc reading below goes into the team's Task 3 notes only with
that label.

**Command.** `python scripts/real_oh_device_b.py ~/ch-data-scout/oh2021_zenodo/fig1f`; post-hoc
profile inline (`zero_bias_ratio` local minima, `scipy.signal.argrelmin`, order 3), and
`realaxes.fit_gate_axis` on wong2020 fig1c_low_res for the reference offset.

**Metrics.** Loading: the file's last gate sweep (−36.6 V) is unfinished (161 missing points at
V_s ≥ +8 mV) and that column is dropped; 133 × 401 remain, V_g −36.4..−10.0 V.
*Pre-registered:* median zero-bias ratio 0.76; dips below DEEP = 0.25: **0** → **INCONCLUSIVE**.
*Post-hoc (not a verdict):* the ratio's minima are 0.33 at −36.4 V (scan end), a shoulder 0.51 at
−34.6 V, and a broad minimum 0.60 at −24.6 V; maximum 1.12 near −15 V.
Wong Device A on its own cooldown (data-derived, entry 18): v_cnp 1.36 V, 9.400 V/ν, so ν = −4, −3,
−2 at −36.2, −26.8, −17.4 V. Carried to Fig. 1f with **no** offset refit: the strongest
suppression sits at the predicted ν = −4 (−36.2 V predicted, scan ends at −36.4 V), and the broad
minimum at −24.6 V maps to ν = −2.76, inside the ν = −2..−3 range where Oh place the
superconducting gap; Oh's two Device B spectra (−19.8, −25.6 V) map to ν = −2.25 and −2.87.

**Reading.** (1) The frozen detector was set on ~6 K maps (sharp integer dips); at ~0.2 K with
0.2 mV steps, the zero-bias signal is dominated by broad correlated/superconducting suppression,
so the pre-registered comb had nothing to fit. (2) Post hoc, Wong's calibration from 2020 places
Fig. 1f's features at sensible fillings without any adjustment, which is what one device on one
gate predicts; but it rests on one feature at the scan edge and one broad minimum, so it cannot
measure the lever arm. (3) A real lever-arm test needs a second sharp marker in Fig. 1f; the
finite-bias cascade (resets) is the candidate, and that is B's extractor (entry 24: not yet
validated on real maps).

**Failure modes.** (1) The ν = −4 coincidence uses the last column of the scan; a minimum at an
edge is partly an edge effect. (2) The gate offset can drift between cooldowns (2020 vs 2021), so
the zero-offset agreement may be partly luck. (3) The post-hoc reading was formed after the
verdict and must not be cited as a pass.

## 2026-12-16 — 28. Pre-registration: does the 11.6 K theory fit better closer to 11.6 K? (Choi Fig. 4f–i)

**Decided.** Test temperature as a named cause of "where the theory fails", on the one dataset
where only temperature changes: Choi et al. 2021 Fig. 4f/g/h/i, one spot (1.07°, B = 0), at 2, 7,
9.5 and 20 K (caption, arXiv:2102.02209; Choi: "as temperature increases, the cascade features
become more pronounced, and their onset more closely follows integer filling"). The theory grid
is at 11.6 K, and THF-DMFT orders at ~10–15 K (entry 25, unverified literature note). Fixed before C's
matcher has been run on any of these folders (entry 22 ran only A's lever-arm detector on them).

**Command.** `PYTHONPATH=$HOME/ch-c-inference/src python scripts/real_choi_temperature.py
--work ~/ch-data-scout/choi2021/extracted` (written after this entry; C's code read-only at
origin/c/inference d6e6046; data not committed).

**Metrics.** **not measured** yet. Protocol, identical for all four temperatures:

- *Window.* Gate −6.00..+1.90 V at 0.1 V steps (Fig. 4f is −8..1.95 V at 0.05 V: every second
  column from −6.00 V); bias −100..+100 mV. Loader `real_choi_twist.load_folder` (lock-in R).
- *Calibration.* One for all: the organisers' Fig. 4a calibration (v_cnp 0.27 V) with the lever
  arm scaled by θ² to 1.07° (1.311 V/ν), passed to C's `infer` with dv_rel_tol 0.10 (covers A's
  1.18–1.23 V/ν from entry 22) and vcnp_tol 0.5 V.
- *Primary score.* r* = the largest warped correlation C's matcher finds over all cascades and
  broadening banks (`_compute_marginal_terms`). Also reported: best match (θ, ε, w0/w1), max_p,
  fitted axes, and which parameters sit at a grid edge or bound.
- *Verdict on 2, 7, 9.5 K* (20 K reported, not in the verdict): SUPPORTS "temperature mismatch
  degrades the fit" if r*(2 K) is the lowest of the three; CONTRADICTS if it is the highest;
  MIXED otherwise.
- *Confound check.* Noise proxy per map: median over gate columns of the RMS of (D − D smoothed
  by a 5 mV Gaussian along bias) / mean(D). If r* ranks exactly opposite to the noise proxy
  across the three, the verdict is reported as CONFOUNDED (noise, not temperature, could order it).

**Reading.** n = 1 spot, 3 temperatures: at best a consistent direction, not a measurement of the
size of the effect.

**Failure modes.** (1) C's broadening banks can absorb thermal smearing, so r* tests the
physics change (ordering, cascade shape), not mere broadening; that is intended. (2) The sessions
are separate sweeps; tip state can differ between them. (3) The gate offset is free within
±0.5 V and the lever arm within ±10 %, the same for every temperature.

## 2026-12-16 — 29. Temperature test on Choi Fig. 4f–i: SUPPORTS (fit quality rises toward 11.6 K); noise ruled out post hoc

**Decided.** Record the entry-28 verdict as SUPPORTS and put temperature in the per-sample table
as a measured cause of misfit for the sub-K and 2 K maps (Oh 0.2–0.25 K, Choi Fig. 4a 0.4 K, Choi
Fig. 4f 2 K), with the n = 1-spot caveat. C's code read-only (d6e6046, worktree untouched).

**Command.** `PYTHONPATH=$HOME/ch-c-inference/src python scripts/real_choi_temperature.py --work
~/ch-data-scout/choi2021/extracted`; post-hoc control inline: white noise added per gate column to
Fig. 4h and 4g until the noise proxy matches Fig. 4f's (seeds 1–3), r* recomputed.

**Metrics.** Common window gate −6.0..1.9 V (80 columns), |bias| ≤ 100 mV; calibration 0.27 V,
1.311 V/ν (±10 %, ±0.5 V) for all.

| map | T | r* | noise proxy | best match (θ vs 1.07) | ε | w0/w1 | max_p | at edge/bound |
|---|---|---|---|---|---|---|---|---|
| Fig. 4f | 2 K | **0.285** | 0.111 | 1.06 (−0.01) | 9 | 0.7 | 0.80 | w0w1, γ_tip |
| Fig. 4g | 7 K | **0.452** | 0.088 | 1.08 (+0.01) | 10 | 0.7 | 0.95 | ε, w0w1, γ_tip |
| Fig. 4h | 9.5 K | **0.513** | 0.088 | 1.08 (+0.01) | 10 | 0.7 | 0.95 | ε, w0w1, γ_tip |
| Fig. 4i | 20 K | 0.537 | 0.056 | 1.06 (−0.01) | 9 | 0.7 | 0.90 | w0w1, γ_tip |

r* order over 2/7/9.5 K: 2 < 7 < 9.5 K; noise order is not its exact reverse (7 and 9.5 K tie at
0.088) → **SUPPORTS** by the entry-28 rule. *Post-hoc control (not a verdict):* noise-matched to
0.110, Fig. 4h r* 0.5121/0.5128/0.5124 (clean 0.5131), Fig. 4g 0.4514/0.4499/0.4487 (clean
0.4518): added noise moves r* by ≤ 0.003, against a 0.17–0.23 gap to 2 K.

**Reading.** (1) At one spot, the 11.6 K theory's best correlation with the data drops by ~45 %
from 9.5 K to 2 K, and white noise of the 2 K level does not reproduce the drop: the low-T map
differs in shape from what the paramagnetic 11.6 K theory produces, consistent with ordering
below ~10 K (entry 25) and with Choi's own description. (2) The best-match angle is stable
(1.06–1.08 vs the authors' 1.07) at every temperature: temperature degrades the match quality,
not the inferred θ. (3) γ_tip at its bound and w0/w1 at the 0.7 edge at every temperature, and ε
at 9–10: those misfits are not temperature-driven, which leaves strain and IPT bias as the
candidates for them. (4) 20 K, above the grid temperature, still scores highest; the
pre-registered verdict excludes it, and it fits Choi's remark that cascades are most pronounced
near ~20 K.

**Failure modes.** (1) One spot, one device; the direction is consistent, the size is not a
general number. (2) The noise proxy is high-frequency content along bias; at 2 K real sharp
features (correlated gaps) add to it, so it overstates noise, and the control's white noise is
largely removed by C's 1.5 meV smoothing; tip-state differences between sweeps are not
controlled. (3) Fig. 4f was recorded at 0.05 V gate steps and is subsampled to 0.1 V.

## 2026-12-16 — 30. Pre-registration: the per-sample table ("best match + where theory fails") and an off-grid control

**Decided.** Assemble one row per real STM gate map with C's best match, A's data-derived
calibration, sample conditions from the papers, and misfit flags, as the team's Task 3 headline.
Rules below fixed before the script is run on any panel new to C's matcher (Oh Fig. 1f, Wong
Ext. Data Fig. 4a/4b, Wong fig1c_high_res, fig3b, Oh fig1d).

**Command.** `PYTHONPATH=$HOME/ch-c-inference/src python scripts/a_sample_table.py` (written after
this entry; C's code read-only at d6e6046; output to `runs/sample_table.md`, git-ignored, copied
into entry 31).

**Metrics.** **not measured** yet. Rules:

- *Panels.* wong2020 fig1c_low_res, fig1c_high_res, fig3a, fig3b (9 T); oh2021 fig1c, fig1d; Oh
  Fig. 1f (Zenodo, entry 26); choi2021 fig4a; Choi Fig. 4f/g/h/i (entry 29 settings, not re-run
  differently); Wong Ext. Data Fig. 4b (1.21°) and 4a (0.85°) (Zenodo 3653524, entry 21).
- *Calibration.* A's `fit_gate_axis` where its verdict is supported or provisional; otherwise
  the organisers' calibration; Oh Fig. 1f uses Wong Device A's data-derived calibration (same
  device, entry 25); Ext. Fig. 4a (A refused, no organisers' calibration) uses Wong Device B's
  9.79 V/ν scaled by (0.85/1.05)², which uses the authors' angle and is flagged *not blind*.
  C's real-data tolerances: dv_rel_tol 0.01, vcnp_tol 0.5 V. If A's tip gating is resolved
  (|κ| > 0.06 V/mV), a deshear row is added.
- *Columns.* Device, site, T, B, strain (paper), θ_authors (shown after the fit), best match
  θ/ε/w0w1, max_p, r*, parameters at a grid edge or bound, and a misfit note built only from
  logged results.
- *Off-grid control (the only verdict).* Ext. Fig. 4b (authors 1.21°) and 4a (0.85°) are 0.11 and
  0.15° outside the grid. PASS if C's best θ is at the nearest grid edge (1.10 and 1.00) for
  both: then "θ at an edge" is a usable off-grid flag. FAIL if either returns an interior θ: then
  an interior θ does not prove a sample is on-grid, and the θ column must carry that caveat.
- *Strain.* Descriptive only, no verdict: across these samples strain is confounded with
  temperature, site and device (Oh A is both the coldest and the most strained).

**Reading.** The table is an assembly of logged and new fits; only the off-grid control is a test.

**Failure modes.** (1) r* is not comparable across panels with different windows and bias ranges;
it is shown for within-row context. (2) Partial-range panels (high_res, fig1d, Fig. 1f) constrain
the axes weakly. (3) fig3b at 9 T is outside the model (0 T); it is a scope row, not a fit.

## 2026-12-16 — 31. Per-sample table assembled; off-grid control FAILS: spectral θ is not reliable off-grid, the lever arm is

**Decided.** (1) The per-sample table below is the team's Task 3 draft, with the θ column caveated:
C's matcher returned an interior θ (1.02) for a sample the authors put at 1.21°, so an interior
best-match θ does not show a sample is on-grid, and agreement with the authors on on-grid samples
is weaker evidence than it looks. (2) For twist angle, report the gate lever arm (θ² scaling
within one device, entry 21, pre-registered PASS) alongside the spectral θ: it recovers the
off-grid sample where spectral matching does not. C's code read-only (d6e6046, worktree clean).

**Command.** `PYTHONPATH=$HOME/ch-c-inference/src python scripts/a_sample_table.py` (two loader
fixes during the run, neither touching a rule: an empty-candidate guard after C's matcher returned
no terms for oh fig1d, and a row-key typo for Choi Fig. 4f–i); implied angle from entry 21's
numbers inline.

**Metrics.** Table (`runs/sample_table.md`; r* is not comparable across rows with different
windows):

| sample | device / site | T, B | strain | calibration | best match theta (authors) | eps | w0/w1 | max_p | r* | at edge / bound | where the theory fails (flags) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| wong fig1c_low_res | Wong A = Oh B / AA | 6 K, 0 T | 0.1 % | A (supported) | 1.06 (1.06) | 4 | 0.7 | 0.62 | 0.200 | eps, w0w1, gamma_tip | gamma_tip at bound: misspecified (log 19); eps at grid edge: absorbs missing physics (strain/screening, log 25); w0/w1 at grid edge |
| wong fig1c_low_res + deshear (kappa -0.142) | Wong A = Oh B / AA | 6 K, 0 T | 0.1 % | A (supported) | 1.04 (1.06) | 4 | 0.8 | 0.90 | 0.212 | eps | eps at grid edge: absorbs missing physics (strain/screening, log 25) |
| wong fig1c_high_res | Wong A = Oh B / AA | 6 K, 0 T | 0.1 % | organisers' | 1.00 (1.06) | 4 | 0.8 | 0.98 | 0.286 | theta, eps | eps at grid edge: absorbs missing physics (strain/screening, log 25); partial filling range: axes weakly constrained |
| wong fig3a | Wong B / AB | 6 K, 0 T | 0.2 % | A (provisional) | 1.06 (1.05) | 9 | 0.7 | 0.88 | 0.502 | w0w1, gamma_tip | gamma_tip at bound: misspecified (log 19); w0/w1 at grid edge; AB site: remote-band weight, f-electron DMFT less direct |
| wong fig3a + deshear (kappa -0.105) | Wong B / AB | 6 K, 0 T | 0.2 % | A (provisional) | 1.06 (1.05) | 9 | 0.7 | 0.84 | 0.490 | w0w1, gamma_tip | gamma_tip at bound: misspecified (log 19); w0/w1 at grid edge; AB site: remote-band weight, f-electron DMFT less direct |
| wong fig3b | Wong B / AB | 6 K, 9 T | 0.2 % | organisers' | 1.02 (1.05) | 9 | 0.7 | 0.45 | 0.432 | w0w1, gamma_tip | B = 9 T: outside the model (0 T); gamma_tip at bound: misspecified (log 19); w0/w1 at grid edge; AB site: remote-band weight, f-electron DMFT less direct |
| oh fig1c | Oh A / AA | 0.25 K, 0 T | 0.4 % | A (supported) | 1.08 (1.13) | 8 | 0.7 | 1.00 | 0.324 | w0w1, gamma_tip | authors' angle off-grid; T = 0.25 K, below the ~10 K ordering scale: match quality drops at low T (log 29); gamma_tip at bound: misspecified (log 19); w0/w1 at grid edge; strain 0.4 %: not in the model |
| oh fig1d | Oh A / AA | 0.2 K, 0 T | 0.4 % | organisers' | no fit (1.13) | - | - | - | - | - | C's matcher returns no candidate: gate window too narrow for its axis search |
| choi fig4a | Choi / AB | 0.4 K, 0 T | < 0.3 % (region) | A (provisional) | 1.06 (1.06) | 9 | 0.7 | 0.83 | 0.452 | w0w1, gamma_tip | T = 0.4 K, below the ~10 K ordering scale: match quality drops at low T (log 29); gamma_tip at bound: misspecified (log 19); w0/w1 at grid edge; AB site: remote-band weight, f-electron DMFT less direct |
| oh fig1f | Oh B = Wong A / AA | 0.2 K, 0 T | 0.1 % | Wong A (A, other cooldown) | 1.02 (1.06) | 5 | 0.8 | 0.96 | 0.409 | - | T = 0.2 K, below the ~10 K ordering scale: match quality drops at low T (log 29); partial filling range: axes weakly constrained |
| choi fig4f | Choi / ? | 2 K, 0 T | < 0.3 % (region) | entry 29 (4a, theta^2-scaled) | 1.06 (1.07) | 9 | 0.7 | 0.80 | 0.285 | w0w1, gamma_tip | T = 2 K, below the ~10 K ordering scale: match quality drops at low T (log 29); gamma_tip at bound: misspecified (log 19); w0/w1 at grid edge; partial filling range: axes weakly constrained |
| choi fig4g | Choi / ? | 7 K, 0 T | < 0.3 % (region) | entry 29 (4a, theta^2-scaled) | 1.08 (1.07) | 10 | 0.7 | 0.95 | 0.452 | eps, w0w1, gamma_tip | gamma_tip at bound: misspecified (log 19); eps at grid edge: absorbs missing physics (strain/screening, log 25); w0/w1 at grid edge |
| choi fig4h | Choi / ? | 9.5 K, 0 T | < 0.3 % (region) | entry 29 (4a, theta^2-scaled) | 1.08 (1.07) | 10 | 0.7 | 0.95 | 0.513 | eps, w0w1, gamma_tip | gamma_tip at bound: misspecified (log 19); eps at grid edge: absorbs missing physics (strain/screening, log 25); w0/w1 at grid edge |
| choi fig4i | Choi / ? | 20 K, 0 T | < 0.3 % (region) | entry 29 (4a, theta^2-scaled) | 1.06 (1.07) | 9 | 0.7 | 0.90 | 0.537 | w0w1, gamma_tip | gamma_tip at bound: misspecified (log 19); w0/w1 at grid edge |
| wong ext4b | Wong A = Oh B / AA | 6 K, 0 T | 0.2 % | A (supported) | 1.02 (1.21) | 5 | 0.8 | 0.56 | 0.287 | - | authors' angle off-grid |
| wong ext4b + deshear (kappa -0.071) | Wong A = Oh B / AA | 6 K, 0 T | 0.2 % | A (supported) | 1.00 (1.21) | 4 | 0.7 | 0.59 | 0.304 | theta, eps, w0w1, gamma_tip | authors' angle off-grid; gamma_tip at bound: misspecified (log 19); eps at grid edge: absorbs missing physics (strain/screening, log 25); w0/w1 at grid edge |
| wong ext4a | Wong B / AA | 6 K, 0 T | 0.3 % | Wong B x (0.85/1.05)^2 - NOT BLIND | 1.00 (0.85) | 4 | 0.7 | 1.00 | 0.086 | theta, eps, w0w1 | authors' angle off-grid; eps at grid edge: absorbs missing physics (strain/screening, log 25); w0/w1 at grid edge; strain 0.3 %: not in the model |

Off-grid control (entry 30): ext4b (1.21 deg) -> 1.02, ext4a (0.85 deg) -> 1.00; VERDICT: FAIL

*Lever arm instead of spectra* (from entries 18 and 21, no new fit): on Wong Device A,
θ = 1.06° × √(11.866 / 9.400) = **1.191 ± 0.025°** for Ext. Fig. 4b, against the authors' 1.21°,
where the spectral best match gives 1.02. This angle is relative: it borrows the authors' 1.06° for
the reference spot of the same device.

**Reading.** (1) **Off-grid control FAIL.** For 1.21° the matcher picks 1.02, with max_p 0.56 and
nothing at an edge (before deshear), so neither "θ at an edge" nor r* flags it. For 0.85° it
picks the 1.00 edge with the lowest r* in the table (0.086), but that row's calibration is not
blind. The matcher's θ is driven by spectral shape after five nuisance axes are fitted, and
outside the grid those axes can absorb the change. (2) Hence the authors-agreement on on-grid
samples (Wong fig1c 1.06/1.06, fig3a 1.06/1.05, Choi 1.06–1.08/1.06–1.07) is consistent but
not proof, and Oh A's 1.08 against 1.13° cannot be read as "the sample is at 1.08". (3) Misfit
flags common to nearly every row: γ_tip at its bound and w0/w1 at 0.7. Temperature is a
measured cause for the sub-10 K rows (entry 29). ε sits at 4 on Wong Device A and at 9–10 on the
AB-site and Choi rows. (4) Removing the measured tip-gating tilt on Wong fig1c frees γ_tip and
w0/w1 (0.8, interior) and raises max_p to 0.90 but keeps ε at 4. (5) Partial-range rows
(fig1c_high_res 1.00, Oh Fig. 1f 1.02, oh fig1d no fit) are not usable for θ. (6) Strain is
not separable here (entry 30).

**Failure modes.** (1) One off-grid sample above and one below the grid, the lower with a
non-blind calibration; a second above-grid map would firm up the FAIL. (2) The lever-arm angle
needs a same-device reference with a known angle and fails where the lever arm is biased
(Choi, entry 22: −6 to −10 %). (3) Conditions in the table are from the papers; the Choi Fig.
4f–i site is not stated in the caption and is shown as "?".

## 2026-12-16 — 32. Pre-registration: synthetic off-grid test (leave-the-edge-out)

**Decided.** Measure, on many labelled items, what entry 31 saw once: what C's matcher returns
when the true θ is outside its library, and whether anything it reports flags that. Fixed before
the script is run.

**Command.** `PYTHONPATH=$HOME/ch-c-inference/src python scripts/a_offgrid_synth.py` (written after
this entry). C's code is read-only: the reduced libraries are built by filtering
`theory_index` inside this script's process; no file in C's tree changes.

**Metrics.** **not measured** yet. Protocol:

- *Items.* Fresh pseudo-experiments from the organisers' forward model
  (`cascade_hunters.forward`, as in `ch_team.simulate.draw`, grid wong2020-low,
  max_nu_gap 0.151), 4 per (level, profile) cell = 48 per truth set, seed 9901 (top) and 9951
  (bottom). Top truths: the 11 θ = 1.10 cascades; bottom truths: the 15 θ = 1.00 cascades.
- *Arms.* Library with the truth's θ row and its neighbours removed so the true θ sits Δ beyond
  the library edge: top Δ = 0.02 / 0.04 / 0.08 (library θ ≤ 1.08 / ≤ 1.06 / ≤ 1.02), bottom
  Δ = 0.02 / 0.04 / 0.08 (library θ ≥ 1.02 / ≥ 1.04 / ≥ 1.08). Control: the full library on the
  same items. Inference: C's default Task 2 mode (`infer(pe)`).
- *Primary.* Edge fraction = share of items whose predicted θ is the library edge nearest the
  truth. Verdict: the edge flag is RELIABLE if the edge fraction is ≥ 0.9 in every arm,
  UNRELIABLE if it is < 0.9 in any arm.
- *Secondary.* Can the matcher's own outputs flag off-library items? For r* and max_p, the paired
  AUC of off-library (each arm) against the control on the same maps. A flag is USABLE if
  AUC ≥ 0.8 for every arm at Δ ≥ 0.04.

**Reading.** Δ = 0.02–0.04 brackets Oh Device A (1.13° vs a 1.10 edge); Δ = 0.08 is the closest
the grid allows to Ext. Fig. 4b (0.11°).

**Failure modes.** (1) Pseudo-experiments come from the same model the library is built from, so
this measures off-library behaviour, not the model-vs-reality gap of the real samples; real data
can only be worse. (2) At Δ = 0.08 the library holds two θ values (top) or two (bottom), so the
θ choice is coarse. (3) 48 items per arm: an edge fraction carries ±0.04–0.07 binomial error.

## 2026-12-16 — 33. Synthetic off-grid test: edge flag UNRELIABLE, posterior overconfident, r* drops; w0/w1 absorbs the missing θ

**Decided.** (1) For any real sample, a best-match θ is reported only with the statement that the
matcher does not saturate at the library edge when the truth lies beyond it, and that its
posterior (max_p, hence σ) stays confident in that case. (2) Extending the grid above 1.10° (the
stretch goal) is the only way to fit Oh Device A's θ; recommend it to D with this entry as the
reason. (3) w0/w1 at an edge on the real rows (entry 31) is read as a possible absorber of
missing physics, not as a measured tunnelling ratio. C's code read-only (d6e6046).

**Command.** `PYTHONPATH=$HOME/ch-c-inference/src python scripts/a_offgrid_synth.py` (4 per cell,
seeds 9901 / 9951; ~100 s); post-hoc ε and w0/w1 shifts on the top Δ = 0.04 arm inline.

**Metrics.** Control (full library, same maps): θ correct 1.000 (top, 48 items) and 0.958 (bottom);
median r* 0.975 / 0.972; median max_p 1.00 / 1.00.

| side, Δ | library θ | edge fraction | predicted θ (counts) | median r* (AUC) | median max_p (AUC) |
|---|---|---|---|---|---|
| top 0.02 | 1.00–1.08 | 0.625 | 1.08: 30, 1.04: 11, 1.02: 4, 1.00: 3 | 0.939 (0.93) | 0.96 (0.90) |
| top 0.04 | 1.00–1.06 | **0.062** | 1.04: 21, 1.02: 19, 1.00: 5, 1.06: 3 | 0.928 (0.96) | 0.89 (0.96) |
| top 0.08 | 1.00–1.02 | 0.729 | 1.02: 35, 1.00: 13 | 0.923 (0.98) | 0.91 (0.91) |
| bottom 0.02 | 1.02–1.10 | 1.000 | 1.02: 48 | 0.935 (0.83) | 1.00 (0.48) |
| bottom 0.04 | 1.04–1.10 | 0.562 | 1.04: 27, 1.08: 11, 1.06: 10 | 0.895 (0.96) | 0.99 (0.64) |
| bottom 0.08 | 1.08–1.10 | 0.833 | 1.08: 40, 1.10: 8 | 0.885 (0.99) | 1.00 (0.53) |

**VERDICT** (entry 32 rules): edge flag **UNRELIABLE** (< 0.9 in 5 of 6 arms); r* as an
off-library flag **USABLE** (AUC 0.96–0.99 at Δ ≥ 0.04); max_p **NOT USABLE** (AUC 0.53–0.64 on
the bottom side, median max_p 0.99–1.00 while wrong).
*Post-hoc (not a verdict), top Δ = 0.04:* mean predicted θ 1.029 against a true 1.10; w0/w1
shifted by −0.090 on average (−0.10 for every interior pick), ε by −0.44.

**Reading.** (1) With the true θ 0.04 above the library, 94 % of picks land inside the grid, mostly
0.06–0.08 below the edge: the same failure as Ext. Fig. 4b (1.21° → 1.02, entry 31), now on 48
labelled items, so that real-data result was not a fluke. (2) The matcher compensates mainly
through w0/w1 (one grid step down), so a missing θ is not just mis-reported but pushes another
parameter; every real row sits at w0/w1 = 0.7, which this makes a candidate symptom of the
model-reality gap rather than a measurement (an inference, untested on real data). (3) The
posterior stays near-certain while wrong (median max_p ≥ 0.89, ≥ 0.99 on the bottom side), so
σ from it would under-cover any sample outside the library. (4) r* falls by 0.04–0.09 against the
in-library control and separates the two well on synthetic data; on real data every r* is
0.09–0.54 (entry 31) because of the model-reality gap, so an absolute r* threshold does not
transfer, only within-sample comparisons (as in entry 29) do.

**Failure modes.** (1) Same-model synthetic data: real samples carry the model-reality gap on top,
so these failure rates are a lower bound. (2) 48 items per arm (binomial ±0.07 at 0.5). (3) The
non-monotone pattern (Δ = 0.04 worse than 0.08 at the top) is partly the library size: at
Δ = 0.08 only two θ values remain.

## 2026-12-16 — 34. Grid extension is feasible: Călugăru et al. tabulate THF parameters for θ = 0.70–1.60°

**Decided.** Tell D that the parameter source for θ > 1.10° exists and is the same one the
organisers used, so the grid extension (entry 33) is blocked only on compute and ownership, not
on inputs. No solver run here (D's lane).

**Command.** `curl -sL -o ~/ch-data-scout/papers/calugaru2023/calugaru2023.pdf
https://arxiv.org/pdf/2303.03429` (162 pages, md5 ce9319064eba60ff406e22f4e93ccb2a), text with
pypdf, Appendix I read; organisers' parameters from the `params_json` of grid cascade
th1.06_xi10_eps6 (w0/w1 0.8).

**Metrics.** Appendix I ("Tables with numerical results") covers θ = 0.70–1.60° in 0.02° steps,
w0/w1 = 0.0–1.0 in 0.1 steps, ξ = 2–50 nm. Check at θ = 1.06°, w0/w1 = 0.8, ξ = 10 nm, paper vs
organisers: α1 0.821/0.821, α2 0.571/0.571, λ 0.339/0.339, W 0.955/0.955, t0 0.080/0.08, γ
−26.184/−26.184, M 2.528/2.528, v* −4.335 eV·Å / −4335 meV·Å, v′* 1.633/1633, v″* −0.0321/−32.1,
U1 58.16/58.16, U2 2.22/2.22: **all equal**. The organisers' JSON cites the same appendix
("tables_for_arxiv_2.pdf").

**Reading.** Parameters for θ = 1.12–1.22° (Oh Device A at 1.13°, Wong Ext. Fig. 4b at 1.21°)
and 0.84–0.86° (Ext. Fig. 4a) can be built by the same mapping; V and WAV follow from θ and
(W1 + W3)/2 as in the organisers' JSON. Not checked: whether the solver converges there (the
organisers note θ = 1.10 with w0/w1 = 0.7 is unstable).

**Failure modes.** (1) One grid point checked; the mapping should be re-verified on two or three
more before use. (2) pypdf text extraction places each single-particle table before its θ heading;
reading the wrong block gives the neighbouring angle.

## 2026-12-16 — 35. A's submission path moved out of C's file; a/axis-fit now merges after c/inference with no conflict

**Decided.** Move A's additions to `src/ch_team/inference.py` (`lattice`, `posterior`,
`box_argmax`, `predict`, from 4383936 under D-030/D-034) unchanged into a new A-owned module
`src/ch_team/a_inference.py`; restore `inference.py` byte-for-byte to the merge base 9d51641
(its header: "OWNER: C. Nobody else edits this file"); rename A's `tests/test_inference.py` to
`tests/test_a_inference.py`. `make_submission.py` gets `--pipeline c|a` (default c = C's
`ch_team.inference.predict`, a stub on this branch until c/inference is merged). D-030 assumed C's
role was unassigned; it is not (HANDOFF §12), so the code now matches ownership. No new decision ID
is added, to keep the decision numbering C proposed for the merges (D-021..D-034 on a/axis-fit
unchanged).

**Command.** `git checkout 9d51641 -- src/ch_team/inference.py`; `git mv tests/test_inference.py
tests/test_a_inference.py`; imports in `scripts/ac_export.py` and `scripts/calibrate_temperature.py`
switched to `ch_team.a_inference`; `pytest -q tests`; `python scripts/make_submission.py --split
test --pipeline a --out submissions/scratch_test_a_inference.csv` then `cmp` against
`submissions/test_v1_margin.csv`; `git merge-tree --write-tree --name-only origin/c/inference
a/axis-fit` before and after.

**Metrics.** Tests 25 passed. Rebuilt test CSV (240 rows): **byte-identical** to
`test_v1_margin.csv`. `inference.py` diff against 9d51641: empty. Simulated merge onto
origin/c/inference (d6e6046): before, 2 conflicts (`src/ch_team/inference.py` content,
`tests/test_inference.py` add/add); after: see the commit that records this entry's merge check.

**Reading.** A's pipeline stays reproducible under its own name; C's file is C's again; whoever
merges a/axis-fit after c/inference takes C's `inference.py` and tests without hand-resolving.

**Failure modes.** (1) On this branch `make_submission.py` without `--pipeline a` now reaches C's
stub and raises NotImplementedError until c/inference is merged; that is intended. (2) Any
teammate code importing `posterior`/`box_argmax` from `ch_team.inference` on a/axis-fit must switch
to `ch_team.a_inference` (none found in this tree).

## 2026-12-16 — 36. Merge check for entry 35: clean, and the merged tree's tests pass

**Decided.** Record the "after" result that entry 35 deferred. Nothing merged; check only.

**Command.** `git merge-tree --write-tree --name-only origin/c/inference a/axis-fit` at 5cabe2d
(exit 0); the resulting tree unpacked with `git archive | tar -x` into a temporary folder and
`PYTHONPATH=<tmp>/src pytest -q tests` run there; folder deleted after.

**Metrics.** Simulated merge of a/axis-fit (5cabe2d) onto origin/c/inference (d6e6046): **0
conflicts** (before entry 35: 2). Merged tree: `src/ch_team/inference.py` is C's (CascadeMatcher
present), `src/ch_team/a_inference.py` is A's (box_argmax present), tests are C's
`test_inference.py` plus A's `test_a_inference.py`; **32 passed**.

**Reading.** a/axis-fit can be merged right after c/inference without hand-resolution, as long as
neither side touches the other's files before then.

**Failure modes.** (1) Checked against c/inference at d6e6046; if C pushes more changes to files A
also changed, re-run the check. (2) The check covers git conflicts and the unit tests, not a full
end-to-end submission run on the merged tree.

## 2026-12-16 — 37. make_submission.py back to the original; A's path in make_submission_a.py; A's CSV archived

**Decided.** Following C's merge checklist: restore `scripts/make_submission.py` to the merge base
9d51641 (C's pipeline builds the team submission, `submissions/submission.csv`, on C's side), move
A's path into `scripts/make_submission_a.py`, and move A's CSV `submissions/test_v1_margin.csv` to
`submissions/archive/a_test_v1_margin.csv` so there is one clearly named submission file. Earlier
entries and decisions that name `submissions/test_v1_margin.csv` refer to this file at its new path.

**Command.** `git checkout 9d51641 -- scripts/make_submission.py`; `git mv
submissions/test_v1_margin.csv submissions/archive/a_test_v1_margin.csv`; `python
scripts/make_submission_a.py --split test --out /tmp/a_repro.csv` then `cmp` against the archived
file; `pytest -q tests`; `git merge-tree --write-tree --name-only origin/c/inference a/axis-fit`.

**Metrics.** Rebuilt CSV (240 rows) **byte-identical** to `submissions/archive/a_test_v1_margin.csv`;
`make_submission.py` diff against 9d51641 empty; tests 25 passed; merge check: see the commit
message of this entry's commit.

**Reading.** a/axis-fit no longer changes any file C's pipeline or submission path uses.

**Failure modes.** (1) Docs on other branches that point at `submissions/test_v1_margin.csv` need
the new path. (2) `make_submission.py` on this branch reaches C's stub until c/inference is
merged (unchanged from entry 35).

## 2026-12-16 — 38. Corrections from the audit: ε depends on the bias window; entry 29's title overstates; entry 37's merge check

**Decided.** (1) Withdraw entry 31's reading "ε sits at 4 on Wong Device A and at 9–10 on the
AB-site and Choi rows" as a sample property: it is set by the bias window. Real-sample ε is
reported only together with its window, and ε is compared between samples only on a common
window. (2) Entry 29's title ("fit quality rises toward 11.6 K") overstates: r* is highest at
20 K, above the grid temperature. The supported claim is narrower: *at one spot, the colder maps
(2 K, and 7 K less so) match the 11.6 K theory worse than the 9.5 and 20 K maps; the inferred θ
does not move.* The pre-registered verdict (2 < 7 < 9.5 K) stands. (3) Record the merge check
that entry 37 said was in its commit message (it was not). Both corrections came from an
independent read-only audit of all four branches; each was re-run here before
being recorded.

**Command.** `PYTHONPATH=$HOME/ch-c-inference/src python -` inline: C's `CascadeMatcher` (read-only,
d6e6046), A's `fit_gate_axis` calibration, tolerances 0.01 / 0.5, full bias range vs |E| ≤ 40 mV,
on wong2020 fig1c_low_res, fig3a and choi2021natphys fig4a; `git merge-tree --write-tree
--name-only origin/c/inference a/axis-fit` at 678fff3.

**Metrics.**

| panel | window | best match θ / ε / w0w1 | r* |
|---|---|---|---|
| wong fig1c_low_res | −75..75 mV (full) | 1.06 / **4** / 0.7 | 0.200 |
| wong fig1c_low_res | −40..39 mV | 1.08 / **10** / 0.7 | 0.432 |
| wong fig3a | −100..100 mV (full) | 1.06 / 9 / 0.7 | 0.502 |
| wong fig3a | −40..40 mV | 1.08 / 10 / 0.7 | 0.551 |
| choi fig4a | −100..100 mV (full) | 1.06 / 9 / 0.7 | 0.452 |
| choi fig4a | −40..40 mV | 1.08 / 10 / 0.7 | 0.429 |

Merge check at 678fff3: exit 0, no file changed on both a/axis-fit and c/inference since the
merge base.

**Reading.** On a common ±40 mV window all three maps land at ε = 10, w0/w1 = 0.7, θ = 1.08: the
low-energy part of the map (pinned windows) pulls ε to the top edge, and including the
high-energy branches (Wong's ±75 mV) pulls it to 4. No single ε fits both, which is itself a
"where the theory fails" statement, and it fits the direction of the IPT-vs-QMC difference
(narrower pinned windows in IPT, compensated by weaker interaction, i.e. larger ε). Oh's maps
span only ±40 mV, so any Wong-vs-Oh ε comparison in entries 19 and 31 was not like for like.

**Failure modes.** (1) Three panels, two windows; the window dependence is shown, its shape is
not mapped. (2) θ also shifts by one step (1.06 → 1.08) with the window on all three.

## 2026-12-16 — 39. Pre-registration: matched-window same-device test (does the best match track the device?)

**Decided.** Answer the organisers' "do Wong 2020 and Oh 2021 agree for one device" on a window
every relevant map covers, with discrimination controls. Disclosure: the read-only audit (entry
38) already reported a post-hoc version of this comparison (Oh Fig. 1f differs from Wong, other
devices agree with Wong); this run is an independent implementation with the rule below fixed
before it is executed, so it is a confirmation, not a blind test.

**Command.** `PYTHONPATH=$HOME/ch-c-inference/src python scripts/real_matched_window.py` (written
after this entry; C's code read-only at d6e6046; Oh Fig. 1f from `fetch_external.py`).

**Metrics.** **not measured** yet. Protocol:

- *Window.* Filling ν ∈ [−4.0, −1.2] (Oh Fig. 1f's span on Wong Device A's calibration) under each
  panel's own calibration, and |V_b| ≤ 40 mV. Columns and rows outside are dropped; nothing else.
- *Panels and calibration.* Wong fig1c_low_res (Wong A, 6 K) and fig1c_high_res (same device and
  cooldown, second scan); Oh Fig. 1f (Oh B = Wong A, 0.2 K, Wong A's data-derived calibration);
  controls on other devices: Oh fig1c (Oh A), Wong fig3a (Wong B), Choi fig4a. Calibration: A's
  `fit_gate_axis` where supported/provisional, else the organisers'. C's matcher, tolerances
  0.01 / 0.5.
- *Agreement* between two panels = the challenge's near-hit rule on their best matches
  (|Δθ| ≤ 0.02, |Δε| ≤ 1, same w0/w1).
- *Pairs.* (a) same cooldown: low_res vs high_res; (b) same device, other paper: low_res vs Oh
  Fig. 1f; (c) different devices: low_res vs each of Oh A, Wong B, Choi.
- *Verdict.* SAME-DEVICE AGREES if (b) agrees; it is DISCRIMINATING only if also at most 1 of the
  3 pairs in (c) agrees. CONDITIONS DOMINATE if (b) disagrees, (a) agrees and at least 2 of 3 in
  (c) agree. MIXED otherwise.

**Reading.** If CONDITIONS DOMINATE, the best match on this window is set by measurement
conditions (temperature, tip, scan), not by which device is measured, and "agreement" between
papers would carry no evidential weight either way.

**Failure modes.** (1) ~2.8 ν wide window: C's matcher may return no fit for some panel (then
that pair is "no fit", counted as not agreeing, and reported). (2) Oh Fig. 1f is at 0.2 K and
Wong at 6 K; temperature lowers fit quality (entry 29), so a disagreement in (b) is not by itself
evidence of a different device. (3) One window, one matcher.

## 2026-12-16 — 40. Matched-window same-device test: CONDITIONS DOMINATE — the best match does not track the device

**Decided.** For the organisers' "one device" question, report: on a common window
(ν −4.0..−1.2, |V_b| ≤ 40 mV) C's best match does not discriminate devices, so agreement or
disagreement between papers is not evidence about device identity. Wong Device A and its second
scan agree; so do two different devices (Oh A, Choi) with Wong A; the one map of the same device
in the other paper (Oh Fig. 1f) is the outlier. C's code read-only (d6e6046). This replaces the
withdrawn entry-24 reasoning and the inconclusive entry 27 as the team's J2 answer.

**Command.** `PYTHONPATH=$HOME/ch-c-inference/src python scripts/real_matched_window.py` (rule:
entry 39).

**Metrics.**

| panel | device | T | calibration | columns in window | best match θ / ε / w0w1 | r* |
|---|---|---|---|---|---|---|
| wong fig1c_low_res | Wong A | ~6 K | A (supported) | 27 | 1.06 / 9 / 0.7 | 0.628 |
| wong fig1c_high_res | Wong A, 2nd scan | ~6 K | organisers' | 177 | 1.06 / 9 / 0.7 | 0.599 |
| Oh Fig. 1f | Oh B = Wong A | 0.2 K | Wong A (other cooldown) | 132 | **1.02 / 5 / 0.8** | 0.409 |
| oh fig1c | Oh A | 0.25 K | A (supported) | 168 | 1.06 / 9 / 0.7 | 0.555 |
| wong fig3a | Wong B | ~6 K | A (provisional) | 54 | 1.02 / 10 / 0.7 | 0.650 |
| choi fig4a | Choi | 0.4 K | A (provisional) | 179 | 1.08 / 10 / 0.7 | 0.630 |

Pairs with Wong A low_res: (a) same cooldown **agree**; (b) same device, Oh Fig. 1f **differ**;
(c) Oh A **agree**, Wong B differ (θ two steps), Choi **agree** → 2/3 → **VERDICT: CONDITIONS
DOMINATE**.

**Reading.** (1) Four of five other maps land within one tolerance box of (1.06–1.08, ε 9–10,
w0/w1 0.7) on this window, whatever the device: the fit has no power to say "same device". (2)
Oh Fig. 1f is the outlier, but not because it is cold: Oh A at 0.25 K agrees with Wong A. Its
distinguishing features are acquisition (a high-resolution map aimed at the superconducting gap)
and calibration (Wong's 2020 calibration carried to a 2021 cooldown with only ±0.5 V of offset
freedom), so the outlier is most likely a measurement-condition effect. (3) The corner the fits
crowd into (ε at the top edge, w0/w1 at the bottom) is the one entry 33 showed absorbs missing
physics, and the audit found the strained QMC spectrum beating the unstrained one on every map it
checked (entry 38 context; not yet a logged test): consistent with the grid imitating strain.

**Failure modes.** (1) Post-hoc knowledge: the audit had already reported this comparison
(entry 39), so the rule was fixed knowing roughly what to expect. (2) Wong low_res has only 27
columns in the window. (3) The Oh Fig. 1f offset is constrained to ±0.5 V around a 2020
calibration; a drift beyond that would bias its fit.

## 2026-12-16 — 41. Real-sample CSV (`results/real_samples_a.csv`) with a common-window refit; most samples collapse to one corner at ±40 mV

**Decided.** Commit the per-sample results as a machine-readable CSV, the challenge's "best match
for each real sample", with the best match on each panel's full bias window *and* on the common
|V_b| ≤ 40 mV window (entry 38: ε depends on the window), plus conditions, calibration, edge
flags and the misfit notes. The authors' angle is a check column, never an input. Extension of
`a_sample_table.py` after its pre-registration (entry 30): output columns and the ±40 mV refit
were added; the entry-30 rules and the markdown table are unchanged (rows identical to entry 31).
C's code read-only (d6e6046). Fitted parameters only; no measured data is redistributed.

**Command.** `PYTHONPATH=$HOME/ch-c-inference/src python scripts/a_sample_table.py` (writes
`runs/sample_table.md` and `results/real_samples_a.csv`); row-by-row diff of the markdown table
against entry 31.

**Metrics.** 17 rows (14 maps + 3 tip-gating-removed variants; oh fig1d no fit). Best match, full
window → ±40 mV (θ / ε / w0w1, r*):

| sample | full window | ±40 mV |
|---|---|---|
| wong fig1c_low_res | 1.06 / 4 / 0.7, 0.200 | 1.08 / 10 / 0.7, 0.432 |
| wong fig1c_high_res | 1.00 / 4 / 0.8, 0.286 | 1.06 / 9 / 0.7, 0.429 |
| wong fig3a | 1.06 / 9 / 0.7, 0.502 | 1.08 / 10 / 0.7, 0.551 |
| wong fig3b (9 T) | 1.02 / 9 / 0.7, 0.432 | 1.06 / 9 / 0.7, 0.527 |
| oh fig1c, oh Fig. 1f | (already ±40 mV) | 1.08 / 8 / 0.7, 0.324; 1.02 / 5 / 0.8, 0.409 |
| choi fig4a | 1.06 / 9 / 0.7, 0.452 | 1.08 / 10 / 0.7, 0.429 |
| choi fig4f / g / h / i (2 / 7 / 9.5 / 20 K) | r* 0.285 / 0.452 / 0.513 / 0.537 | r* **0.356 / 0.415 / 0.473 / 0.513** |
| wong ext4b (authors 1.21°) | 1.02 / 5 / 0.8, 0.287 | 1.06 / 9 / 0.7, 0.373 |
| wong ext4a (authors 0.85°, not blind) | 1.00 / 4 / 0.7, 0.086 | same (map within ±40 mV) |

**Reading.** (1) On the common window, 12 of the 15 fitted rows land in θ 1.06–1.08, ε 9–10,
w0/w1 0.7 — including the 1.21° map — so the per-sample best match mostly reports where the grid's
corner sits, not where the sample sits; the CSV's value is in the flags and the comparisons, not
in the point estimates. (2) *Post-hoc (not a verdict):* entry 29's temperature ordering survives
the window change (2 < 7 < 9.5 < 20 K at ±40 mV). (3) The outliers from the corner are the
sub-kelvin same-device map (Oh Fig. 1f), Oh A's ε 8 and the not-blind 0.85° row.

**Failure modes.** (1) Point estimates carry entry 33's caveat (interior θ for off-grid truths,
overconfident posteriors); no σ is given for real samples. (2) r* is not comparable across rows.
(3) The ±40 mV refit was added after entry 30 and was not pre-registered.

## 2026-12-16 — 42. Off-grid θ = 1.12° (ε = 8, w0/w1 = 0.8): parameter check against an independent table copy, and pre-registration of the cross-machine reproduction

**Decided.** Agreed with D (option b of the 3 + 3 split): D runs all six off-grid sweeps
(θ 1.12 / 1.14 / 1.16 × ε 6 / 8); A re-runs `th1.12_xi10_eps8` (the bracket for Oh's 1.13° device) on a
different machine as an independent reproduction, from D's parameter file. Before running, A checks
every number in D's file against A's own copy of Călugăru et al. (arXiv:2303.03429, full paper PDF,
md5 ce9319064eba60ff406e22f4e93ccb2a, text from `pdftotext`), not D's e-print extraction.

**Command.** Parameter file pasted by D, saved as `runs/grid/params/th1.12_xi10_eps8.json` in the
tbg-ipt checkout (ea4a28b), md5 df657085995174e2b4f7b1e6b45b1432. Checked by eye against Tables S46 /
S47 (the S47 caption refers to S46, whose caption reads θ = 1.12°); derived Coulomb terms recomputed
with the formulas in D's `scripts/build_offgrid_params.py` (bf4388d), which reproduce the shipped
θ = 1.10, ε = 8 value V = 39.780532225089516 exactly. Run: `scripts/grid_list.sh LIST 4 a`
(organisers' script unchanged: lmf, 11.6 K, ν 0..4 step 0.1, ±300 meV, `--maxit 200`, then `src/fill.py`;
4 threads), then `scripts/export_hf.py:export_grid` into a fresh directory.

**Metrics.** Parameter check: all 13 single-particle values (w0/w1 = 0.80 row) and all 6 interaction
values (w0/w1 = 0.8, ξ = 10 nm, × 6/8) agree with the table to the printed digits; k_θ, a_M, Ω0,
V0/Ω0, λ_A and WAV agree to every printed digit. Machine check (before this entry, same settings):
5 fillings of the shipped θ = 1.10 / ε = 8 / 0.8 cascade (ν 0.8–1.2, all converged) reproduce the
shipped A_f to max|ΔA_f| / max|A_f| = 0.04–0.74 %, correlation ≥ 0.99998. Reproduction: not measured
yet.

**Pre-registered (before either 1.12° result exists).** Compare A's and D's packed
`th1.12_xi10_eps8.npz` on the fillings converged in both:
- PASS if, at every common ν, max|ΔA_f| / max|A_f| ≤ 1 % (the same-machine-vs-shipped check above
  reached 0.74 %) and the two converged-point sets differ by ≤ 1 point;
- PARTIAL if ≤ 1 % at ≥ 90 % of common ν, or if the sets differ by more than 1 point;
- FAIL otherwise. In that case the off-grid cascades are not used for any Task 3 claim until the
  difference is explained.
Secondary, reported but not part of the verdict: each run's best-match change on Oh fig1c when the
cascade is added through C's `extra_cascades` hook.

**Failure modes.** (1) The parameter check is by eye against a `pdftotext` copy; a misread column
would hit both extractions only if the PDF itself is ambiguous. (2) Only one of the six off-grid
cascades is reproduced. (3) The solver uses threads; bit-for-bit equality is not expected, hence
the tolerance.

## 2026-12-16 — 43. Cross-machine reproduction of `th1.12_xi10_eps8`: PARTIAL (38/40 within 0.1 %); the two outliers are not reproducible on one machine either

**Decided.** Score the entry-42 pre-registration with D's diff of the two packed cascades, and test
D's reading of the two outliers (bistable branches) by re-running one of them on A's machine.

**Command.** A's run: `scripts/grid_list.sh LIST 4 a` (tbg-ipt ea4a28b, unchanged), 9 min 36 s,
40/41 converged (ν = 4.0 not converged, as in the shipped cascades, which end at 3.9), packed by
`export_hf.py:export_grid` → md5 88e62b13f5ccbe0f8e97b7ef614fd1dc. Comparison: D's diff of A's and
D's packed files (D's machine; A has not re-run the diff). Re-run: `src/sweep.py --start 1.7
--stop 1.7 --step 0.1 --T 11.6 --maxit 200 --seed <A's nu_+1.60.npz>`, IPT_TERMS=lmf, same
parameter file, once with IPT_NPROC=4 and once with 8; A_f = −Im Σ_f Gloc / π as in `export_hf.py`.

**Metrics.** D's diff: params_json identical; same 40 ν points (max |Δν| = 1.1e-4); 38/40 agree to
≤ 0.10 % (A_f) and ≤ 0.08 % (A_c) of peak; ν = 1.70 differs by 70.7 % of peak, ν = 3.90 also above
1 %. **Verdict (entry-42 rules): PARTIAL**: ≤ 1 % at 95 % of common ν (≥ 90 %), 0 points of
difference in the converged sets, but not ≤ 1 % at every ν. Same-machine re-runs of ν = 1.70 from
the same seed, both converged on the first attempt: max|ΔA_f| / max|A_f| against A's original
point (which converged only on its second attempt) = 84.5 % (4 threads) and 11.2 % (8 threads).

**Reading.** *Post hoc, not part of the verdict:* the ν = 1.70 solution is not reproducible on one
machine from one seed, so the cross-machine outlier measures the solver's multistability at that
filling, not a machine dependence. That supports D's bistable-branch reading. Away from those
points the off-grid cascade reproduces to 0.1 %. ν = 3.90 was not re-run.

**Failure modes.** (1) The 38/40 figure is D's measurement; A has not re-run it (A does not hold
D's file). (2) Matching on a cascade that contains a multistable filling can depend on which branch
the run landed on; any Task 3 claim that rests on ν ≈ 1.7 at θ = 1.12° should be checked against
both runs. (3) Only ν = 1.70 was re-run, twice.

## 2026-12-16 — 44. Pre-registration: same-device test by pinned-window spacing (Wong fig1c vs Oh Fig. 1f), extraction by B

**Decided.** Re-open the "two measurements of one device" question (entries 26–27: INCONCLUSIVE, no
zero-bias dips in Oh Fig. 1f) with a different marker: pinned windows, which B found far more
stable on real maps than finite-bias resets (B-14 to B-17). Window edges do not sit at an
independently known filling, so the test is relative: the same device on the same gate should put
the same windows the same number of volts apart in both maps. Window **centres**, not edges, are
used: real windows are wider than theory (B-17), and width may change between 6 K and 0.2 K. A
centre does not move when a window widens symmetrically about it; an edge does. Fixed here before any window is extracted from either map. Only the maps' axes have been read
(below). B extracts; A scores.

**Command.** Extraction (B), code frozen at main 1124035 (`src/ch_team/features.py` md5
264faa8be596899cee5bea1d68c763f8):
1. Load. Wong 2020 Device A via `cascade_hunters.load_experiment("wong2020", panel)`; Oh 2021
   Fig. 1f via `scripts/real_oh_device_b.py:load` (file from `scripts/fetch_external.py`, md5
   8c3ea5b80f0904d5290dfdad37fe1a39; the incomplete −36.6 V column is dropped, as in entry 27).
2. Filling axis for both maps: Wong Device A's data-derived calibration (entry 18: V_cnp = 1.36 V,
   9.400 V/ν), ν = (V_g − 1.36)/9.400. It only sets B's `numax` crop and is undone in step 4, so
   the statistic is in volts. Using the same map for both keeps the crop identical in volts:
   |ν| ≤ 3.8 ↔ V_g ≥ −34.36 V.
3. `prepare_real(didv, bias, nu)` and `find_pinned_windows(didv, bias, nu)`, all defaults (emax
   40 mV, numax 3.8, smooth 6 mV; tol 5 mV, min_cols 2, min_jump 15 mV; B-6, B-11). No setting
   is changed per map, no window removed by hand.
4. Report every window as centre_V = 1.36 + 9.400 · center_nu, with start/end and n_cols.
Panels: **primary Wong fig1c_high_res** (V_g −40.0..2.6 V, step 0.15 V, covers Fig. 1f's range);
secondary Wong fig1c_low_res (step 1.0 V, reported, not a verdict). Oh Fig. 1f: V_g −36.4..−10.0 V,
step 0.2 V.

**Metrics.** **not measured** yet. Rule, fixed here:
- *Candidates.* Oh windows: all of them. Wong windows: centre within Oh's span ± 3 V (allows a
  cooldown offset drift of ~0.3 ν, 2020 vs 2021), after the crop, i.e. [−34.36, −7.0] V.
  n = min(#Oh, #Wong candidates). Alignments: every pairing of a contiguous run of n Oh windows
  with a contiguous run of n Wong windows, both in gate order.
- *Fit per alignment.* Least squares centre_Oh = s · centre_Wong + c. Keep alignments with
  0.70 ≤ s ≤ 1.30 and |c − (1 − s) · m| ≤ 3 V, where m is the mean matched Wong centre (that is,
  the offset at the matched windows is within the drift allowance).
- *Uncertainty.* σ_s = √(0.05² + 2 (Δ_Oh² + Δ_W²) / S_W²): 5 % spot-to-spot lever-arm spread
  from twist disorder (entry 26), plus one gate step per centre (Δ_Oh = 0.2 V, Δ_W = 0.15 V for
  high_res), over S_W, the span of the matched Wong centres.
- *Verdicts.* INCONCLUSIVE if n < 2, if no alignment survives, or if surviving alignments give s
  values more than 2σ_s apart. Otherwise (one alignment, or several within 2σ_s; the one with
  the smallest |c − (1 − s) m| is reported): **PASS** if |s − 1| ≤ 2σ_s, **FAIL** otherwise.
- *Reported, not a verdict.* s on low_res; the implied Fig. 1f lever arm s · 9.400 V/ν; the
  offset at the matched windows; window widths in both maps (B-17's widening at 0.2 K).

**Reading.** A PASS says the two papers' maps of one device keep the same gate-to-filling
response at the pinned windows. A FAIL with one clean alignment says they do not: spot-to-spot
angle beyond 5 %, or a changed gate stack. An INCONCLUSIVE is not a pass. If it comes back
INCONCLUSIVE, the table entry reads "inconclusive: no reliable second marker" (B's proposal).

**Failure modes.** (1) Fig. 1f spans only ~2.6 ν after the crop, so n is at most 2–3; with n = 2,
s is fixed exactly by the alignment and only the alignment rules guard against a wrong pairing.
(2) At 0.2 K the superconducting gap (ν −2 to −3) sits near E = 0 and could be read as a pinned
band; it is not removed (no hand edits). Its effect shows up as an extra or shifted Oh window.
(3) A window that widens asymmetrically moves its centre. (4) Tip gating shears features with
bias. The centres come from bands within ±5 mV of E = 0, where the shear is smallest, but it is
not removed. (5) The detector's settings were chosen on theory renders (B-6), not on these maps;
that keeps them blind to this test but not necessarily right for 0.2 K data.

## 2026-12-16 — 45. A's real-data results reproduce on main's C matcher; scripts switched to `infer_diagnostics()`

**Decided.** C's matcher has been on `main` since 1124035 (247 changed lines in `inference.py`
since the d6e6046 our entries 28–41 pinned). Check that A's logged numbers survive, and move A's
scripts off C's private methods (`_compute_marginal_terms`, `_prediction_from_terms`) to C's
public `infer_diagnostics()` / `NoFitError`. Two stages, so a change in C's matcher and a change
from the switch cannot hide each other. Criterion, fixed before the re-runs: same best match
(θ, ε, w0/w1) and same r* to the printed digits as the logged entries; the CSV byte-identical.
A's own edge flags (entry 30 rules) are kept; C's `diag["at_bound"]` is not substituted for them.

**Command.** Stage 1: scripts unchanged, `PYTHONPATH=src` on main 1124035 (no worktree):
`a_sample_table.py`, `real_choi_temperature.py --work ~/ch-data-scout/choi2021/extracted`,
`real_matched_window.py`, `a_offgrid_synth.py`. Stage 2: the same four after the switch
(`M.infer_diagnostics(...)` → (Prediction, AxisFit, diag), r* = `diag["r_star"]`, a
`NoFitError` returns the "no fit" row as before). Outputs diffed with download-progress and
timing text stripped; `git diff results/` for the CSV.

**Metrics.** Stage 1 vs the log: `results/real_samples_a.csv` byte-identical to the committed file
(entry 41); Choi r* 0.2847 / 0.4518 / 0.5131 / 0.5367 with the same best matches, verdict SUPPORTS
(entry 29); all six matched-window fits and r* identical (0.628 / 0.599 / 0.409 / 0.555 / 0.650 /
0.630), verdict CONDITIONS DOMINATE (entry 40); the off-grid test identical in every arm (edge
fractions 0.625 / 0.062 / 0.729 / 1.000 / 0.562 / 0.833, all AUCs), verdicts unchanged (entry
33). Stage 2 vs stage 1: all four outputs identical.

**Reading.** C's changes since d6e6046 (extra cascades, pixel masks, diagnostics) leave the default
matcher's real-data answers unchanged, and the switch is a pure refactor. `docs/REPRODUCE_A.md` now
runs entries 28–33 and 39–41 from main without a worktree; entries 17 and 19 stay pinned to d6e6046,
because they record the A-vs-C comparison at that time.

**Failure modes.** (1) "Identical" is at printed precision, not bit-level, except the CSV. (2)
Entries 17 and 19 were not re-run on main.

## 2026-12-16 — 46. Same-device test by pinned-window spacing: INCONCLUSIVE (one matchable window); the detector also disagrees between two scans of one cooldown

**Decided.** Score B's extraction with the entry-44 rule exactly as written, and do not re-run with
other settings: that would be a second, post-hoc test. With entries 27 (zero-bias dips),
40 (matched-window fits) and this one, the "two measurements of one device" question has had
three pre-registered tries on the lever arm and fit, and none was able to answer it. The Task 3 table reads
"inconclusive: no reliable second marker" (B's wording).

**Command.** B's extraction (B-27), `scripts/b_window_centres.py` at b/features 1256df3
(`features.py` md5 264faa8be596899cee5bea1d68c763f8, identical to the frozen version; Fig. 1f md5
8c3ea5b80f0904d5290dfdad37fe1a39; B's selftest passes), all maps on V_cnp 1.36 V, 9.400 V/ν:
`--wong fig1c_high_res`, `--wong fig1c_low_res`, `--fig1f <path>`, each with `--v-cnp 1.36
--dv-per-nu 9.400`. The only change from df55b27 is that the axis flags also apply to `--wong`,
as entry 44 requires. Scoring by A from B's printed output.

**Metrics.** Windows, centre (edges, columns):
- Wong fig1c_high_res: −14.350 V (−17.050..−11.650, 37); −6.550 V (−9.100..−4.000, 35).
- Wong fig1c_low_res: −26.5 V (−31..−22, 10); −10.5 V (−17..−4, 14); +12.0 V (3); +24.0 V (5).
- Oh Fig. 1f: −15.800 V (−21.600..−10.000, 59 columns). The upper edge is the map's last column.
Candidates: Oh 1; Wong high_res within [−34.36, −7.0] V: 1 (−14.35 V; −6.55 V is outside).
n = min(1, 1) = 1 < 2 → **INCONCLUSIVE**. Secondary (low_res): 2 candidates, n = 1, no s.
Reported, not a verdict: Oh centre − Wong high_res centre = −1.45 V; widths 1.23 ν (Oh, cut
off) vs 0.57 ν (Wong high_res).

**Reading.** *Post hoc, none of it a verdict:*
(1) The one Oh window is cut off by the end of the scan at −10.0 V, so its centre is not a true
centre: the window extends to at least −10.0 V, and its centre to at least −15.8 V.
(2) At 0.2 K the window starts at −21.6 V, 4.5 V (~0.5 ν) below where Wong's 6 K window starts
(−17.05 V). On Wong's calibration, −21.6 to −17.4 V is ν −2.44 to −2.0, inside the ν −2 to −3
range where Oh place the superconducting gap. That is entry 44's failure mode (2): the gap at
E ≈ 0 read as a pinned band.
(3) The detector disagrees with itself between two scans of the same cooldown. Low_res
(1 V steps) reports one window over −17..−4 V that spans both high_res windows, merging them
across a 2.5 V gap. It also finds a window at −26.5 V (ν −2.96) that high_res, which covers that
range at 0.15 V steps, does not. Window centres therefore depend on gate resolution even at one
temperature, before the 6 K vs 0.2 K question arises.

**Failure modes.** (1) Entry 44 did not say what to do with a window cut off by the map edge;
the verdict does not depend on it (n = 1 either way). (2) The post-hoc points rest on one Oh
window and two Wong scans.

## 2026-12-16 — 47. Pre-registration: stress test beyond the organisers' hard level (Task 2 breaking point, σ honesty, and whether nuisances alone reach real-data r*)

**Decided.** The submission scores 1.000 on dev and on every fresh synthetic set so far, all drawn
at the organisers' levels (easy ×0.5, medium ×1, hard ×2 nominal distortion). That shows the
pipeline handles the organisers' distortions, not where it fails. Push every family of each profile past
hard and measure three things. Fixed here before any stress map is generated; only the generator's
parameter tables (`cascade_hunters.forward`: LEVELS, PROFILES, FAMILIES, `params_for`) have been read.

**Command.** `PYTHONPATH=src python scripts/a_stress_synth.py --per-cell 20 --seed 9601` on main
74e9695 + this branch. Seed 9601 is not used by any earlier entry. Levels ×2 (= hard, control), ×3,
×4, ×6 nominal; profiles miscalibrated, mixed, noisy-tip, warm-broad; 20 maps per cell (320 total),
cascades uniform over all 86; grid wong2020-low, max_nu_gap 0.151, jitter 0.7–1.3 (as
`ch_team.simulate.draw`). Matcher: C's `CascadeMatcher()` defaults, i.e. the submission pipeline,
via `infer_diagnostics()`; a `NoFitError` counts as a miss. Scoring as the organisers' scorer:
exact, near (|Δθ| ≤ 0.02°, |Δε| ≤ 1, same w0/w1), cover2s (all three within 2σ).

**Metrics.** **not measured** yet. Rules, fixed here:
- *Q1, breaking point (descriptive).* Per profile, the lowest level with near-hit < 0.90, or
  "none up to ×6". Control: at ×2, near-hit ≥ 0.95 in every profile is expected from the earlier
  sets; if not, the run is flagged before anything else is read.
- *Q2, σ honesty.* **HONEST** if cover2s ≥ 0.90 in every (level, profile) cell; otherwise
  **OVERCONFIDENT** in the listed cells. Not part of the score, but the page asks for uncertainties.
- *Q3, can the organisers' nuisances alone explain real-data r*?* Real fits give r* 0.086–0.65
  (entries 40, 41, 45). **RULED OUT** if the median r* stays above 0.65 in every cell up to ×6
  (three times hard). Then the real maps' low r* is not just these distortions at higher strength,
  which supports the theory-mismatch reading. **NOT RULED OUT** otherwise, with the cells listed.

**Failure modes.** (1) r* is not strictly comparable between synthetic and real maps: different
grids, windows and calibration freedom (entry 41 failure mode 2). Q3 is evidence, not proof.
(2) Scaling all families of a profile together can push a calibration family outside the
matcher's search window (for example a lever-arm error of 0.03 × 6 = 18 %), which breaks the
pipeline by design. Such a break is reported as found, not excused. (3) 20 maps per cell gives
coarse rates (one miss = 0.05). (4) Distortions outside the organisers' families (for example
strain or ordering) are not tested; that is the point of Q3.

## 2026-12-16 — 48. Stress test: robust to twice the hard level, breaks at three times; σ overconfident past hard; nuisances alone NOT RULED OUT as the cause of low real-data r*

**Decided.** Record the entry-47 verdicts as computed. Q3 changes what Task 3 may claim: the low r*
of real maps can no longer be presented, on its own, as a measure of theory mismatch.

**Command.** `PYTHONPATH=src python scripts/a_stress_synth.py --per-cell 20 --seed 9601` (87 s,
320 maps). Post-hoc check: all 320 maps regenerated and scanned for non-finite gate or dI/dV
values (the generator printed a `sqrt` RuntimeWarning): none.

**Metrics.** near-hit / cover2s / median r* (min r*), 20 maps per cell:

| level | miscalibrated | mixed | noisy-tip | warm-broad |
|---|---|---|---|---|
| ×2 (hard, control) | 1.00 / 1.00 / 0.969 (0.944) | 1.00 / 1.00 / 0.985 (0.980) | 1.00 / 1.00 / 0.966 (0.934) | 1.00 / 1.00 / 0.993 (0.986) |
| ×3 | 1.00 / 1.00 / 0.970 (0.950) | 1.00 / 1.00 / 0.964 (0.926) | 1.00 / 1.00 / 0.951 (0.931) | 1.00 / 1.00 / 0.975 (0.940) |
| ×4 | 1.00 / **0.85** / 0.935 (0.860) | 0.95 / 0.90 / 0.908 (0.658) | 1.00 / 1.00 / 0.955 (0.928) | 1.00 / 0.95 / 0.927 (0.906) |
| ×6 | **0.70** / 0.40 / 0.630 (0.470) | **0.40** / 0.35 / 0.634 (0.344) | 1.00 / 1.00 / 0.949 (0.886) | **0.70** / 0.75 / 0.826 (0.745) |

Exact-hit rates: 0.95–1.00 at ×2 and ×3; 0.70–1.00 at ×4; 0.10–1.00 at ×6.
**Verdicts (entry-47 rules).** Control passes (near-hit 1.00 in every profile at ×2).
**Q1:** breaking point ×6 for miscalibrated, mixed and warm-broad; none up to ×6 for noisy-tip.
**Q2: OVERCONFIDENT** in ×4 miscalibrated, ×6 miscalibrated, ×6 mixed, ×6 warm-broad (HONEST in
every cell at the organisers' levels and at ×3). **Q3: NOT RULED OUT**: at ×6, miscalibrated
(median r* 0.630) and mixed (0.634) fall below 0.65, and their lowest maps (0.470, 0.344) sit
inside the real range.

**Reading.** (1) The submission pipeline keeps near-hit ≥ 0.95 up to twice the organisers' hard
level in every profile. On the scored metric it has margin, not just a perfect score at the
levels it was built for. (2) Its σ is honest at the organisers' levels but too tight once the
distortion exceeds them. At ×4 miscalibrated it is right on every map yet covers only 85 %, which
is consistent with the σ floors binding (θσ = 0.005 on 74/240 test items). (3) *Q3 consequence:*
calibration-type distortions at three times hard bring synthetic r* down to the real range, so
"real r* 0.09–0.65 vs synthetic ~0.97" does not by itself show a theory mismatch. Task 3 claims
must rest on the structured evidence instead: the energy-resolved strain test (C), the temperature
ordering (entries 29, 38) and the fit-corner pile-up (entry 41). *Post hoc, not a verdict:* the
real fits ran with data-derived lever arms and a ±1 % search (entry 41), which limits one of the
families driving the ×6 drop (lever-arm error up to 0.03 × 6 × 1.3 ≈ 23 %). Gate nonlinearity, tip
gating and bias offset are not limited that way. Whether heavy synthetic miscalibration also drives
fits into the real-data corner (ε 9–10, w0/w1 0.7) is untested. That would be the direct test of
"corner = missing physics" against "corner = calibration".

**Failure modes.** (1) 20 maps per cell: one miss = 0.05. (2) r* comparability between synthetic and
real maps (entry 47, failure mode 1). (3) Each profile scales all its families together, so the
×6 drops are not attributed to a single family.

## 2026-12-16 — 49. Pre-registration: does heavy calibration-type distortion push synthetic fits into the real-data corner?

**Decided.** Entry 48 left two readings of the real-data fit corner (12 of 15 fits at θ 1.06–1.08,
ε 9–10, w0/w1 0.7 on |V_b| ≤ 40 mV, entry 41) both open. Either the corner is the model
compensating for missing physics, or it is what heavy calibration error does to any fit (the ×6
miscalibrated and mixed profiles reach real-data r*). Test the second directly: generate maps where
the truth is known and the distortion is calibration-type and heavy, and see where the wrong fits
go. Fixed here before any of these maps is generated or fitted.

**Command.** `PYTHONPATH=src python scripts/a_corner_synth.py --per-cell 40 --seed 9701` (seed
unused before). Profiles miscalibrated and mixed; levels ×4 and ×6 nominal; 40 maps per cell
(160); cascades uniform over all 86; grid wong2020-low, max_nu_gap 0.151, jitter 0.7–1.3. Each map
fitted twice with the submission pipeline's matcher (C's `CascadeMatcher()` defaults,
`infer_diagnostics`): cropped to |V_b| ≤ 40 mV (**primary**, the window the real corner appears
on) and on the full window (secondary). Maps whose true cascade is itself in the corner are
excluded.

**Metrics.** **not measured** yet. Corner = predicted θ ∈ [1.06, 1.08], ε ∈ [9, 10],
w0/w1 = 0.7 (entry 41's definition). Only 2 of 86 cascades lie in it, so misses landing at random
would hit it a few percent of the time. Primary statistic: among the **misses** (not near-hit) at
×6, both profiles pooled, on the 40 mV crop, the fraction that land in the corner. Correct fits
sit near their own truth, so the overall rate would understate any pull.
- **INCONCLUSIVE** if there are fewer than 10 such misses.
- **CORNER REPRODUCED** if the fraction is ≥ 0.50. Heavy calibration error alone produces the
  corner, so it cannot be presented as a signature of missing physics.
- **CORNER NOT REPRODUCED** if the fraction is ≤ 0.15. Calibration error at the strength that
  matches real r* does not produce the corner, so the corner is a real-data signature beyond the
  organisers' distortions (physics or other unmodelled effects).
- **AMBIGUOUS** in between.
Reported, not verdicts: the same fraction at ×4 and on the full window; the corner rate over all
fits; the mean ε and w0/w1 shift of the misses (a pull toward high ε / low w0/w1 that falls short
of the corner is reported as a direction).

**Failure modes.** (1) Real fits used data-derived lever arms with a ±1 % search; synthetic fits use
the matcher's default synthetic search, so the calibration freedom differs. (2) Synthetic truths
are uniform over the grid, while real samples sit near θ ≈ 1.07–1.21. A pull toward the
*nearest* edge would look different here. (3) The test covers only the organisers' distortion
families. A NOT REPRODUCED verdict says "not these distortions", not "therefore strain".

## 2026-12-16 — 50. Corner test: CORNER NOT REPRODUCED; heavy calibration error does not push synthetic fits into the real-data corner

**Decided.** Record the entry-49 verdict as computed. The fit corner (entry 41) survives as a
real-data signature: calibration-type distortion at the strength that matches real-data r*
(entry 48) does not produce it. Task 3 may present the corner as something the organisers'
distortions do not explain. It does not show what does (entry 49, failure mode 3).

**Command.** `PYTHONPATH=src python scripts/a_corner_synth.py --per-cell 40 --seed 9701` (6 min,
160 maps; 4 with the true cascade in the corner excluded).

**Metrics.** Primary (|V_b| ≤ 40 mV): near-hit / misses / misses in the corner / all fits in the corner /
mean Δε and Δw0w1 of the misses:
- ×4 miscalibrated: 0.92 / 3 / 0 (0.00) / 0.00 / +0.00, −0.000
- ×4 mixed: 0.97 / 1 / 0 (0.00) / 0.03 / +0.00, −0.100
- ×6 miscalibrated: 0.55 / 18 / 0 (0.00) / 0.00 / +0.06, +0.011
- ×6 mixed: 0.30 / 26 / 3 (0.12) / 0.08 / +0.38, −0.004
**Primary statistic: 3/44 = 0.07 → CORNER NOT REPRODUCED** (≤ 0.15). Secondary (full window, ×6
pooled misses): 1/34 = 0.03. Real data, for comparison: 12/15 = 0.80 (entry 41).

**Reading.** (1) Under heavy calibration-type distortion the pipeline misses often (near-hit 0.30–0.62
at ×6), but its misses do not collect at high ε / low w0/w1. The mean ε and w0/w1 shifts of the
misses are small (|Δε| ≤ 0.38, |Δw0w1| ≤ 0.10), so the errors are not a pull toward the corner.
(2) With entry 48: heavy calibration error can reproduce the real maps' *low r** but not their
*corner*. Low r* alone is not evidence of missing physics. The corner, at 0.80 in real data
against 0.07 here, is evidence that the real maps differ from the theory in a structured way the
organisers' distortions do not capture. That is consistent with, not proof of, the strain
reading (C, `log_c_physics` Entry 7). *Post hoc:* the misses were not broken down by θ error.

**Failure modes.** As entry 49: (1) calibration freedom differs between real and synthetic fits;
(2) synthetic truths are uniform over the grid, not near θ 1.07–1.21; (3) only the organisers'
distortion families were tested.

## 2026-12-17 — 51. Pre-registration: strain or solver? Which QMC reference, fitted with the IPT library, lands in the real-data corner

**Decided.** Entry 50 showed that the real-data fit corner (12/15 at θ 1.06–1.08, ε 9–10,
w0/w1 0.7, |V_b| ≤ 40 mV) is not produced by the organisers' instrument distortions. The team's
evidence on its cause is mixed. C's strain test favours a strained reference at low energy. D's
`strain_control()` finds strain *narrows* pinned windows while real windows are *wider* (B-28). The
fig3a "beats the whole library" comparison is not like-for-like (B-28). And the strained reference
also includes lattice relaxation. So "strain is the likely cause" is not established; the
presentation text is corrected to "cause open". Test it directly: the organisers supply two
accurate CT-QMC reference cascades at the same settings, unstrained (cascade_plot_2) and
0.15 % strained + relaxed (cascade_plot_3). Render both through the organisers' forward model, fit
them with the IPT library exactly as the real data, and see which lands in the corner. Fixed here
before either source is rendered or fitted.

**Command.** `PYTHONPATH=src python scripts/a_strain_corner.py --per-cell 15 --seed 9851` (seed
unused before). Sources loaded as C's `scripts/c_qmc_strain_j1.py:load_qmc_cascade` (A_total as the
f channel, A_c = 0), truth θ 1.05, ε 6, w0/w1 0.8, ν −4..4. Organisers' levels ×1 (medium) and ×2
(hard), all four profiles, 15 maps per cell (120 per source, 240 total). The **same instrument draws
for both sources** (same seeds per cell), so only the physics differs. Grid wong2020-low,
max_nu_gap 0.151, jitter 0.7–1.3. Matcher: C's `CascadeMatcher()` defaults (the 86-cascade IPT
library, the submission pipeline). Fitted on |V_b| ≤ 40 mV (**primary**) and the full window
(secondary).

**Metrics.** **not measured** yet. Corner as entry 41. The truth (ε 6, w0/w1 0.8) is far from the
corner, so every fit counts. Primary statistic: corner fraction per source on the 40 mV crop.
- **STRAIN/RELAXATION REPRODUCES THE CORNER** if strained ≥ 0.50 and unstrained ≤ 0.15.
- **SOLVER DIFFERENCE** if both ≥ 0.50. The IPT library misfits accurate QMC physics into the
  corner with or without strain, so the corner reflects IPT's approximation, not strain.
- **NEITHER** if both ≤ 0.15. Neither reference reproduces the corner and its cause stays open
  (for example ordering below ~10 K, entries 29 and 38, or effects outside both references).
- **AMBIGUOUS** otherwise (including unstrained ≥ 0.50 with strained low).
Reported, not verdicts: per-cell corner counts, the most common fits and median r* per source, and
the full-window fractions. Real data for comparison: 12/15 = 0.80.

**Failure modes.** (1) One strained calculation (0.15 %, relaxed) at one θ and ε: a NEITHER does not
exclude other strain values, and strain and relaxation cannot be separated. (2) QMC spectra come
from analytic continuation and carry its artefacts. (3) A_c = 0 for QMC (C's convention), so the
forward model's "c weight at tip" family only rescales. (4) The truth θ = 1.05 lies between grid
points 1.04 and 1.06, so θ alone may land on 1.06; the corner also needs ε 9–10 and w0/w1 0.7,
far from the truth.

## 2026-12-17 — 52. Strain or solver: NEITHER reproduces the corner as defined, but the two halves of its pattern split between solver and strain (post hoc)

**Decided.** Record the entry-51 verdict as computed: **NEITHER**. Neither QMC reference, fitted with
the IPT library, lands in the corner as entry 41 defined it, so the corner's cause is not established
and the presentation keeps "cause open". The pattern of the misfits is striking. It is recorded
below as post hoc and hypothesis-generating. It is not a validation, because the definition that
would make it one was chosen after seeing the data.

**Command.** `PYTHONPATH=src python scripts/a_strain_corner.py --per-cell 15 --seed 9851` (10 min,
240 maps, no `NoFitError`). Post-hoc count on `results/real_samples_a.csv`: real ±40 mV fits with
ε 9–10 and w0/w1 0.7, ignoring θ.

**Metrics.** Truth for both sources: θ 1.05, ε 6, w0/w1 0.8.

| source | corner (40 mV) | most common fit (40 mV) | median r* (40 mV) | corner (full) | most common fit (full) |
|---|---|---|---|---|---|
| unstrained QMC | **0/120** | 1.02 / 9 / 0.9 (111×); 1.02 / 7 / 0.9 (8×) | 0.829 | 0/120 | 1.02 / 9 / 0.9 (115×) |
| strained + relaxed QMC | **0/120** | **1.02 / 10 / 0.7 (118×)**; 1.02 / 7 / 0.9 (2×) | 0.719 | 0/120 | 1.02 / 10 / 0.7 (116×) |

0 in the corner in every one of the 8 cells for both sources. **Verdict (entry-51 rules): NEITHER**
(both ≤ 0.15). Real data: 12/15 (entry 41). In the CSV (16 rows with variants), 13 rows have ε 9–10
and w0/w1 0.7, and all 13 also have θ 1.06–1.08.

**Reading.** *Post hoc, not a verdict:*
(1) **ε.** The IPT library fits *both* accurate references at ε 9–10 (truth 6). Fitting QMC physics
with IPT raises ε regardless of strain, which matches the high-ε half of the real corner. This
points at the solver difference (IPT vs QMC, D's `qmc_bias()`).
(2) **w0/w1.** Only the strained + relaxed reference drives w0/w1 to 0.7 (118/120 vs 0/120 for
unstrained), which matches the low-w0/w1 half of the real corner.
(3) **θ.** Both sources fit at θ 1.02 (truth 1.05), not 1.06–1.08. The corner's θ range most likely
reflects the real samples' own angles (~1.06–1.13°) rather than a pull. Entry 41 defined the
corner with θ included, and a test with truth at 1.05 could not reach it. In hindsight that was a
design flaw: the definition should have been θ-free.
(4) Taken together: IPT's approximation lifts ε, strain + relaxation lowers w0/w1, and the two
together give the real corner's (ε 9–10, w0/w1 0.7). Under the θ-free definition the strained
reference would score 118/120 and the unstrained 0/120. That definition was chosen after seeing
these numbers, so it is a lead for a future pre-registered test on independent data, not a result.
It also conflicts in part with D's `strain_control()`: strain narrows pinned windows, while real
windows are wider (B-28).

**Failure modes.** As entry 51: (1) one strained calculation, with strain and relaxation
confounded; (2) analytic-continuation artefacts; (3) A_c = 0; (4) truth θ fixed at 1.05.
(5) Synthetic QMC maps still reach r* 0.72–0.83, above the real 0.09–0.65, so these references
explain the corner's ε and w0/w1 but not the real maps' full mismatch.

## 2026-12-17 — 53. Pre-registration: is entry 52's lead specific to strain? Strain vs ordering on a narrower window

**Decided.** Entry 52's post-hoc lead says IPT's approximation lifts ε, and strain + relaxation (not
the solver) is what drives w0/w1 to 0.7. Test it on things that lead has not seen. (a) Replicate on
a different gate window and seed. (b) Add a third, independent reference: QMC #5, the *ordered* phase
(K-IVC at ν = ±2, K-IVC + VP at ±1, K-IVC at 0) at 5.8 K, unstrained (for_ai.pdf). Our temperature
test pointed to low-temperature ordering as a candidate (entries 29, 38), so ordering is the natural
rival explanation for the w0/w1 half. Fixed here before any map from these sources is fitted on
this window. #5 has not been fitted at all; #2 and #3 only on entry 51's full-range window.

**Command.** `PYTHONPATH=src python scripts/a_order_corner.py --per-cell 15 --seed 9881` (seed unused
before). Sources: #2 (0 %, 11.6 K), #3 (0.15 % + relaxation, 11.6 K), #5 (0 %, 5.8 K, ordered;
ν −2.55..0 mirrored by its README rule, ν → −ν, ω → −ω, identical to `cascade_hunters.io.mirrored`;
the single +0.04 point dropped). #5 covers |ν| ≤ 2.55, so every arm uses the same gate grid,
−20..20 V in 41 points (about |ν| ≤ 2.1 at the nominal 9.5 V/ν), with max_nu_gap 0.251 because #5's
ν steps reach 0.200. Bias grid as wong2020-low. Organisers' levels ×1 and ×2, four profiles,
15 maps per cell, **identical instrument draws for the three sources**. Matcher: C's
`CascadeMatcher()` defaults, fitted on |V_b| ≤ 40 mV.

**Metrics.** **not measured** yet. Primary statistic: the fraction of fits with w0/w1 = 0.7, per
source. Rules, in order:
- **LEAD NOT REPLICATED** if #3 < 0.50.
- **LEAD WEAKENED** if #5 ≥ 0.50: ordering also lowers w0/w1, so the w0/w1 half is not specific to
  strain.
- **LEAD SHARPENED** if #2 ≤ 0.15 and #5 ≤ 0.15: among these references, w0/w1 = 0.7 comes only with
  strain + relaxation.
- **AMBIGUOUS** otherwise.
Secondary (reported, not a verdict): the fraction with ε ≥ 9 per source; entry 52's lead predicts
≥ 0.50 for #2 and #3. Also the full-corner fraction, the most common fits and median r*.

**Failure modes.** (1) #5 differs from #2 in temperature (5.8 vs 11.6 K) *and* phase, so a result
on #5 is about cold ordered physics, not ordering alone. (2) One strained calculation, with strain
and relaxation confounded (entry 51). (3) The narrower window (|ν| ≲ 2.1) removes the |ν| > 2
resets, so it is a different test from entry 51, not a re-run. (4) A_c = 0 and analytic-continuation
artefacts, as before. (5) Even a SHARPENED verdict rests on three reference calculations and
explains the corner's pattern, not the real maps' full mismatch (entry 52, failure mode 5).

## 2026-12-17 — 54. Strain vs ordering: LEAD SHARPENED; w0/w1 = 0.7 comes only with strain + relaxation, and IPT lifts ε for every QMC reference

**Decided.** Record the entry-53 verdict as computed. Entry 52's lead becomes a pre-registered
result, within the three references tested. Fitted with the IPT library, (1) only the strained +
relaxed reference drives w0/w1 to 0.7, and (2) every accurate QMC reference (unstrained, strained,
ordered at 5.8 K) is fitted at ε ≥ 9 against a true ε of 6. The real-data corner's (ε 9–10,
w0/w1 0.7) is therefore what the IPT library returns for strained + relaxed physics. Task 3 may say
so, with the scope below. The corner's θ (1.06–1.08) is not explained by this test (entry 52,
reading 3).

**Command.** `PYTHONPATH=src python scripts/a_order_corner.py --per-cell 15 --seed 9881` (8 min, 360
maps, no `NoFitError`).

**Metrics.** Fractions over 120 fits per source (|V_b| ≤ 40 mV, gate −20..20 V):

| source | w0/w1 = 0.7 | ε ≥ 9 | full corner | median r* | most common fits |
|---|---|---|---|---|---|
| #2 unstrained, 11.6 K | **0.00** | 1.00 | 0.00 | 0.903 | 1.02/9/0.8 (67), 1.02/9/0.9 (31), 1.04/9/0.8 (20) |
| #3 strained + relaxed, 11.6 K | **1.00** | 1.00 | 0.00 | 0.774 | 1.02/9/0.7 (120) |
| #5 ordered, 5.8 K | **0.00** | 1.00 | 0.00 | 0.857 | 1.00/10/0.9 (86), 1.02/9/0.9 (28), 1.04/10/0.9 (5) |

**Verdict (entry-53 rules): LEAD SHARPENED.** #3 = 1.00 ≥ 0.50, #2 = 0.00 and #5 = 0.00 ≤ 0.15.
Secondary: ε ≥ 9 in 1.00 / 1.00 / 1.00 of fits, as entry 52's lead predicted for #2 and #3, and
also for #5.

**Reading.** (1) **ε.** IPT's approximation lifts the fitted ε from the true 6 to 9–10 for every QMC
reference tested, whether unstrained, strained or ordered, at 11.6 or 5.8 K. D's `qmc_bias()` found
the same direction with a different method (best IPT template for #2: ε 10, `task3_explore.md`
§2.3). Two methods agree. The real samples' fitted ε 9–10 is therefore not evidence of weak
screening; it is about what IPT returns for physics with ε near 6. (2) **w0/w1.** Lowering w0/w1 to
0.7 is specific to the strained + relaxed reference. It replicated on a different window and seed
(entry 51: 118/120; here 120/120), and cold ordered physics does not produce it. (3) Together: the
real corner's (ε 9–10, w0/w1 0.7) is what this IPT library returns for strained + relaxed physics.
That is consistent with the 0.1–0.4 % heterostrain measured in these devices (entry 25).
(4) *Not resolved:* the corner's θ; D's finding that strain narrows pinned windows while real
windows are wider (B-28); and the remaining r* gap (synthetic 0.77–0.90 vs real 0.09–0.65).

**Failure modes.** (1) Three reference calculations, one of them strained (0.15 %), with strain and
relaxation confounded: "strain" here means "strain + relaxation at 0.15 %". (2) The ordered
reference differs from #2 in temperature and phase together. (3) Synthetic maps from reference
calculations, not real data. The result says what the IPT library does to these physics, not that
the real samples are strained. (4) w0/w1 = 0.7 is the grid's lowest value, so "0.7" means "at or
below 0.7".

## 2026-12-17 — 55. The corner's θ is mostly grid geometry: the w0/w1 = 0.7 slice ends at θ 1.08 and ε 10 (desk reading, post hoc)

**Decided.** Entry 54 left the corner's θ (1.06–1.08) unexplained. Read it from facts already in hand:
the library's layout and the authors' angles. No new run and no new data. It is labelled post hoc,
because the reading was formed after entries 52–54.

**Command.** `cascade_hunters.theory_index()` per w0/w1 slice; `results/real_samples_a.csv`
columns `theta_authors_check_only`, `theta_40mV`, `eps_40mV`, `w0w1_40mV`.

**Metrics.** Library slices: w0/w1 0.7 has θ 1.00–**1.08** and ε 4 / 6 / 8 / **10**; w0/w1 0.8 has θ
1.00–1.10 and ε 4–10; w0/w1 0.9 has θ 1.00–1.10 and ε 4 / 6 / 8 / 10. The corner (θ 1.06–1.08,
ε 9–10, w0/w1 0.7) is therefore the top-θ, top-ε edge of the w0/w1 = 0.7 slice. Real ±40 mV fits
against the authors' angles:
- Wong fig1c, fig3a, fig3b (authors 1.05–1.06) → 1.06–1.08; Choi fig4a, f–i (1.06–1.07) → 1.06–1.08.
  Fitted minus authors' angle: +0.00 to +0.03.
- Wong ext4b (1.21) → 1.06; Oh fig1c, Oh A (1.13) → 1.08 (ε 8, outside the corner). Capped below the
  authors' angle.
- Wong ext4a (0.85, not blind) → 1.00, the bottom edge.
- Synthetic QMC references (truth 1.05, entries 51–54) → 1.00–1.04, mostly 1.02. Fitted minus true
  angle: about −0.03.

**Reading.** *Post hoc:* (1) Once strain + relaxation pulls w0/w1 to 0.7 (entry 54) and IPT's bias
pulls ε to the top of the grid (entry 54), the largest θ the fit can report is 1.08. So samples above
1.08° are capped (1.13 → 1.08, 1.21 → 1.06), and samples near 1.06° land near their own angle.
Together with entry 54, this accounts for the corner's position in all three parameters: strain sets
w0/w1, the solver sets ε, and the slice edge plus the samples' own angles set θ. (2) *Residual, not
explained:* the QMC references fit about 0.03° *below* their angle, while real samples near
1.06° fit 0.00–0.03° *above* theirs, a gap of about 0.03–0.06° (two to three grid steps, about one
to two times the reported twist disorder σθ ≈ 0.025°). Candidate causes: calibration (real fits use
data-derived lever arms), the samples' strain differing from 0.15 %, or the authors' angles
themselves (±0.01–0.02°). None was tested.

**Failure modes.** (1) Desk reading on entry-41 fits; nothing new was measured. (2) The authors' angles
are a check only, never an input; their own uncertainty (±0.01–0.02°) is comparable to the residual.
(3) Two high-angle samples behind the "capped" reading, one of which (Oh A) is outside the corner.
