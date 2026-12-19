# Know when to stop: carbide area fraction with a calibrated stop rule

Microscopy Hackathon 3, challenge 3.19 ("Know when to stop"). For each region of a
high-chromium cast iron, the method measures the eutectic-carbide area fraction,
attaches an error bound, and decides whether to **accept**, **request another view**
(BSE high dwell, SE low dwell, SE high dwell) or **abstain**. Evaluation uses the
starter's three specimen-held-out folds and its label-free observation replay.

**Video pitch (2 min):** https://youtu.be/2A0s2vq_Cpc · **Two-page summary:** [SUMMARY.pdf](SUMMARY.pdf)

All methods are trained and tested on the starter's 48-image subset (12 regions × 4
views, Helios NanoLab, 10 kV), except the v3 check, which also trains on the rest of the
full dataset (listed in `solution/results_v3/extras_index.json`). The frozen-model tests
also measure the held-out specimen's images from other microscopes and voltages,
which no model trains on.

## Recommended method (v5) and headline result

**Measurement.** 25 U-Nets used as one ensemble: five arms × five seeds. Three arms use a
ResNet-50 encoder pretrained on 110k microscopy images (MicroNet; Stuckner et al., npj
Comput Mater 2022), with and without random convolutions and rescaling and with and
without an area-fraction loss term. The fifth uses a self-supervised vision transformer
(DINOv2 ViT-B/14; Oquab et al. 2024) as a stand-in for an SEM foundation model, whose
weights are not public. Every model takes all acquired views plus "acquired" flags. The
estimate is the mean of the 25 fractions and their spread u is the uncertainty.
**Decision.** Unchanged from v4: a specimen-aware error model, e = specimen bias +
s·u·noise, fitted only on training specimens (a model trained on one training specimen
measuring the other), gives P(|error| ≤ tolerance) on a new specimen; an exact dynamic
program over the 8 view subsets accepts (P ≥ 0.8), buys the next view when it is worth
its cost, or abstains.
**How it was chosen (post-hoc).** v5's plan (`solution/V5_PLAN.md`, committed before the
runs) listed 9 candidates and a training-only rule that picks one per fold. That rule
chose a different mix in each fold, and the mix did worse (below). The pool of all 25
models needs no selection and was best on every test, so it is recommended. That choice
was made after seeing the held-out results and needs a new specimen to confirm; v1 is the
only pre-registered method. Adding v4 B behind the pool (v6), and training v4 B to 25
seeds and using it alone, inside the pool or behind it (v7), and test-time BatchNorm
adaptation (v8), a calibration correction for two training specimens (v9), reading the
fraction as mean(p) (v10), three improved versions of B (v11), adding them to the pool
(v12), a model-free reinforcement-learning stop rule (v13), 16 RL hybrids (v14) and RL
with ten times more training episodes (v15) were tested under plans written first and not
adopted: the rules that let B decide, the adapted models, the soft reading, the improved
B, the larger pools and the RL rules stopped wrongly, the 45-model pool accepted fewer,
the correction and the pool with adapted B were safe but accepted no more of the 12, and
the one hybrid that beat the pool on every test was not picked by the training rows and
did not hold up on fresh runs (sections v6 to v15). On those fresh runs the pool again
made no wrong stop (v15). The submitted stop rule is itself model-based reinforcement
learning (section v13).

12 held-out regions (3 specimen-held-out folds), MAE in percentage points (for the stop
rule: of the accepted regions, averaged per specimen and then over specimens), cost per
region in units of one low-dwell BSE image (dwell × pixels):

| Policy | MAE (pp) | Accepted | Wrong stops | Cost |
|---|---:|---:|---:|---:|
| Starter: training mean / Otsu always high | 14.26 / 14.41 | 12 | – | 1× / 26× |
| v4 C (5 models): BSE low + SE low | 5.7 | 12 | – | 2× |
| v4 C stop rule, 10 pp / 5 pp | 1.0 / – | 5 / 0 | 0 / 0 | 1.6× / 1× |
| v5 pool: BSE low only | 8.6 | 12 | – | 1× |
| v5 pool: SE low for a random 2 of 4 regions per fold (20 draws) | 7.0 (4.9–8.6) | 12 | – | 1.5× |
| v5 pool: SE low for the 2 of 4 the models disagree on most | 4.4 | 12 | – | 1.4× |
| **v5 pool: BSE low + SE low** | **4.3** | 12 | – | **2×** |
| v5 pool: all four views | 6.2 | 12 | – | 52× |
| **v5 stop rule, tolerance 10 pp** | **2.0 (accepted)** | **6** | **0** | **1.4×** |
| v5 stop rule, tolerance 7.5 pp | 2.1 (accepted) | 4 | 0 | 1.4× |
| **v5 stop rule, tolerance 5 pp** | **1.3 (accepted)** | **3** | **0** | **1.5×** |
| v5 rule-selected mix (planned), 10 pp / 5 pp | 2.2 / 4.1 | 6 / 2 | 0 / 1 | 1.3× / 1.4× |

The held-out specimen imaged on three other microscopes and on the training microscope at
5 and 20 kV (125 acquisition groups, "new microscopes" below; see "Frozen-v4 tests" and "v5"):

| | v4 C | v5 rule-selected mix | **v5 pool** |
|---|---:|---:|---:|
| MAE, BSE low + SE low (pp) | 7.9 | 10.4 | **6.2** |
| Stop rule at 10 pp: accepted / wrong | 47 / 11 | 47 / 16 | **46 / 0** |
| Stop rule at 5 pp: accepted / wrong | 3 / 3 | 8 / 3 | **18 / 0** |

![The stop rule on other microscopes and voltages](solution/results_v5/figures/instruments_v5.png)

- **5 pp is certified on a new specimen for the first time.** At 5 pp the rule accepts 3
  of 12 regions (errors 0.3, 0.5 and 3.1 pp) and 18 of 125 new-microscope acquisitions
  (error of the accepted 1.6 pp), with no wrong stop. Every earlier version abstained on
  all 12 at 5 pp or stopped wrongly.
- **No wrong stop on the 12 regions at any tolerance or cost weight** (λ from 0 to 0.1).
  On the 125 new-microscope acquisitions: none at 10 pp or 5 pp, one at 7.5 pp (of 29).
- **It holds with fresh seeds.** With five new seeds each of the B and E arms (seeds 5–9,
  trained for v6), the pool again makes no wrong stop: 3 / 4 / 5 of 12 regions accepted at
  5 / 7.5 / 10 pp, and 14 / 27 / 45 of the 125 new-microscope acquisitions. Coverage moves
  by one region or a few acquisitions between seed sets; the absence of wrong stops does
  not. (This pool check was added after the v6 plan; the plan replicated the v6 rule.) A
  third seed set (B seeds 25–29, trained for v7; E seeds 5–9) gives the same counts, again
  with no wrong stop.
- **The transformer is weak alone but makes the ensemble honest.** With BSE low alone it
  is the least accurate arm (19.5 pp). Yet every 4-arm pool that contains it makes no
  wrong stop on the new microscopes at 10 pp (43–47 accepted), while the one pool without
  it makes 5 (of 55). A different encoder family fails differently, so its disagreement
  exposes the errors that the ResNet models share and that seed spread cannot see.
- **Buy the cheap SE view, skip high dwell.** SE low (2×) takes the error from 8.6 to 4.3
  pp. High-dwell views cost 25–50× and gain at most 1.2 pp (best: BSE low + BSE high +
  SE high, 3.1 pp at 51×; all four views 6.2 pp). Giving SE low to the half of
  the regions the models disagree on most reaches 4.4 pp at 1.4×, better than all 20
  random draws at the same budget.
- **The etchant says when SE low pays** (exploratory). SE low improves Nital-etched
  regions (2.7 pp on training rows, 8.3 pp held out) and hardly changes Vilella-etched
  ones (0.1 and 0.3 pp).
- **What still limits it.** The first as-cast region is accepted (AsCast_Detail_Vilella
  at 10 pp, error 2.0 pp), but most as-cast and Q980_9h_AC regions are abstained on. In
  the fold that holds out Q980_9h_AC, the fitted bias between specimens is still 5.8 pp.
  Three specimens are too few to shrink it; more specimens, not more images, would.
- `solution/decision_trace.ipynb` replays every decision step (views, estimate, u,
  P(good), cost, action) for the pool from the saved results in about 15 s on a CPU.

## All versions against the ideal

The same 12 held-out regions for every version (`solution/compare_versions.py`, from saved
results). **Ideal**: every region accepted at 5 pp, none wrong, for the price of one BSE-low
image. **Oracle**: the best a version could do with its own measurements if it knew the true
error: it accepts a region when any of the 8 view sets is within tolerance, at the cheapest
such view set. A wrong stop is an accepted estimate whose error exceeds the tolerance in use.
v1 and v2 use their own stop rules, the ensembles the v4 decision layer (λ = 0.01).

| Version | MAE: BSE low / + SE low / all four | 5 pp: accepted / wrong | 10 pp: accepted / wrong | Cost at 10 pp | Oracle accepts, 5 / 10 pp | Other microscopes, 10 / 5 pp |
|---|---|---|---|---:|---|---|
| **Ideal** | 0 / 0 / 0 | 12 / 0 | 12 / 0 | 1× | 12 / 12 | 125 / 0, 125 / 0 |
| v1, pre-registered | 16.7 / 15.4 / 13.8 | 0 / 0 | 2 / 1 | 45.7× | 4 / 9 | not measured |
| v2, one run | 25.2 / 10.4 / 10.3 | 0 / 0 | 2 / 1 | 43.7× | 7 / 9 | not measured |
| v2, 5-seed ensemble | 21.0 / 7.0 / 5.8 | 0 / 0 | 2 / 1 | 1.3× | 10 / 11 | not measured |
| v3, 5-seed ensemble | 29.4 / 8.7 / 8.4 | 0 / 0 | 5 / 5 | 1.4× | 9 / 11 | not measured |
| v4 A | 8.7 / 7.5 / 6.8 | 0 / 0 | 5 / 0 | 1.5× | 11 / 11 | not measured |
| v4 B | 5.0 / 7.4 / 11.0 | 0 / 0 | 9 / 0 | 1.5× | 11 / 11 | 61 / 8, 0 / 0 |
| v4 C (v4's pick) | 11.9 / 5.7 / 5.0 | 0 / 0 | 5 / 0 | 1.6× | 11 / 12 | 47 / 11, 3 / 3 |
| v5 planned pick | 8.9 / 7.9 / 11.2 | 2 / 1 | 6 / 0 | 1.3× | 11 / 11 | 47 / 16, 8 / 3 |
| v5 pool of 25 (final) | 8.6 / 4.3 / 6.2 | 3 / 0 | 6 / 0 | 1.4× | 11 / 11 | 46 / 0, 18 / 0 |
| v6: pool, then v4 B checked | – | 4 / 0 | 7 / 0 | 1.5× | – | 60 / 3, 21 / 0 |
| v7: v4 B with 25 seeds | 5.0 / 6.5 / 12.6 | 2 / 0 | 7 / 0 | 1.4× | – | 51 / 3, 16 / 1 |
| v7: pool with 25-seed B (45) | 5.4 / 4.9 / 9.3 | 3 / 0 | 6 / 0 | 1.4× | – | 44 / 0, 15 / 0 |
| v7: pool, then 25-seed B checked | – | 4 / 0 | 6 / 0 | 1.4× | – | 54 / 2, 20 / 0 |
| v8: pool, BatchNorm adapted (BN-16) | 6.1 / 3.8 / 4.0 | 0 / 0 | 6 / 0 | 1.7× | – | 44 / 2, 0 / 0 |
| v9: pool, bias for 2 specimens (pool-k) | – | 3 / 0 | 6 / 0 | 1.4× | – | 48 / 0, 18 / 0 |
| v10: pool, soft fraction mean(p) | 9.3 / 4.9 / 6.1 | 4 / 0 | 5 / 1 | 1.3× | – | 39 / 1, 15 / 0 |
| v11: v4 B, BatchNorm adapted (pick) | 3.6 / 4.4 / 4.7 | 3 / 0 | 9 / 0 | 1.3× | – | 87 / 9, 28 / 2 |
| v11: pool with B shift-augmented | 8.8 / 3.5 / 8.6 | 4 / 0 | 6 / 0 | 1.4× | – | 51 / 0, 21 / 1 |
| v12: pool plus B shift-augmented (pick) | 7.6 / 4.0 / 8.9 | 4 / 0 | 6 / 0 | 1.4× | – | 53 / 1, 20 / 0 |
| v13: pool, model-free RL stop rule (RL2) | – | 6 / 0 | 9 / 0 | 1.4× | – | 73 / 8, 32 / 1 |
| v14: pool+BN16, RL hybrid (not picked) | – | 3 / 0 | 6 / 0 | 1.3× | – | 52 / 0, 22 / 0 |
| v15: RL with 10x training episodes (pick) | – | 4 / 0 | 6 / 1 | 1.4× | – | 54 / 4, 19 / 0 |

![Every version against the ideal](solution/results_v5/figures/versions_vs_ideal.png)

1. **The measurement is close to ideal; knowing when it is right is not.** With the pool's
   measurements, some view set is within 5 pp on 11 of 12 regions (the oracle, at 3.4× cost)
   and within 10 pp on 11 (at 1.2×). The stop rule certifies 3 and 6 of them. The missing
   step is telling a good estimate from a bad one without the reference: with three
   specimens, the bias between specimens (fitted up to 5.8 pp) cannot be pinned down, so the
   rule stays cautious. More specimens would close this gap; more images would not. v8
   shows it directly: test-time BatchNorm adaptation gives the lowest errors of any version
   with two or four views (3.8 and 4.0 pp) yet certifies fewer regions, because the
   calibration models still disagree about the bias between specimens.
2. **Accepting more is not the goal; staying right on unseen images is.** v4 B accepts the
   most at 10 pp on the 12 regions (9, none wrong; 7 in an identical rerun) but stops
   wrongly on 8 of 61 accepted images from other microscopes. The pool accepts 6 and makes
   no wrong stop there. v6, which adds v4 B behind the pool, accepts one more region at each
   tolerance but stops wrongly on 3 of 60 there, so the pool stays the recommendation. v7
   trained B to 25 seeds: alone it still stops wrongly (3 of 51), behind the pool too (2 of
   54), and inside the pool (45 models) it is safe but accepts no more than the pool. B's
   errors are a bias all its seeds share, so more seeds do not remove them.
3. **Each version moved toward the ideal.** v1 and v2 walked through all views (44–46×
   cost) and still stopped wrongly at 10 pp. The v4 decision layer brought the cost to about
   1.5× without wrong stops at 10 pp. The pool made 5 pp reachable. The v3 ensemble (more
   images of the same regions) went the other way: all 5 of its stops at 10 pp were wrong.
4. The oracle picks the best of 8 view sets with the truth known, so it is an optimistic
   bound. The v1 and v2 tables further down count wrong stops against 5 pp; here a stop at
   10 pp is wrong only above 10 pp, which is why v1 shows 1 wrong stop of 2 here.

## How we got here: v1 and v2, reported in the order they were built

| | v1, pre-registered | v2, post-hoc |
|---|---|---|
| Measurement | LightGBM pixel classifier on multiscale intensity/texture features, one model per view set | U-Net on all acquired views (half resolution, 4-flip test-time augmentation), random view dropout, strong intensity augmentation incl. random BSE inversion |
| Error bound | Split-conformal (80 %) on a score from bag disagreement, boundary band and view-subset spread, cross-fitted between the two training specimens | Same idea; score = linear fit (NNLS) of novelty, TTA spread, band and subset spread; calibration rows from cross-specimen *and* spatial (top/bottom half) hold-outs |
| Stop rule | Start with BSE low dwell; accept when bound ≤ tolerance; otherwise buy the next view in a learned order (error reduction per unit cost); abstain if no view is left | Same |
| Status | Designed and frozen before any held-out result was seen | Designed **after** seeing v1's held-out results and images (see "Honesty notes") |

## Results (12 held-out regions, tolerance 5 pp unless stated)

MAE in percentage points of area fraction; cost = mean dwell µs × pixels per region
(BSE low alone = 4.2e5).

| Policy | MAE (pp) | Coverage | Cost |
|---|---:|---:|---:|
| Starter, training mean | 14.3 | 1.00 | 4.2e5 |
| Starter, Otsu always low / always high | 15.7 / 14.4 | 1.00 | 4.2e5 / 1.1e7 |
| Starter, Otsu quality gate with abstention | 35.3 | 0.33 | 5.7e6 |
| v1, BSE low only | 16.7 | 1.00 | 4.2e5 |
| v1, all four views | 13.8 | 1.00 | 2.2e7 |
| v1, stop rule at 5 pp | (abstains on all) | 0.00 | 2.2e7 |
| v1, stop rule at 10 pp | 32.1 (both accepts wrong) | 0.17 | 1.9e7 |
| **v2, BSE low + SE low** | **10.4** | 1.00 | **8.4e5** |
| v2, all four views | 10.3 | 1.00 | 2.2e7 |
| v2, BSE low only | 25.2 | 1.00 | 4.2e5 |
| v2, stop rule at 5 pp | (abstains on all) | 0.00 | 2.2e7 |
| v2, stop rule at 10 pp | 6.4 (1 of 2 accepts > 5 pp) | 0.17 | 1.8e7 |
| v2 + early abstention at 10 pp (post-hoc) | 6.4 | 0.17 | 5.6e5 |

Bound check over all 96 held-out (region, view set) measurements:

| | Within bound (nominal 80 %) | Spearman bound vs error |
|---|---:|---:|
| v1 | 79 % | 0.19 (p = 0.07) |
| v2 | 76 % | 0.28 (p = 0.005) |

### What the numbers say

1. **Nothing can be certified at 5 pp on a new specimen.** Even v2 with all four views
   misses 5 pp on 8 of 12 regions. Both stop rules abstain on every region at 5 pp, and
   that decision is correct. The bounds are roughly calibrated (76–79 % within an 80 %
   bound) but wide.
2. **The cheap SE view is the one worth buying.** In v2, adding SE low dwell (2× the
   base cost) brings MAE from 25.2 to 10.4 pp. Adding both high-dwell views on top (52×
   the base cost) brings it to 10.3. The training-only calibration rows show the same
   pattern before any held-out label is used (training cross-specimen error, BSE low
   → +SE low: 25 → 5, 23 → 11, 21 → 11 pp per fold).
3. **The original stop rule keeps buying views it cannot use.** When the bound stays
   above tolerance it walks the whole view order, so it pays the full cost and then
   abstains. A post-hoc fix (`stop_rules_v2.py`) predicts from training rows whether any
   remaining view can bring the bound under tolerance and abstains straight away if
   not. At 5 and 10 pp it makes the same decisions at 52× and 33× lower cost; at
   looser tolerances it accepts fewer regions than the original rule. A second
   post-hoc rule, picking each fold's view set with Breiman's one-standard-error rule
   on training errors, did worse (MAE 11.8 pp at 27× cost).
4. **v1's confident error is fixed, a different one remains.** v1 put AsCast_Detail_Nital
   at 4 % carbide with a bound of 7.8 pp; the reference is 62 %. It had labelled the dark
   etched boundaries as carbide. v2 gets 64 % (error 2.4 pp, accepted at 10 pp). v2's
   worst case is Q980_0h_WC_Detail_Vilella: large blocky carbides whose edges are
   traced but whose interiors are missed (all four views: error 26 pp with bound 18 pp,
   IoU 0.05).
5. **v2 trades BSE-only accuracy for cross-specimen accuracy.** Random BSE inversion
   makes BSE-only input ambiguous: on Q980_9h_AC, BSE-only error is 45 pp (77 pp with
   both BSE views), falling to 5–9 pp once any SE view is added. The bound flags this
   (BSE-only bounds 43–59 pp there). With all four views the bounds on Q980_9h_AC are too wide
   (39–49 pp at errors of 0.5–13 pp), so good measurements there are abstained on.
6. **The embedding novelty score did not help** (Spearman with error 0.07).

## Follow-up checks on a GPU (post-hoc): seeds, the full dataset, an ensemble

Run after everything above, with the plan written down first (`solution/V3_PLAN.md`).
Each variant was run with five seeds; every seed retrains the calibration models and the
final model. One v3 seed took about 16 min alone on an RTX 6000; the five v2 seeds
shared one A100 for 32 min.

- **v2, 5 seeds:** v2 exactly as above; only the random seed changes.
- **v3:** v2 unchanged, but every model trains on all labelled SE/BSE images of its two
  training specimens in the full HCCI dataset. Those are 137 acquisition groups from four
  microscopes (Helios NanoLab, Helios G4 PFIB, Zeiss Gemini, VEGA3), at 5, 10 and 20 kV, as
  full frames. Every image of the held-out specimen is excluded, from every microscope.
  The calibration targets, the novelty references and the test regions stay on the
  starter crops.
- **Ensemble:** the mean of the five seeds' fractions. The bound adds the seeds'
  disagreement (SD) as a fourth signal and is fitted on training rows only.

| MAE (pp), mean ± SD over 5 seeds | v2, 5 seeds | v3, 5 seeds | v2 ensemble | v3 ensemble |
|---|---:|---:|---:|---:|
| BSE low only | 25.8 ± 12.1 | 29.6 ± 3.6 | 21.0 | 29.4 |
| BSE low + SE low | 8.1 ± 1.3 | 9.1 ± 2.1 | 7.0 | 8.7 |
| All four views | 6.3 ± 1.8 | 9.2 ± 1.7 | 5.8 | 8.4 |
| Stop rule at 5 pp: coverage | 0 in every run | 0 in every run | 0.08 (1 region, wrong) | 0 |
| Stop rule at 10 pp: coverage (MAE) | 0.18 ± 0.20 (5.8) | 0.08 ± 0.12 (14.4) | 0.50 (5.9) | 0 |
| Within bound (nominal 80 %) | 83 ± 3 % | 80 ± 5 % | 85 % | 80 % |
| Spearman bound vs error | 0.19 ± 0.13 | 0.38 ± 0.07 | 0.47 | 0.49 |

1. **The full dataset does not help.** It turned out to hold no new regions. Every
   acquisition of a region, on every microscope and at every voltage, is registered onto
   the same frame as the starter's Helios NanoLab images and shares one mask. So v3 adds
   microscopes, voltages and the area around the starter's central crop, but each fold
   still learns from the same 8 regions of 2 specimens. v3 is less accurate with all four
   views (9.2 vs 6.3 pp). Its bound ranks errors better (0.38 vs 0.19) but is so wide that
   v3 rarely accepts anything. v2's errors come from differences between specimens, not
   from a lack of imaging conditions.
2. **v2's conclusions hold, but its single-run numbers depend on the seed.** All 10 runs
   abstain on every region at 5 pp. The fixed-view errors move with the seed: BSE low
   only 14–43 pp, BSE low + SE low 6.7–10.1 pp, all four views 3.4–8.3 pp. The run
   reported above (10.4 and 10.3 pp, on an M1) sits at the high end. Seed 0 on CUDA does
   not reproduce it exactly, because GPU arithmetic differs.
3. **Seed disagreement is the most useful warning signal found.** Across the 96
   held-out v2 measurements, the SD of the five seeds' fractions has a Spearman
   correlation of 0.52 with the error. For v3 it is only 0.09. The v2 ensemble's stop rule at 10 pp accepts
   6 of 12 regions (MAE 5.9 pp), where a single seed accepts 18 % on average. It is not
   safe yet. Two of the six accepted regions miss 10 pp: AsCast_Overview_Nital by 13.3 pp
   and AsCast_Overview_Vilella by 10.8 pp. At 5 pp the only region it accepts is
   AsCast_Overview_Nital, which is a wrong stop.

## v4: a microscopy-pretrained encoder and a specimen-aware stop rule (post-hoc)

Planned in `solution/V4_PLAN.md` before any v4 run (amendments, made before any v4
result, are listed there). Three arms, five seeds each, everything else as v2: A,
MicroNet ResNet-50; B, ImageNet→MicroNet ResNet-50; C, A plus RandConv and random
rescaling. Full table: `solution/results_v4/table_v4.md`.

| | Selection score (training only) | BSE low | BSE low + SE low | All four | Ensemble stop rule at 10 pp |
|---|---:|---:|---:|---:|---|
| v2 | 11.09 | 25.8 ± 12.1 | 8.1 ± 1.3 | 6.3 ± 1.8 | 2/12 accepted, 1 wrong |
| A | 10.09 | 10.2 ± 2.7 | 8.0 ± 1.2 | 7.8 ± 1.7 | 5/12, 0 wrong |
| B | 9.26 | 5.1 ± 0.7 | 7.5 ± 1.1 | 13.8 ± 3.6 | 9/12, 0 wrong |
| **C (selected)** | **9.14** | 12.7 ± 4.7 | 6.5 ± 1.4 | 5.6 ± 1.8 | 5/12, 0 wrong |

Held-out MAE in pp, mean ± SD over 5 seeds; the last column uses the 5-seed ensemble
and the v4 decision layer.

1. **Pretraining fixes the two heat-treated specimens, not the as-cast one.** Held out,
   Q980_0h_WC drops from 9.4 pp (v2, BSE low + SE low) to 1.5–2.4 pp with any pretrained
   arm. AsCast gets worse once SE views are added (all four views: 11–31 pp). Held out,
   it is learned from the two heat-treated specimens only, whose SE contrast apparently
   does not carry over to the as-cast structure.
2. **B looks better than the selected C on held-out data, but was not selected.** B is
   the most accurate with BSE low alone (5.1 pp) and accepts 9 of 12 regions at 10 pp
   without a wrong stop. It is also the worst with all four views (13.8 pp, AsCast
   31 pp). The training-only scores of B and C differ by 0.12 pp, well inside seed noise,
   so picking B now would be choosing on the test set. B needs a new specimen to confirm.
3. **The new decision layer removes most wrong stops.** On the ensembles, the
   specimen-aware rule makes no wrong stop at 10 pp for any pretrained arm and one at
   7.5 pp (arm A). The per-seed v2 rule run on the same models makes more (C: 3 wrong in
   38 accepts at 10 pp over 5 seeds; A: 9 in 38).
4. **What failed.** Conformal selection (Benjamini–Hochberg on conformal p-values, Jin &
   Candès 2023) picked wrong regions under specimen shift (C, BSE low + SE low, 5 pp:
   3 of 4 selections wrong): its guarantee assumes calibration and test specimens are
   exchangeable. The specimen-level conformal bound covers every held-out measurement
   but is too wide to act on.

## Frozen-v4 tests: other microscopes and acquisition overhead

Planned and committed before the runs (`solution/V4_INSTRUMENT_PLAN.md`); full write-up
in `solution/results_v4/instruments/RESULTS.md`. The dataset has no fourth specimen, so
the closest test of a new situation is the held-out specimen imaged by microscopes and
voltages v4 never saw: 125 acquisition groups from a Helios G4 PFIB CXe, a Zeiss Gemini,
a VEGA3 XMH and the Helios NanoLab at 5 and 20 kV, all registered to the same masks.

| Held-out specimen on new microscopes (125 groups) | Arm C (recommended in v4) | Arm B |
|---|---:|---:|
| MAE: BSE low / + SE low / all four views (pp) | 21.8 / 7.9 / 6.6 | 12.6 / 9.8 / 8.9 |
| Stop rule at 10 pp: accepted / wrong | 47 / 11 | 61 / 8 |
| Share of accepted within 10 pp (criterion ≥ 80 %) | **77 %, fails** | **87 %, passes** |

- Retrained with the same code and seeds, arm C reproduces v4 on the starter crops (BSE
  low + SE low 5.4 pp; 5 of 12 accepted at 10 pp, none wrong).
- The wrong stops on new microscopes come from one mechanism: with BSE low alone, all
  five seeds agree on an all-or-nothing mask (about 99 % carbide on the Zeiss Gemini),
  so their spread is at its floor and the rule trusts them. The v5 pool removes these
  wrong stops (below); a plausibility guard added in v5 halves them for arm C.
- **Real instrument time is not in the data** (PNG images; the metadata records dwell,
  not frame time). Instead, adding 0–10 s of overhead per image to dwell × pixels never
  causes a wrong stop, and up to 1 s per image no decision changes.

## v5: new arms, combinations and a pooled ensemble (post-hoc)

Planned in `solution/V5_PLAN.md` before any v5 run, with one amendment (the plausibility
guard) committed after the frozen-v4 tests and before any v5 result. New arms, five
seeds each, everything else as v4: **D** = C + an area-fraction loss term
(w · |predicted − reference fraction| per training crop, w = 2); **E** = C with a DINOv2
ViT-B/14 encoder (`solution/v5_models.py`; the SEM mixture-of-experts model of Ahmed et
al., arXiv 2604.05960, has no public weights); **F** = B + the area-fraction term. B and C
are the reruns from the frozen-v4 tests. Full table: `solution/results_v5/candidates_v5.md`.

| Candidate | BSE low | + SE low | All four | Stop 10 pp: accepted / wrong | 5 pp | New microscopes, 10 pp |
|---|---:|---:|---:|---|---|---|
| B | 5.1 | 7.0 | 10.6 | 7 / 0 | 0 / 0 | 61 / 8 |
| C | 12.8 | 5.4 | 5.0 | 5 / 0 | 0 / 0 | 47 / 11 |
| D (C + fraction loss) | 11.8 | 8.2 | 5.4 | 5 / 0 | 2 / 1 | 38 / 11 |
| E (transformer) | 19.5 | 4.5 | 5.8 | 1 / 0 | 0 / 0 | 29 / 8 |
| F (B + fraction loss) | 5.7 | 6.8 | 13.2 | 7 / 0 | 2 / 0 | 55 / 8 |
| pool(B, C) | 6.3 | 5.8 | 7.5 | 6 / 0 | 4 / 1 | 60 / 5 |
| pool(D, F) | 5.5 | 6.5 | 8.5 | 5 / 0 | 2 / 0 | 46 / 3 |
| switch (best arm per view set) | 11.5 | 7.8 | 5.9 | 7 / 0 | 2 / 0 | 58 / 8 |
| rule-selected mix (F, D, pool of all per fold) | 8.9 | 7.9 | 11.3 | 6 / 0 | 2 / 1 | 47 / 16 |
| **pool of all 25 models** | 8.6 | **4.3** | 6.2 | **6 / 0** | **3 / 0** | **46 / 0** |

Held-out MAE in pp of each candidate's 5-model (or pooled) ensemble; stop rule with the
v4 decision layer at λ = 0.01; last column: 125 new-microscope acquisition groups.

1. **The planned rule picked badly.** Per fold it chose the candidate with the lowest
   training error: F, D and the full pool. The area-fraction arms had the lowest training
   error in two folds (F 2.8 pp, D 5.8 pp, against 6.4 and 7.2 for C), but that did not
   carry over to the held-out specimen. With two training specimens per fold, the
   training score is too noisy to choose among models. Averaging over all of them avoids
   the choice.
2. **The area-fraction term did not improve accuracy.** D against C: BSE low + SE low
   8.2 vs 5.4 pp, IoU 0.60 vs 0.64; on the as-cast specimen 14.1 vs 9.6 pp. F against B:
   6.8 vs 7.0 pp, IoU 0.77 vs 0.76, but all four views 13.2 vs 10.6 pp.
3. **B for BSE low, C after SE low?** The switch picks each view set's arm from training
   rows. It chose B for BSE low alone in only one fold, and it beats neither "always B"
   (5.1 / 7.0 / 10.6) nor "always C" (12.8 / 5.4 / 5.0) on held-out data.
4. **Disagreement between models flags errors that seed spread misses**, once the models
   differ enough. pool(B, C) ranks errors slightly better than C (Spearman 0.66 vs 0.60)
   but still makes a wrong stop at 5 pp and five on the new microscopes. Adding the
   transformer removes them (exploratory, after the results): each 4-arm pool with E
   makes 0 wrong stops at 10 pp on the new microscopes; the one without E makes 5.

   | Pool | BSE low + SE low | 12 regions, 5 pp | New microscopes, 10 pp | 5 pp |
   |---|---:|---|---|---|
   | B, C, D, E | 3.8 | 3 / 0 | 45 / 0 | 18 / 0 |
   | B, C, E, F | 3.9 | 4 / 0 | 47 / 0 | 19 / 0 |
   | B, D, E, F | 4.1 | 3 / 0 | 45 / 0 | 15 / 0 |
   | C, D, E, F | 3.8 | 3 / 0 | 43 / 0 | 18 / 0 |
   | B, C, D, F (no transformer) | 5.9 | 2 / 0 | 55 / **5** | 17 / 0 |
   | all five | 4.3 | 3 / 0 | 46 / 0 | 18 / 0 |

5. **Planner against random targeting at the same cost.** The rule's final view sets
   were dealt to the 12 regions at random, 2,000 times. For v4 C this makes at least one
   wrong stop in 75 % of draws at 7.5 pp, and for the rule-selected mix in 66 % at 10 pp;
   the planner makes none. For the pool, random targeting also makes none: there the
   pooled uncertainty, not the targeting, keeps stops safe. The planner accepts slightly
   more at 5 pp (3 vs 2.4 on average) and about the same at 10 pp (6 vs 6.3).
6. **Plausibility guard (post-hoc, after the frozen-v4 tests).** Turning accepted
   estimates below 2 % or above 98 % carbide into abstentions cuts arm C's wrong stops on
   the new microscopes from 11 to 5 at 10 pp and the switch's from 8 to 5. The pool has
   none to remove.

## v6: v4 B combined with the pool (post-hoc, plan written first)

v4 B has the sharpest BSE-low estimate and accepted the most regions at 10 pp; the pool
is the only rule with no wrong stop on other microscopes. v6 asked whether one rule can
keep both. Planned in `solution/V6_PLAN.md` (committed before any v6 number); computed
from the existing runs on a CPU (`solution/combine_v6.py`). B-check: B's estimate with
uncertainty sqrt(u_B² + (f_B − f_O)²), where f_O is the mean of the 20 models of the other
arms. B-spread: B's estimate with the pool's spread. "pool → X": the pool's rule first, X
only where the pool abstains. The training rows pick the rule (the decision layer's own
loss, 1 per wrong stop and 0.2 per abstention, cross-validated between the two training
specimens of each fold); it must beat the pool by more than one abstention.

| Rule | Training loss | 12 regions, 5 / 7.5 / 10 pp: accepted / wrong | Cost at 10 pp | Other microscopes, 10 / 7.5 / 5 pp |
|---|---:|---|---:|---|
| pool (v5) | 10.8 | 3 / 0, 4 / 0, 6 / 0 | 1.4× | 46 / 0, 29 / 1, 18 / 0 |
| B-check | 10.8 | 3 / 0, 6 / 0, 7 / 0 | 1.5× | 52 / **4**, 34 / 0, 13 / 0 |
| B-spread | 12.6 | 0 / 0, 3 / 0, 6 / 0 | 1.6× | 29 / 0, 15 / 0, 0 / 0 |
| **pool → B-check (selected)** | **9.6** | **4 / 0, 6 / 0, 7 / 0** | 1.5× | 60 / **3**, 39 / 1, 21 / 0 |
| pool → B-spread | 10.4 | 3 / 0, 4 / 0, 6 / 0 | 1.4× | 46 / 0, 29 / 1, 18 / 0 |
| v4 B alone (reruns, reference) | – | 0 / 0, 6 / 0, 7 / 0 | 1.3× | 61 / **8**, 52 / **5**, 0 / 0 |

1. **On the 12 held-out regions the combination helps.** The training rows chose pool →
   B-check (loss 9.6 against 10.8). It accepts one or two more regions at every tolerance
   (4, 6, 7 against 3, 4, 6), none wrong, for 1.5× instead of 1.4×.
2. **On other microscopes it does not hold.** It accepts more there too (60 against 46 at
   10 pp), but 3 are wrong, with errors of 10.4–16.1 pp. The plan keeps the pool unless v6
   is at least as safe on both tests, so **the v5 pool stays the recommended method**.
3. **Why: agreeing averages are not evidence.** In all three wrong stops, B and the other
   20 models agree on the mean (62.0 against 61.1 pp, 31.4 against 31.7, 59.2 against 55.6)
   while both are 10–16 pp off; the individual models scatter widely (pool spread 10–15 pp),
   which is why the pool abstained. B-check sees only the gap between the two means and B's
   own seed spread. Using the pool's spread instead (B-spread) makes no wrong stop anywhere
   but accepts fewer regions than the pool, and behind the pool it adds nothing
   (`solution/results_v6/instrument_wrong_stops_v6.csv`).
4. **B's extra coverage is partly run-to-run variation.** v4 B's first runs accepted 9
   regions at 10 pp; a rerun with the same seeds and settings (GPU nondeterminism only)
   accepts 7. The B in the pool and in v6 is the rerun.
5. At 5 pp the combination was no less safe on either test (4 / 0 and 21 / 0 against
   3 / 0 and 18 / 0). Choosing a rule per tolerance after seeing both tests is the kind of
   selection we avoid, so this is noted, not adopted.
6. **Fresh seeds (the plan's replication).** Five new seeds each of arms B and E (seeds
   5–9), trained with the same settings, replaced B's and E's seeds; the selected rule was
   re-run unchanged (`solution/results_v6/replication/`). Its gain on the 12 regions
   shrinks to 3 / 5 / 6 accepted at 5 / 7.5 / 10 pp (none wrong), and on other microscopes
   it again stops wrongly at 10 pp, on the same VEGA3 acquisition as before (estimate
   62.5 pp, reference 45.9; 50 accepted, 1 wrong). The pool on the same fresh seeds
   (`results_v6/replication_pool/`, a check added after the plan) accepts 3 / 4 / 5 and
   makes no wrong stop on either test. One fresh run (E, seed 6) first stopped on a
   self-check of the old v2 stop rule inside `evaluate_v3.py` (its live and table replays
   disagreed); it was rerun with `--allow-replay-mismatch`, which logs such a disagreement
   instead of stopping. The rerun logged none, and the per-view-set tables the decision
   layer reads do not depend on that check.

| Fresh seeds 5–9 for B and E | 12 regions, 5 / 7.5 / 10 pp | Cost at 10 pp | Other microscopes, 10 / 7.5 / 5 pp |
|---|---|---:|---|
| pool | 3 / 0, 4 / 0, 5 / 0 | 1.3× | 45 / 0, 27 / 0, 14 / 0 |
| pool → B-check (v6 rule) | 3 / 0, 5 / 0, 6 / 0 | 1.4× | 50 / **1**, 32 / 0, 15 / 0 |

## v7: v4 B with 25 seeds, alone and with the pool (post-hoc, plan written first)

v6 left one question: are v4 B's wrong stops seed noise that more seeds would average
out? v7 trained arm B to 25 seeds (seeds 10–24 new, 5–9 from v6, same settings;
`solution/hprc/run_v7_seeds.slurm`) and tested three ways to use them, under
`solution/V7_PLAN.md` (committed before any v7 number; `solution/combine_v7.py`, about
4 min on a CPU). **B-25**: arm B alone with 25 seeds. **pool-45**: the pool with all 25
B models (45 models). **pool → B25-check**: the v6 rule with 25 B seeds in the check.
Selection, decision layer and adoption rule are v6's.

| Rule | Training loss | 12 regions, 5 / 7.5 / 10 pp: accepted / wrong | Cost at 10 pp | Other microscopes, 10 / 7.5 / 5 pp |
|---|---:|---|---:|---|
| pool (v5) | 10.8 | 3 / 0, 4 / 0, 6 / 0 | 1.42× | 46 / 0, 29 / **1**, 18 / 0 |
| B-25 | 16.6 | 2 / 0, 4 / 0, 7 / 0 | 1.42× | 51 / **3**, 26 / **2**, 16 / **1** |
| pool-45 | 11.6 | 3 / 0, 4 / 0, 6 / 0 | 1.42× | 44 / 0, 27 / 0, 15 / 0 |
| **pool → B25-check (selected)** | **10.0** | **4 / 0, 5 / 0, 6 / 0** | 1.42× | 54 / **2**, 34 / **2**, 20 / 0 |
| v4 B, 5 seeds (reference) | – | 0 / 0, 6 / 0, 7 / 0 | 1.33× | 61 / **8**, 52 / **5**, 0 / 0 |
| pool → B-check (v6 rule, reference) | – | 4 / 0, 6 / 0, 7 / 0 | 1.50× | 60 / **3**, 39 / **1**, 21 / 0 |

1. **The selected rule is not adopted.** The training rows chose pool → B25-check (loss
   10.0 against 10.8). On the 12 regions it accepts 4 / 5 / 6 at 5 / 7.5 / 10 pp (pool:
   3 / 4 / 6), none wrong. On other microscopes it stops wrongly twice at 10 pp and twice
   at 7.5 pp (pool: 0 and 1). The plan keeps the pool unless the pick is at least as safe
   on every test, so **the v5 pool stays the recommended method**.
2. **More seeds do not remove B's errors, because they are not seed noise.** On every
   acquisition where B stops wrongly, the 25-seed mean is within 0.7 pp of the 5-seed mean
   (59.9 against 59.2 and 62.2 against 62.0, reference 45.9; 0.0 against 0.0 on a VEGA3
   overview where every B seed finds no carbide, reference 26.9). Twenty-five copies of one
   design share its bias; averaging them only shrinks the seed spread, so B-25 is surer of
   the same wrong answer. It stops wrongly on 3 of 51 accepted acquisitions at 10 pp (5
   seeds: 8 of 61) and now also on 1 of 16 at 5 pp
   (`solution/results_v7/instrument_wrong_stops_v7.csv`).
3. **Inside the pool, the extra B models sharpen the estimate but certify nothing more.**
   The 45-model pool has the best BSE-low error of any pool (5.4 pp against 8.6) and makes
   no wrong stop on either test, but it accepts the same regions as the pool on the 12 and
   slightly fewer on other microscopes (44 against 46 at 10 pp; 15 against 18 at 5 pp). Its
   other view sets are worse (BSE low + SE low 4.9 against 4.3 pp; all four 9.3 against
   6.2), and it lost the training-row selection (11.6 against 10.8).
4. **Fresh seeds (the plan's replication).** Arm B seeds 25–49 and arm E seeds 5–9
   replaced B's and E's seeds (the pool's five B models are then seeds 25–29); nothing was
   re-selected (`solution/results_v7/replication/`). The selected rule again accepts
   4 / 5 / 6 on the 12, none wrong, and again stops wrongly at 10 pp on other microscopes,
   on the same VEGA3 5 kV acquisition as in v6 (estimate 61.2 pp, reference 45.9). B-25
   stops wrongly at every tolerance. The pool and the 45-model pool make no wrong stop on
   either test. The v6 rule made none on this seed set after 3 and 1 on the two earlier
   ones: whether a rule that lets B decide stops wrongly depends on the seeds.
5. All 40 v7 runs completed; `--allow-replay-mismatch` was on for all of them (see v6,
   finding 6) and logged no mismatch.

| Fresh seeds: B 25–49, E 5–9 | 12 regions, 5 / 7.5 / 10 pp | Cost at 10 pp | Other microscopes, 10 / 7.5 / 5 pp |
|---|---|---:|---|
| pool | 3 / 0, 4 / 0, 5 / 0 | 1.33× | 45 / 0, 27 / 0, 14 / 0 |
| B-25 | 3 / 0, 4 / 0, 8 / 0 | 1.33× | 57 / **4**, 26 / **2**, 17 / **2** |
| pool-45 | 2 / 0, 4 / 0, 5 / 0 | 1.33× | 44 / 0, 26 / 0, 7 / 0 |
| pool → B25-check (v7 pick) | 4 / 0, 5 / 0, 6 / 0 | 1.42× | 53 / **1**, 36 / 0, 19 / 0 |
| v4 B, seeds 25–29 | 4 / 0, 4 / 0, 5 / 0 | 1.25× | 36 / **5**, 29 / **3**, 24 / **3** |
| pool → B-check (v6 rule) | 3 / 0, 4 / 0, 6 / 0 | 1.42× | 51 / 0, 34 / 0, 19 / 0 |

**Which is best.** Over the three seed sets now run, the rules that average every model
before deciding (the pool, the 45-model pool) made one wrong stop in all their tests
together (the pool, 7.5 pp, first seed set). Every rule that lets B decide on its own
stopped wrongly in most seed sets. Between the two pools, the 25-model pool accepts more
and won the training-row selection, so it remains the method we submit.

## v8: other ways to combine the pool, and test-time BatchNorm adaptation (post-hoc, exploratory)

Planned in `solution/V8_PLAN.md` (committed before any v8 run). Two parts.

**1. Combining the 25 fractions differently (training rows only).** `solution/screen_v8.py`
scored, with the training-row loss of v6 and v7 (no held-out or other-microscope number
computed), the median with a MAD spread, an accuracy-weighted mean of the arms (weights
from the other training specimen only) and one bias per specimen and view set:

| Estimate (training rows) | Loss | Accepted, 5 / 7.5 / 10 pp | Wrong stops |
|---|---:|---|---:|
| mean and SD (the v5 pool) | 10.8 | 2 / 8 / 13 | 1 |
| mean, bias per view set | 10.8 | 4 / 10 / 14 | 2 |
| median and MAD | 11.4 | 3 / 5 / 7 | 0 |
| median, bias per view set | 10.8 | 4 / 5 / 9 | 0 |
| accuracy-weighted mean | 10.6 | 2 / 9 / 13 | 1 |
| weighted mean, bias per view set | 10.8 | 3 / 10 / 15 | 2 |

None beats the pool by more than one abstention, so none was tested on held-out data.
The pool's own tables show why: held out AsCast, the 25 models disagree (spread 6–20 pp)
and are often wrong; held out Q980_9h_AC, their estimates are good but the bias between
specimens fitted from single-specimen calibration models (5.8 pp) caps P(good) at 0.63
for 5 pp. Both are shifts between specimens.

**2. Test-time BatchNorm adaptation.** Every BatchNorm layer re-estimates its mean and
variance from the region's own acquired images (no label, no other region, so inside the
observation replay): fully (BN-full) or mixed with the training statistics at prior
weight 16 (BN-16; Schneider et al., NeurIPS 2020). `evaluate_v3.py --bn-adapt 0,16`
records the usual and both adapted fractions from the same trained model, so the three
readings are paired. 35 new runs on Grace (`solution/hprc/run_v8_bn.slurm`): the five
arms × seeds 0–4, plus arms B and E seeds 5–9 for the replication; computed by
`solution/combine_v8.py`.

| Reading | Training loss | 12 regions, 5 / 7.5 / 10 pp | Cost at 10 pp | Other microscopes, 10 / 7.5 / 5 pp | MAE: BSE low / + SE low / all four |
|---|---:|---|---:|---|---|
| v5 pool (earlier runs, reference) | 10.8 | 3 / 0, 4 / 0, 6 / 0 | 1.42× | 46 / 0, 29 / **1**, 18 / 0 | 8.6 / 4.3 / 6.2 |
| plain (same settings, new runs) | 12.8 | 3 / 0, 3 / 0, 4 / 0 | 1.58× | 34 / 0, 21 / 0, 11 / 0 | 7.5 / 4.4 / 6.0 |
| BN-full | 13.8 | 0 / 0, 2 / **1**, 3 / 0 | 1.08× | 33 / **11**, 18 / **10**, 0 / 0 | 10.0 / 9.0 / 8.6 |
| **BN-16 (selected)** | **11.8** | 0 / 0, 3 / 0, 6 / 0 | 1.67× | 44 / **2**, 32 / **3**, 0 / 0 | **6.1 / 3.8 / 4.0** |

1. **BN-16 measures more accurately than any earlier version with two or four views**
   (3.8 pp with BSE low + SE low, 4.0 pp with all four; the pool: 4.3 and 6.2), and the
   training rows chose it (loss 11.8 against 12.8 for the same models read plainly).
2. **It is not adopted.** It certifies no region at 5 pp, accepts 9 held-out regions over
   the three tolerances against the v5 pool's 13, and stops wrongly on other microscopes
   (2 at 10 pp, 3 at 7.5 pp; mostly Nital-etched regions on the VEGA3, where it reads
   51–53 % against 62 %). Full adaptation is worse everywhere: normalising every layer by
   one image's statistics removes part of the signal being measured.
3. **Why a better measurement certifies less.** Adaptation also changes the single-
   specimen models whose errors calibrate the bias between specimens: held out
   Q980_0h_WC, the fitted bias rises from 2.5 to 4.3 pp, and held out Q980_9h_AC it falls
   only from 5.8 to 4.5, so P(good) at 5 pp stays below 0.8 in both folds (0.77, 0.75);
   held out AsCast, the models still disagree (median spread 7.9 pp). The stop rule is
   limited by what three specimens can say about a fourth, not by accuracy alone.
4. **Replication** (arms B and E seeds 5–9, nothing re-selected;
   `solution/results_v8/replication/`): the same pattern. BN-16: 0 / 3 / 6 accepted, MAE
   6.3 / 3.6 / 3.8, other microscopes 57 / **2**, 35 / **3**, 0 / 0. Plain: 3 / 4 / 5,
   39 / 0, 22 / 0, 14 / 0.
5. **Retraining is not bit-reproducible for every arm.** With identical settings and
   seeds, arm B reproduces the earlier runs exactly and arm F in 80 % of measurements,
   while the arms with the shift augmentation (C, D, E) differ by 2.7–6.4 pp per
   measurement on average (GPU nondeterminism). That is
   why the plain reading of the new runs accepts fewer regions than the v5 pool (4
   against 6 at 10 pp; 34 against 46 on other microscopes), still with no wrong stop. The
   v5 pool's coverage is one draw; its absence of wrong stops has now held for four sets
   of runs.

| Replication: B and E seeds 5–9 | 12 regions, 5 / 7.5 / 10 pp | Cost at 10 pp | Other microscopes, 10 / 7.5 / 5 pp | MAE |
|---|---|---:|---|---|
| v5 pool (v6 replication runs) | 3 / 0, 4 / 0, 5 / 0 | 1.33× | 45 / 0, 27 / 0, 14 / 0 | 8.1 / 4.0 / 6.2 |
| plain | 3 / 0, 4 / 0, 5 / 0 | 1.50× | 39 / 0, 22 / 0, 14 / 0 | 7.6 / 4.0 / 6.6 |
| BN-full | 0 / 0, 2 / **1**, 3 / 0 | 1.08× | 30 / **12**, 19 / **9**, 0 / 0 | 10.0 / 9.0 / 8.5 |
| BN-16 | 0 / 0, 3 / 0, 6 / 0 | 1.58× | 57 / **2**, 35 / **3**, 0 / 0 | 6.3 / 3.6 / 3.8 |

## v9: correcting the calibration for two training specimens (post-hoc, CPU only)

Planned in `solution/V9_PLAN.md` (committed with the code before any v9 number). The bias
between specimens is calibrated with pools trained on **one** specimen, while the
deployed pool is trained on **two**. If each specimen has an exchangeable offset δ ~ N(0,
τ0²) and a model inherits the mean offset of its training specimens, the bias variance is
τ0²(1 + 1/k) for k training specimens, so the deployed pool's is 3/4 of the calibrated
one. **pool-k** is the v5 pool with the bias SD in P(good) scaled by √(3/4) ≈ 0.87 (not
tuned; the only candidate, because training rows cannot score it: there both sides are
single-specimen pools). `solution/combine_v9.py`, results in `solution/results_v9/`.

| Test | Rule | 12 regions, 5 / 7.5 / 10 pp: accepted / wrong | Cost at 10 pp | Other microscopes, 10 / 7.5 / 5 pp |
|---|---|---|---:|---|
| v5 runs | pool | 3 / 0, 4 / 0, 6 / 0 | 1.42× | 46 / 0, 29 / **1**, 18 / 0 |
| v5 runs | pool-k | 3 / 0, 4 / 0, 6 / 0 | 1.42× | 48 / 0, 35 / **1**, 18 / 0 |
| replication A (B, E seeds 5–9) | pool | 3 / 0, 4 / 0, 5 / 0 | 1.33× | 45 / 0, 27 / 0, 14 / 0 |
| replication A | pool-k | 3 / 0, 4 / 0, 6 / 0 | 1.42× | 46 / 0, 27 / 0, 15 / 0 |
| replication B (v8 retrained runs) | pool | 3 / 0, 3 / 0, 4 / 0 | 1.58× | 34 / 0, 21 / 0, 11 / 0 |
| replication B | pool-k | 3 / 0, 4 / 0, 5 / 0 | 1.58× | 35 / 0, 25 / 0, 11 / 0 |

1. **Safe but not adopted.** pool-k adds no wrong stop anywhere (the one at 7.5 pp on
   other microscopes is the pool's own: Zeiss Gemini 10 kV, 30.0 % against 22.2 %), and
   accepts more on other microscopes and in both replications (one Q980_9h_AC region at
   10 pp each time). On the v5 runs it accepts the same 12-region set as the pool, so the
   planned rule (more held-out accepts) keeps the pool.
2. **The assumption fails where it matters** (training rows only, `assumption_check` in
   `combine_v9.json`). The model says a calibration pair's errors cancel. Held out AsCast
   and Q980_0h_WC they nearly do (sums 2.1 and −1.7 pp), but held out Q980_9h_AC the pool
   trained on Q980_0h_WC alone overestimates AsCast by 16.7 pp while the reverse errs by
   −3.3 pp. That fold's caution comes from one narrow training specimen, not from a
   symmetric offset between specimens, so a 13 % smaller bias (5.8 to 5.0 pp) cannot lift
   P(good) to 0.8 at 5 pp there.

## v10: reading the fraction from the probabilities (post-hoc, plan written first)

Planned in `solution/V10_PLAN.md` (committed with the code before any v10 run). Every
model reads a view set's fraction as the share of pixels whose TTA-averaged probability
exceeds 0.5. The soft reading, mean(p), is what arms D and F are trained on (their
area-fraction loss uses it), and it might swing less where many pixels sit near 0.5.
`evaluate_v3.py --alt-soft` records both readings from the same prediction. 35 new runs on
Grace (`solution/hprc/run_v10_soft.slurm`: the five arms × seeds 0–4, plus arms B and E
seeds 5–9 for the replication), computed by `solution/combine_v10.py`.

| Reading | Training loss | 12 regions, 5 / 7.5 / 10 pp | Cost at 10 pp | Other microscopes, 10 / 7.5 / 5 pp | MAE: BSE low / + SE low / all four |
|---|---:|---|---:|---|---|
| plain (the v5 reading, new runs) | 14.0 | 2 / 0, 4 / 0, 5 / 0 | 1.58× | 41 / 0, 26 / 0, 14 / 0 | 8.2 / 4.4 / 6.0 |
| soft, mean(p) | 14.0 | 4 / 0, 4 / 0, 5 / **1** | 1.33× | 39 / **1**, 26 / **1**, 15 / 0 | 9.3 / 4.9 / 6.1 |
| replication: plain | – | 3 / 0, 4 / 0, 5 / 0 | 1.42× | 42 / 0, 22 / 0, 12 / 0 | 7.9 / 4.1 / 6.7 |
| replication: soft | – | 4 / 0, 5 / 0, 5 / **1** | 1.33× | 40 / **2**, 27 / **1**, 17 / 0 | 9.3 / 4.7 / 6.7 |

1. **Not selected.** The training-row loss ties (14.0 each), so the plan keeps the plain
   reading. On training rows the soft reading accepts more at 7.5 pp but stops wrongly
   more often there (3 against 1).
2. **The held-out tests agree.** The soft reading certifies more regions at 5 pp (all four
   Q980_0h_WC regions against two or three) but is less accurate and stops wrongly. Every
   wrong stop, in both seed sets, is one region: Q980_0h_WC_Overview_Nital, accepted at
   10 pp with BSE low alone at 32.4 % against 21.8 %, and the same region on other
   microscopes (32–33 % against 22.2 %). The models agree on that overestimate, so their
   spread gives no warning. Thresholding at 0.5 is the safer reading.
3. **The plain reading of these runs**, another fresh retrain of the v5 pool, again makes
   no wrong stop on the 12 regions or on other microscopes, in both seed sets.

## v11: improving v4 arm B (post-hoc, plan written first)

Planned in `solution/V11_PLAN.md` (committed before any v11 run). v4 B has the lowest
BSE-low error of the arms but stops wrongly on other microscopes, from a bias its seeds
share. Candidates, 5 seeds each with the v4 decision layer: **B-shift**, B trained with the
shift pack (RandConv and scale jitter; the one cell of v4's weights × shift-pack design
never run; 10 new runs, `solution/hprc/run_v11_bshift.slurm`); **B-BN16**, B read with
test-time BatchNorm adaptation (from the v8 runs); **B-soft**, B read as mean(p) (from the
v10 runs). B retrains bit-identically, so the three are paired with the same B models.
Secondary, fixed in the plan: **pool-Bshift**, the v5 pool with B's runs replaced by
B-shift's. `solution/combine_v11.py`, results in `solution/results_v11/`.

| Rule | Training loss | 12 regions, 5 / 7.5 / 10 pp | Other microscopes, 10 / 7.5 / 5 pp | MAE: BSE low / + SE low / all four |
|---|---:|---|---|---|
| v4 B | 15.8 | 0 / 0, 6 / 0, 7 / 0 | 61 / **8**, 52 / **5**, 0 / 0 | 5.1 / 7.0 / 10.6 |
| B-shift | 9.0 | 2 / 0, 8 / 0, 9 / 0 | 82 / **4**, 68 / **2**, 19 / 0 | 5.6 / 3.8 / 23.9 |
| **B-BN16 (selected)** | **8.2** | 3 / 0, 9 / 0, 9 / 0 | 87 / **9**, 69 / **6**, 28 / **2** | 3.6 / 4.4 / 4.7 |
| B-soft | 15.4 | 2 / 0, 6 / 0, 7 / 0 | 60 / **8**, 50 / **4**, 10 / 0 | 5.0 / 6.9 / 11.0 |
| v5 pool | – | 3 / 0, 4 / 0, 6 / 0 | 46 / 0, 29 / **1**, 18 / 0 | 8.6 / 4.3 / 6.2 |
| pool-Bshift | – | 4 / 0, 4 / 0, 6 / 0 | 51 / 0, 36 / 0, 21 / **1** | 8.8 / 3.5 / 8.6 |

| Replication (seeds 5–9) | 12 regions, 5 / 7.5 / 10 pp | Other microscopes, 10 / 7.5 / 5 pp |
|---|---|---|
| v4 B | 1 / 0, 7 / 0, 9 / 0 | 56 / **4**, 41 / **3**, 0 / 0 |
| B-shift | 6 / 0, 7 / 0, 7 / 0 | 84 / **6**, 73 / **3**, 61 / **2** |
| B-BN16 | 5 / 0, 9 / 0, 11 / **1** | 98 / **11**, 68 / **3**, 32 / **1** |
| B-soft | 5 / 0, 8 / 0, 10 / **1** | 66 / **3**, 55 / **6**, 28 / **7** |
| v5 pool | 3 / 0, 4 / 0, 5 / 0 | 45 / 0, 27 / 0, 14 / 0 |
| pool-Bshift | 3 / 0, 4 / 0, 5 / 0 | 50 / 0, 29 / 0, 19 / 0 |

1. **The training rows pick B-BN16**, and on the 12 regions it is the best single arm yet:
   3 / 9 / 9 accepted, none wrong, MAE 3.6 / 4.4 / 4.7 pp. Adaptation does for B what the
   shift pack does for the other arms (B is the only pool arm trained without contrast
   randomisation); in v8 the same adaptation hurt the pool, whose other arms have it.
2. **It does not improve B by the plan's rule.** On other microscopes it stops wrongly
   more often than B at every tolerance (9 / 6 / 2 against 8 / 5 / 0), and in the
   replication it accepts AsCast_Overview_Vilella at 10 pp from BSE low alone at 46.5 %
   against 32.5 %. A single arm, however adapted, still shares one bias across its seeds.
3. **B-shift halves B's wrong stops on other microscopes** in the main test (4 / 2 / 0
   against 8 / 5 / 0) while accepting more, but not in the replication (6 / 3 / 2), and it
   is poor with all four views (23.9 pp).
4. **pool-Bshift came closest to replacing the pool.** It certifies all four Q980_0h_WC
   regions at 5 pp (the pool three), accepts more on other microscopes and makes no wrong
   stop in the replication, but it makes one at 5 pp on other microscopes (VEGA3 10 kV,
   AsCast_Overview_Nital, 36.4 % against 41.6 %), where the pool makes none. By the rule the
   v5 pool stays.

## v12: a more varied pool (post-hoc, plan written first)

Planned in `solution/V12_PLAN.md` (committed before any v12 number; CPU only, saved runs).
v5's lesson was that pooling models that fail differently makes the pool honest; v11 made
two B variants that fail differently from B, but tested only swapping B for B-shift. v12
adds them to the 25-model pool, B kept: **pool+Bshift** (30 models), **pool+BN16** (30, B
read with BatchNorm adaptation from the v8 runs) and **pool+both** (35). Selection by the
training rows; the pick had to beat the pool by more than 0.2. `solution/combine_v12.py`,
results in `solution/results_v12/`.

| Rule | Training loss | 12 regions, 5 / 7.5 / 10 pp | Other microscopes, 10 / 7.5 / 5 pp | MAE: BSE low / + SE low / all four |
|---|---:|---|---|---|
| v5 pool | 10.8 | 3 / 0, 4 / 0, 6 / 0 | 46 / 0, 29 / **1**, 18 / 0 | 8.6 / 4.3 / 6.2 |
| **pool+Bshift (selected)** | **10.4** | 4 / 0, 4 / 0, 6 / 0 | 53 / **1**, 35 / 0, 20 / 0 | 7.6 / 4.0 / 8.9 |
| pool+BN16 | 11.0 | 3 / 0, 4 / 0, 6 / 0 | 50 / 0, 34 / 0, 19 / 0 | 7.4 / 3.9 / 5.6 |
| pool+both | 11.0 | 4 / 0, 5 / 0, 6 / 0 | 59 / **3**, 38 / 0, 21 / 0 | 6.8 / 3.7 / 8.0 |

| Replication (B, B-shift, B-BN16, E seeds 5–9) | 12 regions, 5 / 7.5 / 10 pp | Other microscopes, 10 / 7.5 / 5 pp |
|---|---|---|
| v5 pool | 3 / 0, 4 / 0, 5 / 0 | 45 / 0, 27 / 0, 14 / 0 |
| pool+Bshift | 3 / 0, 4 / 0, 6 / 0 | 48 / 0, 29 / 0, 18 / 0 |
| pool+BN16 | 3 / 0, 4 / 0, 6 / 0 | 48 / 0, 28 / 0, 16 / 0 |
| pool+both | 4 / 0, 4 / 0, 6 / 0 | 51 / 0, 31 / 0, 20 / 0 |

1. **The training rows pick pool+Bshift.** It certifies all four Q980_0h_WC regions at 5 pp
   (the pool three), removes the pool's 7.5 pp wrong stop on other microscopes, accepts more
   there at every tolerance and makes no wrong stop in the replication. **It is not adopted**:
   it makes one wrong stop at 10 pp on other microscopes (Helios G4 PFIB at 20 kV,
   AsCast_Detail_Vilella, 56.7 % against 45.9 %, 0.8 pp past the tolerance), where the pool
   makes none.
2. **Adding models made the measurement better every time.** Each larger pool has a lower
   BSE-low and BSE + SE error than the pool (down to 6.8 / 3.7 pp with 35 models) and accepts
   more on other microscopes, the v5 lesson again; but the B variants lean the same way as B
   on AsCast (too high), and the 35-model pool accepts three AsCast images wrongly at 10 pp.
3. **pool+BN16 is the only v12 candidate with no wrong stop anywhere** (12 regions, other
   microscopes at every tolerance, replication), and it accepts more than the pool on other microscopes at every
   tolerance. It accepts no more of the 12 regions, and the training rows did not pick it
   (11.0 against 10.8), so by the plan it is reported, not adopted.

## v13: a model-free reinforcement-learning stop rule (post-hoc, plan written first)

Planned in `solution/V13_PLAN.md` (committed before any v13 number; CPU only, the v5 runs).
Stopping is a sequential decision: one episode is one region at one tolerance; the actions
are accept, abstain or buy a missing view; the losses are λ · cost per view, 1 per wrong
stop and 0.2 per abstention. **The submitted stop rule is already model-based
reinforcement learning**: it learns a reward model (the specimen-bias error model) and a
transition model (how the seed spread changes when a view is added) from the training rows
and plans exactly with the Bellman equation. v13 tests the model-free alternative,
**fitted Q-iteration** (batch RL) on the same training episodes: a logistic critic for
P(within tolerance) and ridge-regressed continuation values, computed backwards over the
view sets. Every training region has all view sets measured, so every action's outcome is
observed and no simulator is needed. **RL1** uses log(tol / u); **RL2** adds the cross-view
drift |f(S) − f(BSE low)| / tol. `solution/combine_v13.py`, results in `solution/results_v13/`.

| Rule | Training loss | 12 regions, 5 / 7.5 / 10 pp | Other microscopes, 10 / 7.5 / 5 pp |
|---|---:|---|---|
| **v5 pool, model-based (kept)** | **10.8** | 3 / 0, 4 / 0, 6 / 0 | 46 / 0, 29 / **1**, 18 / 0 |
| pool-RL1, model-free | 15.0 | 6 / 0, 7 / 0, 9 / 0 | 72 / **8**, 55 / **4**, 32 / **1** |
| pool-RL2, model-free | 14.2 | 6 / 0, 6 / 0, 9 / 0 | 73 / **8**, 55 / **3**, 32 / **1** |

| Replication (B and E seeds 5–9) | 12 regions, 5 / 7.5 / 10 pp | Other microscopes, 10 / 7.5 / 5 pp |
|---|---|---|
| v5 pool | 3 / 0, 4 / 0, 5 / 0 | 45 / 0, 27 / 0, 14 / 0 |
| pool-RL1 | 6 / 0, 7 / **1**, 9 / **1** | 66 / **7**, 49 / **4**, 31 / 0 |
| pool-RL2 | 6 / 0, 7 / **1**, 9 / **1** | 64 / **7**, 48 / **3**, 31 / **1** |

1. **The training rows refuse the RL rules** (loss 15.0 and 14.2 against 10.8; they stop
   wrongly on 3 training episodes per tolerance), so the pool stays.
2. **On the 12 regions the RL rules look like the best result of the project**: twice the
   pool's accepts at 5 pp (6 of 12) with no wrong stop. That is luck of the 12: in the
   replication they accept AsCast_Overview_Vilella at 10 pp at 55.5 % against 32.5 %, and on
   other microscopes they stop wrongly 8 / 4 / 1 times.
3. **The failure is the one the plan predicted.** 23 of the 24 RL wrong stops on other
   microscopes (main and replication, RL1) are AsCast, the specimen whose measurements are
   biased as a whole. A critic learned from two training specimens has no way to know that a
   new specimen can be shifted; the model-based rule carries that as the bias term τ. The
   cross-view drift (RL2) does not carry it. With three specimens, the learned model of the
   specimen bias is what makes the stop rule honest, and model-free RL throws it away.

## v14: reinforcement-learning hybrids on every measurement set (post-hoc, plan written first)

Planned in `solution/V14_PLAN.md` (committed before any v14 number; CPU only, saved runs).
v13's model-free critic stopped wrongly because it has no specimen-bias term, so v14 keeps
the model-based critic in the decision and lets RL contribute where it can. 16 candidates:
four measurement sets (v4 B, the v5 pool, v12's pool+Bshift and pool+BN16) × four stop rules:
**DP** (v5's model-based rule), **RL** (v13's fitted Q-iteration), **MIX** (the dynamic program
on the average of the model-based and model-free critics) and **HYB** (model-based accept /
abstain; RL-learned continuation values decide which view to buy). Selection by the training
rows over all 16; the pick must beat the pool by more than 0.2. `solution/combine_v14.py`,
results in `solution/results_v14/`.

| Rule | Training loss | 12 regions, 5 / 7.5 / 10 pp: accepted / wrong | Cost at 10 pp | Other microscopes, 10 / 7.5 / 5 pp |
|---|---:|---|---:|---|
| v4 B | 15.8 | 0 / 0, 6 / 0, 7 / 0 | 1.33× | 61 / 8, 52 / 5, 0 / 0 |
| v4 B + RL | 16.6 | 6 / 1, 7 / 1, 9 / 1 | 1.58× | 72 / 18, 62 / 15, 46 / 6 |
| v4 B + MIX | 15.2 | 0 / 0, 6 / 0, 7 / 0 | 1.42× | 68 / 13, 57 / 6, 2 / 2 |
| v4 B + HYB | 15.4 | 0 / 0, 7 / 0, 7 / 0 | 1.33× | 62 / 8, 54 / 6, 0 / 0 |
| pool | 10.8 | 3 / 0, 4 / 0, 6 / 0 | 1.42× | 46 / 0, 29 / 1, 18 / 0 |
| pool + RL | 14.2 | 6 / 0, 6 / 0, 9 / 0 | 1.42× | 73 / 8, 55 / 3, 32 / 1 |
| pool + MIX | 11.8 | 3 / 0, 6 / 0, 6 / 0 | 1.33× | 54 / 2, 38 / 1, 20 / 0 |
| pool + HYB | 13.0 | 3 / 0, 4 / 0, 6 / 0 | 1.33× | 47 / 0, 34 / 0, 21 / 0 |
| pool+Bshift | 10.4 | 4 / 0, 4 / 0, 6 / 0 | 1.42× | 53 / 1, 35 / 0, 20 / 0 |
| pool+Bshift + RL | 14.0 | 5 / 0, 7 / 0, 9 / 0 | 1.42× | 81 / 7, 62 / 5, 41 / 2 |
| pool+Bshift + MIX | 12.6 | 4 / 0, 6 / 0, 6 / 0 | 1.33× | 65 / 5, 44 / 1, 24 / 0 |
| pool+Bshift + HYB | 11.6 | 4 / 0, 4 / 0, 6 / 0 | 1.33× | 52 / 1, 36 / 0, 22 / 0 |
| pool+BN16 | 11.0 | 3 / 0, 4 / 0, 6 / 0 | 1.33× | 50 / 0, 34 / 0, 19 / 0 |
| pool+BN16 + RL | 13.8 | 6 / 0, 8 / 1, 10 / 1 | 1.42× | 76 / 9, 59 / 7, 35 / 1 |
| pool+BN16 + MIX | 12.8 | 4 / 0, 6 / 0, 7 / 0 | 1.42× | 61 / 4, 43 / 0, 22 / 0 |
| pool+BN16 + HYB | 12.4 | 3 / 0, 5 / 0, 6 / 0 | 1.33× | 52 / 0, 40 / 0, 22 / 0 |

| Replication (B, B-shift, B-BN16, E seeds 5–9) | Training loss | 12 regions, 5 / 7.5 / 10 pp: accepted / wrong | Cost at 10 pp | Other microscopes, 10 / 7.5 / 5 pp |
|---|---:|---|---:|---|
| v4 B | – | 1 / 0, 7 / 0, 9 / 0 | 1.25× | 56 / 4, 41 / 3, 0 / 0 |
| v4 B + RL | – | 4 / 1, 7 / 0, 8 / 0 | 1.33× | 57 / 8, 44 / 6, 29 / 5 |
| v4 B + MIX | – | 4 / 0, 7 / 0, 8 / 0 | 1.25× | 51 / 5, 41 / 3, 19 / 0 |
| v4 B + HYB | – | 0 / 0, 7 / 0, 8 / 0 | 1.25× | 52 / 5, 42 / 4, 0 / 0 |
| pool | – | 3 / 0, 4 / 0, 5 / 0 | 1.33× | 45 / 0, 27 / 0, 14 / 0 |
| pool + RL | – | 6 / 0, 7 / 1, 9 / 1 | 1.42× | 64 / 7, 48 / 3, 31 / 1 |
| pool + MIX | – | 3 / 0, 5 / 0, 6 / 0 | 1.42× | 50 / 1, 36 / 0, 20 / 0 |
| pool + HYB | – | 3 / 0, 4 / 0, 5 / 0 | 1.33× | 42 / 0, 29 / 0, 17 / 0 |
| pool+Bshift | – | 3 / 0, 4 / 0, 6 / 0 | 1.42× | 48 / 0, 29 / 0, 18 / 0 |
| pool+Bshift + RL | – | 5 / 1, 7 / 1, 9 / 1 | 1.42× | 73 / 7, 55 / 5, 38 / 2 |
| pool+Bshift + MIX | – | 4 / 0, 4 / 0, 7 / 0 | 1.42× | 59 / 3, 47 / 0, 21 / 0 |
| pool+Bshift + HYB | – | 3 / 0, 4 / 0, 5 / 0 | 1.33× | 46 / 0, 31 / 0, 19 / 0 |
| pool+BN16 | – | 3 / 0, 4 / 0, 6 / 0 | 1.42× | 48 / 0, 28 / 0, 16 / 0 |
| pool+BN16 + RL | – | 6 / 0, 7 / 0, 9 / 1 | 1.42× | 69 / 8, 53 / 6, 32 / 1 |
| pool+BN16 + MIX | – | 4 / 0, 5 / 0, 6 / 0 | 1.42× | 51 / 1, 39 / 0, 21 / 0 |
| pool+BN16 + HYB | – | 3 / 0, 4 / 0, 5 / 0 | 1.33× | 45 / 0, 30 / 0, 20 / 0 |

1. **The training rows pick pool+Bshift with DP**, v12's pick (loss 10.4), and it fails the
   rule as in v12 (one 10 pp wrong stop on other microscopes). **The v5 pool stays.**
2. **Model-free RL stops wrongly on every measurement set** (7–18 wrong stops at 10 pp on
   other microscopes), and **MIX inherits it** (2–13): averaging in a critic without the bias
   term brings its overconfidence along, even where MIX accepts more of the 12 (pool+BN16 MIX:
   4 / 6 / 7).
3. **HYB is safe on the pools.** Keeping the model-based accept decision and letting RL choose
   the views gives no wrong stop on the 12 regions or in the replication for any pool, and one
   on other microscopes in all pool tests (pool+Bshift, 10 pp).
4. **pool+BN16 with HYB is the one candidate that beats the v5 pool on every test**: one more
   region accepted (Q980_9h_AC_Detail_Vilella at 7.5 pp), no wrong stop on the 12, none on
   other microscopes (52 / 0, 40 / 0, 22 / 0 against 46 / 0, 29 / 1, 18 / 0) and none in the
   replication. **It is not adopted**: the training rows, the only evidence available before
   the tests, scored it worse than the pool (12.4 against 10.8; it stopped wrongly on 4
   training episodes, the pool on 1), and with 16 candidates one can pass the tests by luck. It
   is the candidate a new specimen should test first.
5. **v4 B gains nothing from RL**: every stop rule on B stops wrongly on other microscopes,
   because B's error is a bias its models share.

## v15: RL stop rules with ten times more training episodes (post-hoc, plan written first)

Planned in `solution/V15_PLAN.md` (committed with its code before any v15 run; new GPU runs,
then CPU). Every stop rule so far was fitted and selected on 8 episodes per fold: the 4
starter regions of each training specimen, measured by a model trained on the other one.
v15 lets those same calibration models also measure the other training specimen's images
from other microscopes and voltages (`evaluate_v3.py --cs-extras`, off by default), which
adds 89–91 episodes per fold; the held-out specimen stays test-only. 35 new runs (the five
v5 arms, seeds 0–4; B and E seeds 5–9 for the replication). 8 candidates: the pool and
pool+BN16 × **DP** (v5's rule), **HYB** (v14), **HYBx** (HYB with its continuation values fitted
on all episodes) and **RLx** (v13's model-free critic and continuation, fitted on all
episodes); the model-based critic keeps its starter-only fit. Selection by the training loss
over all 298 episodes; the pick must beat pool DP by more than 0.2. `solution/combine_v15.py`,
results in `solution/results_v15/`.

| Rule | Training loss (starter / extras) | 12 regions, 5 / 7.5 / 10 pp: accepted / wrong | Cost at 10 pp | Other microscopes, 10 / 7.5 / 5 pp |
|---|---:|---|---:|---|
| **v5 pool, v5 runs (kept)** | – | 3 / 0, 4 / 0, 6 / 0 | 1.42× | 46 / 0, 29 / **1**, 18 / 0 |
| pool | 159.4 (12.0 / 147.4) | 3 / 0, 4 / 0, 4 / 0 | 1.5× | 37 / 0, 24 / 0, 14 / 0 |
| pool + HYB | 168.2 (15.2 / 153.0) | 3 / 0, 4 / 0, 4 / 0 | 1.42× | 36 / 0, 25 / 0, 15 / 0 |
| pool + HYBx | 169.6 (15.0 / 154.6) | 3 / 0, 4 / 0, 4 / 0 | 1.42× | 35 / 0, 24 / 0, 16 / 0 |
| **pool + RLx (pick)** | **150.4** (11.4 / 139.0) | 4 / 0, 5 / 0, 6 / **1** | 1.42× | 54 / **4**, 35 / **2**, 19 / 0 |
| pool+BN16 | 153.4 (10.8 / 142.6) | 3 / 0, 4 / 0, 4 / 0 | 1.58× | 37 / 0, 27 / **1**, 14 / 0 |
| pool+BN16 + HYB | 158.6 (12.0 / 146.6) | 3 / 0, 4 / 0, 4 / 0 | 1.42× | 37 / 0, 29 / **1**, 17 / 0 |
| pool+BN16 + HYBx | 161.2 (12.0 / 149.2) | 3 / 0, 4 / 0, 4 / 0 | 1.42× | 36 / 0, 26 / 0, 16 / 0 |
| pool+BN16 + RLx | 154.6 (11.0 / 143.6) | 4 / 0, 5 / 0, 7 / 0 | 1.5× | 59 / **3**, 39 / **4**, 21 / **1** |

| Replication (B and E seeds 5–9) | 12 regions, 5 / 7.5 / 10 pp: accepted / wrong | Cost at 10 pp | Other microscopes, 10 / 7.5 / 5 pp |
|---|---|---:|---|
| pool | 2 / 0, 4 / 0, 5 / 0 | 1.42× | 37 / 0, 24 / 0, 13 / 0 |
| pool + HYB | 2 / 0, 4 / 0, 5 / 0 | 1.33× | 34 / 0, 27 / 0, 16 / 0 |
| pool + HYBx | 2 / 0, 4 / 0, 5 / 0 | 1.33× | 32 / 0, 24 / 0, 15 / 0 |
| pool + RLx | 4 / 0, 5 / 0, 8 / 0 | 1.5× | 56 / **4**, 41 / **2**, 25 / 0 |
| pool+BN16 | 2 / 0, 4 / 0, 5 / 0 | 1.42× | 40 / 0, 26 / 0, 15 / 0 |
| pool+BN16 + HYB | 2 / 0, 4 / 0, 5 / 0 | 1.33× | 38 / 0, 29 / 0, 17 / 0 |
| pool+BN16 + HYBx | 2 / 0, 4 / 0, 5 / 0 | 1.33× | 36 / 0, 26 / 0, 16 / 0 |
| pool+BN16 + RLx | 4 / 0, 5 / 0, 9 / **1** | 1.5× | 63 / **4**, 43 / **3**, 24 / 0 |

1. **The plumbing holds.** Arm B's held-out fractions equal v4 B's exactly (largest difference
   0.0). C, D and E retrain with drift; pool DP on the new runs accepts 3 / 4 / 4 of the 12
   (v5's runs: 3 / 4 / 6) and makes no wrong stop anywhere, replication included. The pool's
   safety reproduces; its 6 of 12 at 10 pp is the high end of what retraining gives.
2. **With ten times the episodes, the training rows pick model-free RL for the first time**
   (pool + RLx, 150.4 against the pool's 159.4). On the training episodes it accepts more (163
   against 131 at 10 pp) for a few more wrong stops (20 against 16).
3. **It fails the rule.** On the 12 regions it accepts AsCast_Overview_Nital at 10 pp at 51.5 %
   against 41.1 %, and on other microscopes it stops wrongly 4 and 2 times at 10 and 7.5 pp
   (v5 pool: 0 and 1); the replication repeats it (56 / 4, 41 / 2). **The v5 pool stays.**
4. **More episodes halve the model-free errors but do not remove them.** v13's RL2 stopped
   wrongly 8 and 3 times on other microscopes, RLx 4 and 2. All 12 of RLx's wrong stops there
   (main and replication) are AsCast, as in v13. The new episodes are more images of the same
   two training specimens; the bias of a new specimen is not in them. More specimens would
   teach it; more images do not.
5. **The hybrids stay safe and gain nothing.** HYB and HYBx make no wrong stop on the 12 regions
   or in the replication but accept no more than DP; fitting the continuation on ten times the
   episodes (HYBx) changes nothing. v14's candidate, pool+BN16 with HYB, no longer beats the
   pool on the new runs (3 / 4 / 4 on the 12; one 7.5 pp wrong stop on other microscopes, 37 / 0,
   29 / 1, 17 / 0): its v14 result was partly luck of the runs, which supports not adopting it.
6. Four of the 35 runs (C seeds 1 and 4, D seeds 0 and 3) hit the 70-minute limit while all
   35 ran at once; they were rerun unchanged (35 minutes each). A preliminary analysis of the
   21 finished models (`--drop`, added after the timeouts; `results_v15/prelim21/`) gave the
   same pick and the same failure (pool + RLx: 5 / 0, 5 / 0, 6 / 0 on the 12; 51 / 4, 31 / 2,
   22 / 0 on other microscopes).

## Honesty notes

- v1 is the pre-registered method; its result is negative and is reported unchanged.
- v2 was designed after looking at v1's held-out errors and images. The BSE inversion
  came from seeing v1 label etched boundaries as carbide in AsCast, and the two-source
  calibration from seeing that v1's training signals ranked held-out errors poorly. No
  held-out *label* is used for training or calibration in any fold, but the design
  choices saw the test set. v2 and the early-abstention rule are therefore post-hoc
  and would need a fresh specimen to confirm.
- A first explanation for the inversion ("BSE contrast flips between specimens") was
  checked and is wrong: carbide is darker than the matrix in BSE in all 12 regions
  (mean normalized difference −0.18 to −0.34). The inversion is an augmentation choice.
- Three specimens and 12 regions are very little. One region changes coverage by 0.08.
- The reference masks are approximate. Cost is the starter's dwell × pixels proxy, not
  instrument time or dose.
- v2 IoU is computed at half resolution, so it is not comparable with v1 IoU.
- The follow-up checks (seeds, v3, ensemble) are post-hoc too. One change was made to
  the v3 plan before any v3 result existed. The first data preparation rescaled the
  other microscopes' images by their metadata pixel size; that was removed once the
  frames turned out to be registered. A v3 job started on the first data was cancelled
  before it produced results (see the amendment in `V3_PLAN.md`).
- v4 is post-hoc as well. Its arms, the selection rule and the decision-layer defaults
  were committed before any v4 run; the decision layer was built on the v2 ensemble,
  whose held-out numbers were known, and two changes made then are listed in
  `V4_PLAN.md`. The decision rule replays from per-view-set tables and reads only the
  views already bought.
- v5 is post-hoc. Its arms, candidates, per-fold selection rule and defaults were
  committed before any v5 run, and the plausibility guard before any v5 result (after
  the frozen-v4 tests). Before that commit, a code test of `combine_v5.py` printed v4-run
  numbers for pool(B, C) and the switch (see the plan's disclosure). The recommended pool
  is **not** what the planned rule picked: it was chosen after seeing every candidate's
  held-out and new-microscope results, so the new-microscope test no longer counts as an
  independent check of it. The leave-one-arm-out pools are exploratory.
- v6 is post-hoc: designed after the v4 B and v5 results were seen. Its candidates,
  selection rule, decision rule and replication were committed (`V6_PLAN.md`) before
  `combine_v6.py` was written or run; nothing was changed after its first output. The
  diagnosis of its wrong stops was made afterwards and changed no rule.
- v7 is post-hoc: designed after the v6 results were seen. Its candidates, seed sets,
  selection rule, replication and adoption rule were committed (`V7_PLAN.md`) before any
  v7 number. Before the v7 runs finished, a code check ran `combine_v7.py` with B limited
  to seeds 0–4 and reproduced the committed v6 numbers; it computed no v7 number. Nothing
  was changed after the first v7 output. The diagnosis in finding 2 was made afterwards.
- v8 is post-hoc and exploratory. The combining screen (`screen_v8.py`) was run on training
  rows before the plan was written; it computes no held-out number. The BatchNorm
  conditions, prior weight 16, selection, replication and adoption rule were committed
  (`V8_PLAN.md`, with the code) before any v8 run. A code check ran `combine_v8.py` on the
  v5 runs (which have no adapted readings) and reproduced the v5 pool; it computed no v8
  number. The diagnoses in findings 3 and 5 were made afterwards.
- v9 is post-hoc: the idea came from the v5–v8 diagnosis of the Q980_9h_AC fold. The factor
  √(3/4) follows from the stated model and was fixed with the code before any v9 number;
  no other factor was computed.
- v10 is post-hoc: the plan and code were committed before any v10 run. A code check ran
  `combine_v10.py` on the v8 runs (which have no soft reading) and reproduced v8's plain
  pool; it computed no v10 number. The diagnosis in finding 2 was made afterwards.
- v11 is post-hoc: the plan was committed before the B-shift runs. A code check with every
  candidate pointed at the plain B runs reproduced v4 B and the v5 pool and computed no
  v11 number. The first real run of `combine_v11.py` stopped on a file check that wrongly
  included the temporary reading copies; it was fixed before any number was produced.
- v12 is post-hoc and uses only saved runs. Its candidates were chosen after the v11 results
  (which showed pool-Bshift close to the pool), and that is why they exist; the plan and code
  were committed before v12 computed anything, and the pool reproduced v5's numbers.
- v13 is post-hoc and uses only saved runs; the plan, code and a synthetic unit test (no
  real data) were committed before any v13 number, and the pool reproduced v5's numbers.
  The critic's settings (L2 logistic C = 1, ridge α = 1, the two feature sets) were fixed in
  the plan and not tuned.
- v14 is post-hoc and uses only saved runs; the plan, code and a synthetic smoke test were
  committed before any v14 number, and the pool, the v12 sets and v4 B reproduced their
  earlier numbers. With 16 candidates, a candidate passing every test (pool+BN16 with HYB) is
  weaker evidence than one pass would be with a single candidate; it is reported, not used.
- v15 is post-hoc and uses 35 new runs; the plan and code were committed before them (a
  30-iteration smoke run only checked the new file's format), and arm B reproduced v4 B
  exactly. Four runs timed out and were rerun unchanged; the preliminary 21-model analysis
  (`--drop`, added after the timeouts) is kept in `results_v15/prelim21/`.
- The DINOv2 transformer stands in for an SEM foundation model (Ahmed et al. 2026) whose
  weights are not public; its pretraining images are natural photographs, not SEM.
- Real instrument time is not recorded in the dataset (PNG images; metadata gives
  dwell). Costs use dwell × pixels; the overhead test shows the decisions are stable
  up to 1 s per image.
- The equal-budget random control in `summary.json` of v1–v3 shuffles all-four-view plans
  and is degenerate (all 20 seeds equal). `controls_v4.py` replaces it with partial-budget
  random upgrades.
- The training mean is quoted as the starter's 14.26 pp; v2's own table shows 14.29 pp
  because it averages half-resolution labels.

## Reproduce

Python 3.10+. Runs on an 8 GB laptop: v1 took 87 min on CPU, v2 106 min on an Apple
M1 GPU (MPS; CUDA or CPU also work, CPU is slower).

```bash
git clone https://github.com/hendrosetyawan/michack3-know-when-to-stop.git
cd michack3-know-when-to-stop
git clone https://github.com/DL4EM/michack3-reliable-sem.git starter
git -C starter checkout 9521d94
python -m pip install -r requirements.txt
(cd starter && PYTHONPATH=src python scripts/download_data.py)   # ~290 MiB
cd solution
python evaluate.py          # v1 -> results/
python evaluate_v2.py       # v2 -> results_v2/
python stop_rules_v2.py     # post-hoc stop rules on the saved v2 tables
python make_figures.py              # figures for v1
python make_figures.py results_v2   # figures for v2
```

The code expects the starter clone in `starter/` next to `solution/`.

Follow-up checks (GPU recommended; the full archive is 4.3 GB):

```bash
cd solution
curl -L -o HCCI.zip "https://zenodo.org/api/records/21931379/files/HCCI%20Dataset%20.zip/content"
python prepare_full.py HCCI.zip extras            # 137 extra regions, checks registration
for s in 0 1 2 3 4; do
  python evaluate_v3.py --variant v2 --seed $s --out results_v3/runs/v2_s$s
  python evaluate_v3.py --variant v3 --seed $s --extras extras --out results_v3/runs/v3_s$s
done
python aggregate_v3.py results_v3/runs results_v3  # seed mean ± SD and the ensembles
```

v4 (GPU; weights from huggingface.co/jstuckner, MIT licence):

```bash
cd solution
curl -L -o resnet50_micronet.pth https://huggingface.co/jstuckner/microscopy-resnet50-micronet/resolve/main/resnet50_micronet_weights.pth
for s in 0 1 2 3 4; do
  python evaluate_v3.py --variant v2 --seed $s --arch resnet50 --weights resnet50_micronet.pth --shift --out results_v4/runs/v4C_s$s
done
python decision_v4.py results_v4/runs/v4C_s[0-4] --out results_v4/decision_v4C_ensemble --tag v4C
python controls_v4.py results_v4/runs/v4C_s[0-4] --out results_v4/controls_v4C_ensemble
python table_v4.py
```

Frozen-v4 tests and v5 (GPU; DINOv2 weights from dl.fbaipublicfiles.com, Apache-2.0).
Each run trains as above and also measures the held-out specimen on the other
microscopes (`--test-extras`, the `prepare_full.py` output):

```bash
cd solution
curl -L -o dinov2_vitb14_pretrain.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth
for s in 0 1 2 3 4; do
  X="--variant v2 --seed $s --test-extras extras"
  python evaluate_v3.py $X --arch resnet50 --weights resnet50_imagenet-micronet.pth --out results_v4/instrument_runs/inst_v4B_s$s
  python evaluate_v3.py $X --arch resnet50 --weights resnet50_micronet.pth --shift --out results_v4/instrument_runs/inst_v4C_s$s
  python evaluate_v3.py $X --arch resnet50 --weights resnet50_micronet.pth --shift --frac-w 2 --out results_v5/runs/v5D_s$s
  python evaluate_v3.py $X --arch vitb14 --weights dinov2_vitb14_pretrain.pth --shift --out results_v5/runs/v5E_s$s
  python evaluate_v3.py $X --arch resnet50 --weights resnet50_imagenet-micronet.pth --frac-w 2 --out results_v5/runs/v5F_s$s
done
python instruments_v4.py results_v4/instrument_runs/inst_v4C_s[0-4] --out results_v4/instruments --tag C
python cost_sensitivity_v4.py results_v4/runs/v4C_s[0-4] --out results_v4/cost_sensitivity
python combine_v5.py --runs results_v5/runs results_v4/instrument_runs --out results_v5
# fresh seeds for v6 and v7: the inst_v4B and v5E commands above with --seed 5 to 49 and
# --out results_v6/fresh_runs/... (B and E, seeds 5-9) or results_v7/fresh_runs/... (B, 10-49)
python combine_v6.py --out results_v6        # v6: v4 B with the pool (CPU, about 4 min)
python combine_v6.py --out results_v6/replication --seeds-b 5-9 --seeds-e 5-9 \
    --extra-roots results_v6/fresh_runs --only "pool -> B-check"   # fresh-seed replication
python combine_v6.py --out results_v6/replication_pool --seeds-b 5-9 --seeds-e 5-9 \
    --extra-roots results_v6/fresh_runs --only pool
python combine_v7.py --out results_v7        # v7: v4 B with 25 seeds (CPU, about 4 min)
python combine_v7.py --out results_v7/replication --seeds-b 25-49 --seeds-e 5-9 --replication
python screen_v8.py --out results_v8        # v8 screen: training rows only
# v8 runs: the five v5 arm commands above with --bn-adapt 0,16 --out results_v8/runs/v8bn_<arm>_s<seed>
python combine_v8.py --out results_v8        # v8: test-time BatchNorm adaptation (CPU, about 5 min)
python combine_v8.py --out results_v8/replication --seeds-be 5-9 --replication
python combine_v9.py --out results_v9        # v9: calibration for two training specimens (CPU)
# v10 runs: the five v5 arm commands above with --alt-soft --out results_v10/runs/v10soft_<arm>_s<seed>
python combine_v10.py --out results_v10      # v10: soft fraction mean(p) (CPU, about 5 min)
python combine_v10.py --out results_v10/replication --seeds-be 5-9 --replication
# v11 runs: the inst_v4B command above with --shift --out results_v11/runs/v11bshift_s<seed>, seeds 0-9
python combine_v11.py --out results_v11      # v11: improved v4 B and pool-Bshift (CPU)
python combine_v11.py --out results_v11/replication --seeds 5-9 --replication
python combine_v12.py --out results_v12      # v12: the pool with the v11 B variants added (CPU)
python combine_v12.py --out results_v12/replication --seeds 5-9 --replication
python combine_v13.py --out results_v13      # v13: model-free RL stop rule vs the pool's (CPU)
python combine_v13.py --out results_v13/replication --seeds 5-9 --replication
python combine_v14.py --out results_v14      # v14: 4 measurement sets x DP / RL / MIX / HYB (CPU)
python combine_v14.py --out results_v14/replication --seeds 5-9 --replication
# v15 runs (hprc/run_v15_cx.slurm): the five v5 arm commands above with --cs-extras (B also
# --bn-adapt 16) --out results_v15/runs/v15cx_<arm>_s<seed>; seeds 0-4, B and E also 5-9
python combine_v15.py --out results_v15      # v15: RL with 10x training episodes (CPU, about 2 min)
python combine_v15.py --out results_v15/replication --seeds 5-9 --replication
python pool_robustness_v5.py --runs results_v5/runs results_v4/instrument_runs --out results_v5
POOL="results_v4/instrument_runs/inst_v4[BC]_s[0-4] results_v5/runs/v5[DEF]_s[0-4]"
python decision_v4.py $POOL --out results_v5/pool --tag v5pool
python controls_v4.py $POOL --out results_v5/pool
python figure_v5.py
python decision_v4.py results_v3/runs/v3_s[0-4] --out results_v5/compare/decision_v3_ensemble --tag v3
python compare_versions.py   # every version against the ideal
```

`solution/hprc/` has the Slurm scripts used on a GPU cluster (`run_v4.slurm`,
`run_v4_instruments.slurm` and `run_v5.slurm` run the arms as array jobs). Set the
account and the Python environment in them before use.

## Files

| File | Purpose |
|---|---|
| `solution/know_when_to_stop.py` | v1 measurement, bound, calibration and stop rule |
| `solution/evaluate.py` | v1 evaluation over the three folds, controls, outputs |
| `solution/v2_unet.py` | v2 U-Net, augmentation, novelty, calibration, stop rule |
| `solution/evaluate_v2.py` | v2 evaluation (same protocol and outputs) |
| `solution/stop_rules_v2.py` | post-hoc early-abstention and one-standard-error rules |
| `solution/make_figures.py` | error–cost, error–coverage, bound–error and example figures |
| `solution/V3_PLAN.md` | plan for the follow-up checks, written before the runs |
| `solution/prepare_full.py` | full HCCI archive → extra training regions for v3 |
| `solution/evaluate_v3.py` | one seed of v2 or v3 (same protocol and outputs as v2) |
| `solution/aggregate_v3.py` | seed mean ± SD, ensembles, per-region table |
| `solution/hprc/` | Slurm job scripts for the follow-up checks |
| `solution/V4_PLAN.md` | v4 arms, selection rule and decision-layer defaults, written before the runs |
| `solution/v4_encoders.py` | MicroNet-pretrained ResNet-50 U-Net, RandConv and rescaling |
| `solution/decision_v4.py` | specimen-aware error model, exact dynamic program, conformal checks |
| `solution/controls_v4.py` | equal-budget random and informed upgrade controls |
| `solution/table_v4.py` | per-arm table (`results_v4/table_v4.md`) |
| `solution/V4_INSTRUMENT_PLAN.md` | frozen-v4 tests (other microscopes, acquisition overhead), written before the runs |
| `solution/instruments_v4.py` | decision layer on the other microscopes' acquisitions |
| `solution/cost_sensitivity_v4.py` | decisions with 0–10 s of overhead per image |
| `solution/V5_PLAN.md` | v5 arms, candidates, selection rule and the guard amendment, written before the runs |
| `solution/v5_models.py` | DINOv2 ViT-B/14 encoder in the v4 U-Net decoder |
| `solution/combine_v5.py` | v5 candidates, per-fold selection, decision layer, controls, instrument test |
| `solution/V6_PLAN.md` | v6 candidates (v4 B with the pool), selection rule, replication, written before any v6 number |
| `solution/combine_v6.py` | v6 candidates, training-row selection, held-out and instrument tests (`results_v6/`) |
| `solution/hprc/run_v6_seeds.slurm` | fresh seeds 5–9 of arms B and E for the v6 replication |
| `solution/V7_PLAN.md` | v7 candidates (v4 B with 25 seeds, alone and with the pool), selection, replication, written before any v7 number |
| `solution/combine_v7.py` | v7 candidates, training-row selection, held-out and instrument tests (`results_v7/`) |
| `solution/hprc/run_v7_seeds.slurm` | arm B seeds 10–24 (v7) and 25–49 (v7 replication) |
| `solution/V8_PLAN.md` | v8 conditions (test-time BatchNorm adaptation), selection, replication, written before any v8 run |
| `solution/screen_v8.py` | v8 screen: other ways to combine the 25 fractions, training rows only (`results_v8/screen_v8.json`) |
| `solution/combine_v8.py` | v8 readings, training-row selection, held-out and instrument tests (`results_v8/`) |
| `solution/hprc/run_v8_bn.slurm` | the five arms with `--bn-adapt 0,16` (seeds 0–4; B and E 5–9 for the replication) |
| `solution/V9_PLAN.md` | v9 calibration correction for two training specimens, written before any v9 number |
| `solution/combine_v9.py` | v9 pool-k on the v5 runs and two replications, with the assumption check (`results_v9/`) |
| `solution/V10_PLAN.md` | v10 soft fraction mean(p) against the thresholded mask, written before any v10 run |
| `solution/combine_v10.py` | v10 readings, training-row selection, held-out and instrument tests (`results_v10/`) |
| `solution/hprc/run_v10_soft.slurm` | the five arms with `--alt-soft` (seeds 0–4; B and E 5–9 for the replication) |
| `solution/V11_PLAN.md` | v11 candidates for improving v4 B, selection and the pool-Bshift check, written before any v11 run |
| `solution/combine_v11.py` | v11 B-family selection, held-out and instrument tests, pool-Bshift (`results_v11/`) |
| `solution/hprc/run_v11_bshift.slurm` | arm B with the shift pack, seeds 0–9 |
| `solution/V12_PLAN.md` | v12 candidates (the pool with B-shift and/or B-BN16 added), selection and adoption, written before any v12 number |
| `solution/combine_v12.py` | v12 selection, held-out and instrument tests (`results_v12/`) |
| `solution/V13_PLAN.md` | v13 model-free RL stop rule (fitted Q-iteration), selection and adoption, written before any v13 number |
| `solution/combine_v13.py` | v13 fitted Q-iteration stop rule and its tests (`results_v13/`) |
| `solution/V14_PLAN.md` | v14 candidates (4 measurement sets × DP / RL / MIX / HYB), selection and adoption, written before any v14 number |
| `solution/combine_v14.py` | v14 hybrid stop rules and their tests (`results_v14/`) |
| `solution/V15_PLAN.md` | v15 extra training episodes (`--cs-extras`), candidates (2 measurement sets × DP / HYB / HYBx / RLx), selection and adoption, written before any v15 run |
| `solution/combine_v15.py` | v15 stop rules on starter + extra episodes and their tests (`results_v15/`) |
| `solution/hprc/run_v15_cx.slurm` | the five v5 arms with `--cs-extras`, seeds 0–4, B and E 5–9 |
| `solution/pool_robustness_v5.py` | leave-one-arm-out pools (exploratory) |
| `solution/figure_v5.py` | v5 error–cost and new-microscope figures |
| `solution/compare_versions.py` | every version against the ideal and an oracle (`results_v5/compare/`) |
| `solution/decision_trace.ipynb` | replays the decision trace and the error–cost plot (CPU) |
| `solution/results*/` | `summary.json`, `roi_results.csv`, per-view-set tables, figures |
| `solution/results_v4/` | per-seed runs of arms A–C, decision layer and controls per arm |
| `solution/results_v4/instrument_runs/`, `instruments/`, `cost_sensitivity/` | frozen-v4 test runs (B, C) and results (`instruments/RESULTS.md`) |
| `solution/results_v5/` | v5 runs (D, E, F), `combine_v5.json`, `candidates_v5.md`, the pool's decision layer and controls (`pool/`), figures |
| `solution/results_v3/` | `table_v3.md`, `summary_v3.json`, `per_region_v2_v3.csv`, one folder and log per seed run |

## Data and licences

Data: HCCI SEM dataset v1, Zenodo record 21931379 (Bachmann, Stiefel, Müller,
Mücklich), CC BY 4.0, via the starter's 48-image subset and central 1024 × 1024 crop;
the v3 check and the frozen-model tests also read the other images of the original
archive.
No image or label files are stored in this repository; the example figures show
crops of the dataset images under the same licence. Starter code:
DL4EM/michack3-reliable-sem (MIT), used unmodified as a dependency.

Pretrained encoder weights: MicroNet ResNet-50 models from NASA's
pretrained-microscopy-models (Stuckner, Harder & Smith, npj Comput Mater 2022), MIT
licence, downloaded from huggingface.co/jstuckner; DINOv2 ViT-B/14 (Oquab et al., TMLR
2024), Apache-2.0, from dl.fbaipublicfiles.com; neither is stored here.

Code in this repository: MIT licence, see `LICENSE`.

AI assistance: this project was developed with Claude Code (Anthropic), an AI coding
assistant, which helped write the code, run the experiments and draft the documents
under the author's direction.
