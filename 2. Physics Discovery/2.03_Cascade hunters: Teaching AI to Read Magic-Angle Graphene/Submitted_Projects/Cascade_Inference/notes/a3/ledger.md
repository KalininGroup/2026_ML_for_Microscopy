# A3 ledger of training, exploratory and failed jobs outside the runner (append-only)

Common fields unless stated: owner a3; data revision `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`; lock SHA-256
`49076b577022edcd26ab0c19927475c5fa533cfce9039e9b3201ef892fd1b7c9`; CPU mask 4,14; single-thread BLAS via env.sh.
Wall time and peak RSS come from `/usr/bin/time` in the ignored wrapper `scratch/a3/timed.sh`.

## E1 · 5ff950cdbda145e1b7be50360bfd6107 · theory exploration

- Plan (written 2026-12-17T08:36:17Z, before computing): exploratory, theory only. Hypothesis: clean nominal
  renders show resolvable low-energy ridges, resets near integer fillings and pinned windows whose geometry
  varies with (theta, eps, r). Purpose: choose extraction support and thresholds. No training, tune, dev or blind
  data. Comparator: none. Command `.venv/bin/python approaches/a3/explore_theory.py`. Seeds: none (deterministic).
  Git SHA: commit containing `approaches/a3/explore_theory.py` (recorded below).
- Git SHA `9fab03d8fad69fb63d359f0e61318f4ef08fa6e3`. Status complete, 4.4 s wall, < 190 MiB.
- Result (descriptive, theory only): 86 cascades; theta 1.00-1.10 step 0.02; r=0.8 has eps 4-10 step 1 (7 values),
  r=0.7/0.9 have eps {4,6,8,10}; (1.10, 0.7) absent. Energy grid -300..300 meV step 0.25; nu grid step 0.1,
  mirrored to |nu| <= 3.7-4.0 (nu_max varies by cascade). In clean nominal renders, the dominant peak pins near
  E_F (|E| < 3 meV) after each reset, drifts to negative energy, then jumps back to E_F. Resets lie at
  nu ~ 1.3-1.45, 2.3-2.6 and 3.0-3.75 and move with all three parameters (e.g. th1.04 r0.8: eps4 1.42/2.58/3.63,
  eps10 1.32/2.48/3.21; th1.04 eps6: r0.7 1.32/2.27/3.00, r0.9 1.42/2.58/3.74). Excursion depth before reset is
  ~ -45 meV at eps4 and ~ -25 meV at eps10. Argmax tracking also flips sign at nu=0 (symmetric pair), which must not
  be mistaken for a reset. Interpretation: geometry alone is likely degenerate across (theta, eps, r); energy
  depth adds an eps-dominated axis. Follow-up: E2 visual inspection of clean and distorted maps.

## E2 · 8047bf02de244e928b8502a96edbf6ba · visual inspection of clean renders and training draws

- Plan (written 2026-12-17T08:38:40Z, before computing): exploratory. Inspect 12 clean fine-gate renders and
  the first hard-level draw of each profile among training indices [0, 48) (fitting partition). Purpose:
  extraction design only (support, smoothing, ridge rules). Command
  `.venv/bin/python approaches/a3/explore_maps.py scratch/a3/e2_maps.png`. Git SHA
  `99856e0669b3e840ba6bcc655dea6bd5763c4493`. Output PNG kept in ignored scratch.
- Status complete, 11.8 s wall, 237 MiB. Result (descriptive): every map shows a sawtooth of descending branches
  with a pinned plateau at E_F inside each cycle and an upward reset to E_F near nu ~ 1.3-1.45 and 2.3-2.6; the
  structure is visible under all four hard profiles (warm-broad blurs, miscalibrated shifts and stretches the
  gate axis). Design consequences: dominant-ridge tracking per side with energy flip on g < 0, reset windows by
  nominal filling, cycle-1 anchoring between R1 and R2, support |g| <= 28 V.

## E3 · 0063c5160c5c41e5b8932f4bb2138cdf · reference feature table (theory only, extractor v1)

- Plan (written 2026-12-17T08:46:13Z, before computing): exploratory, theory only. Render the 86 clean references at four gate
  phases and report per-feature template completeness and ranges with extractor v1 (`approaches/a3/extract.py`).
  Hypothesis: all core features are defined for all 86 templates on the |g| <= 28 V support. Command
  `.venv/bin/python approaches/a3/featurize.py refs scratch/a3/refs_v1.npz`. Git SHA: commit below.

## T0 · 65ef06ef4006418b84518f722e2856f2 · timing on the first 24 fitting draws

- Plan (written 2026-12-17T08:46:13Z, before computing): training, indices [0, 24) of the fitting partition, as prescribed for
  timing. Measures generation and extraction time per draw and baseline build/prediction cost to decide prefixes.
  Command `.venv/bin/python approaches/a3/featurize.py train 0 24 scratch/a3/t0.npz --baseline`. Outcome metrics
  are not reviewed in this job (timing only).
- E3 v1 status complete, 17.8 s wall (refs 13.5 s), 237 MiB. Result: R2 and all cycle-1 features missing for
  2/86 templates (th1.00 and th1.02, r=0.9, eps=4: R2 at 27.5-28.5 V, confirmation window outside 28 V);
  same-column gaps S1/S2 resolved for only 52/86 and 68/86 templates; W0 81/86 (plateau-0 start at the 2 V search
  bound). A debug pass (E3b, 3.7 s, same ID) printed ridge trajectories of the failing templates.
- Deviation (2026-12-17T08:48:10Z, before any training outcome review): extractor v2. (i) Clean references use an extended
  landmark support |g| <= 34 V (REF_CFG; nu <= 3.58, inside every theory range, no clipped endpoint) while
  fallback summaries stay on |g| <= 28 V; queries keep |g| <= 28 V and a query R2 beyond 28 V is censored.
  (ii) Add the adjacent-column reset jump J_k (always defined with a reset) as the primary energy-gap observable;
  S_k kept as a diagnostic, per the goal's "prefer a simpler observable" clause. (iii) Plateau-0 search from
  0.5 V; plateau-0 and e_ref1 no longer require R2. (iv) R2 - R1 <= 15 V guard. Re-run E3 as v2 below.
- E3 v2 status complete, 14.8 s wall: all features except diagnostic S1 (52/86) and S2 (68/86) complete for all
  86 templates. Output `scratch/a3/refs_v2.npz` (ignored).
- T0 status complete, 7.6 s wall: generation 33 ms/draw, extraction 3.1 ms mean (max 3.5 ms), baseline build
  ~5 s. Decision (timing only): use the full fitting [0, 1032) and diagnostic [1032, 1548) partitions; no prefix.
  Worker projection for 240 maps: ~15 s reference build + 240 x ~4 ms, far inside the 30 min timeout.

## T1 · d1863e7506b14a4f9b4113e096554774 · fitting partition features, robust scales and in-sample development check

- Plan (written 2026-12-17T08:49:46Z, before computing): training, fitting partition [0, 1032) (86 complete 12-draw blocks).
  (a) `featurize.py train 0 1032 scratch/a3/fit_feats.npz --baseline`; (b) `fit.py scratch/a3/refs_v2.npz
  scratch/a3/fit_feats.npz scratch/a3/fit_v2.json` (per-feature median bias and 1.4826 MAD scale with resolution
  floors, residual correlation); (c) `evaluate_train.py ... scratch/a3/fit_eval.json` scoring all seven predeclared
  variants and the official baseline on the same draws. Scores in (c) are in-sample for the scales and are
  development evidence only. Seeds: none (deterministic). Hypothesis: features are available on most draws and
  scales are of the order of the template spread; no performance hypothesis is assumed.
- T1 (extractor v2) status complete. (a) 51.4 s wall incl. baseline on the same draws, 237 MiB; generation
  34.3 s, extraction 3.5 ms/draw. (b) 0.5 s. Availability on [0, 1032): R1 1.000, cycle-1 features 0.986,
  plateau-0 0.984-0.997, S1 0.576, S2 0.786. Fit JSON sha256 `88100a66...b783` (scratch). (c) 1.0 s. In-sample
  weighted near-hit S on the fitting partition: baseline 0.846, core 0.863, absolute 0.799, energy 0.867,
  geometry 0.396, no_pin 0.808, asym 0.847, alternative 0.883 (n=1032, 344 per level). Interpretation:
  development evidence only (scales fitted on these draws). No design change was made from these numbers.
- Superseded (2026-12-17T08:53:42Z): the A3 unit test `test_finite_resolution` failed (toy R1 error 0.83 V at 1 V sampling).
  Cause: `find_resets` accepted a two-column bracket (i, i+2) before testing the tighter (i+1, i+2) pair, biasing
  resets inward by half a column on both templates and draws. Fix = extractor v3 (prefer one-column brackets;
  two-column only when neither inner pair is a reset). The fix was motivated by the test, not by outcomes; T1 v2
  numbers above were seen before the fix and are disclosed. Configs written from fit v2 were never committed
  and are regenerated from v3.

## T1v3 · 13c2059413544ea99d9b21e965967c2a · references, fitting features and fit with extractor v3

- Plan (written 2026-12-17T08:53:42Z, before computing): identical commands to T1 with extractor v3, outputs
  `scratch/a3/refs_v3.npz`, `scratch/a3/fit_feats_v3.npz`, `scratch/a3/fit_v3.json`, `scratch/a3/fit_eval_v3.json`;
  then regenerate configs/a3/*.json and re-run the A3 tests. Same partition [0, 1032), no seeds.
- T1v3 status complete. refs 18.9 s (all features complete for 86/86 templates except diagnostic S1 73/86,
  S2 72/86); featurize 52.8 s incl. baseline; fit 0.3 s; eval 0.8 s; peak RSS 237 MiB. Fit JSON sha256
  `f7c25d92a0e3a0de49a7d31583eb4246497fbf6a39bffcfa9b9446ad4795e120` (curated copy in
  `results/curated/a3/fit_v3.json`). Availability on [0, 1032): R1, J1, dep1, epin 1.000; cycle-1 features 0.986;
  plateau-0 0.984-0.997; S1 0.834; S2 0.828. Fallback rates (core): geometry 1.4 %, weight 1.4 %, energy 0 %;
  default rule 0 %. In-sample S (scales fitted on these draws, development only): baseline 0.846, core 0.890,
  absolute 0.814, energy 0.858, geometry 0.403, no_pin 0.852, asym 0.867, alternative 0.920.
- A3 tests after config regeneration: 15/15 pass (18.0 s).

## D1 · 24ca5f55024c45e580ab1708a3d812bc · diagnostic partition [1032, 1548): paired scores and audit (locked configs)

- Plan (written 2026-12-17T08:57:28Z, before computing; configs locked at `34c28333fe0b6ae5af055f46a9315a6220116259`):
  training diagnostic partition [1032, 1548) (43 complete blocks, 172 per level, 43 per level x profile),
  first and only use. (a) `featurize.py train 1032 1548 scratch/a3/diag_feats.npz --baseline`;
  (b) `evaluate_train.py refs_v3.npz diag_feats.npz fit_v3.json diag_eval.json --boot`: all seven variants and
  the official baseline on identical draws; paired percentile bootstrap of Delta S (variant - baseline),
  within-level resampling, 10,000 replicates, seed 3103; (c) `audit.py refs_v3.npz diag_feats.npz fit_v3.json
  audit_diag.json`: H1/H2 audit as preregistered. Comparator: baseline/official (seed-free). Hypotheses: H1-H3
  as in prereg.md; no performance gain assumed. No design change follows except a disclosed bug fix before
  tuning.
- D1 status complete. (a) 27.4 s (generation 16.0 s, extraction 3.4 ms/draw, incl. baseline); (b) 4.3 s;
  (c) 38.1 s; peak RSS 237 MiB. n = 516 (172 per level, 43 per level x profile). Curated aggregates:
  `results/curated/a3/diag_eval.json` (sha256 6f348ff0...ab6c), `results/curated/a3/audit_diag.json`
  (sha256 142680f2...70d9). No per-draw rows exported.
- Scores (held-out training diagnostic; weighted near S; Delta S vs baseline with paired 95% percentile interval,
  10,000 within-level resamples, seed 3103): baseline 0.856 (near 172/156/133 of 172 easy/medium/hard);
  core 0.883, +0.027 [-0.017, +0.072]; absolute 0.838, -0.017 [-0.060, +0.025]; energy 0.897, +0.042
  [-0.005, +0.088]; geometry 0.357, -0.499 [-0.552, -0.443]; no_pin 0.850, -0.006 [-0.053, +0.043]; asym 0.876,
  +0.020 [-0.022, +0.064]; alternative 0.917, +0.061 [+0.019, +0.105]. Core is worse than baseline on easy
  (166 vs 172) and better on medium (164 vs 156) and hard (139 vs 133). Fallback: geometry and weight 1.6 % each
  (cycle-1 R2 censored), energy 0 %, default 0 %.
- Audit highlights (training descriptive): energy observables carry nearly all eps and r information (single-
  feature truth-vs-neighbour discrimination: J1 eps 0.977, de85 eps 0.952, J2 r 0.929); theta is weakest for
  every feature (best J2 0.819) and is the weak Jacobian direction (|v_theta| ~ 0.89 for core and absolute);
  relative geometry alone has a rank-deficient Jacobian on >= 10 % of templates (q10 smallest singular value 0).
  H2: relative minus absolute discrimination on miscalibrated / mixed draws - energy theta +0.089 [+0.027,
  +0.151] / +0.101 [+0.031, +0.171], eps +0.078 [+0.043, +0.116] / +0.066 [+0.035, +0.101], r inconclusive;
  geometry eps +0.062 [+0.016, +0.112] / +0.031 [-0.023, +0.085], theta and r inconclusive (r slightly negative).
  Mirror diagnostic (kept separate): paired R1/R2 ratio available 0.96, no pairing errors (|residual| > 0.05),
  median |residual| 0.007-0.009 on miscalibrated/mixed versus 0.019 one-sided.
- Interpretation: on fresh draws of known templates the feature matcher is competitive with the baseline; only
  alternative's interval excludes zero. This is training evidence about these draws, not a tuning or generalization
  claim. No design change follows from D1.

## Tuning looks (8 of 8, cap reached) · runner records

- Run at revision `607b47c084a9b78bef5478908a04c9aeb357a139` (method sources and configs identical to the lock),
  identical inputs_sha256 `569d37a6...4286`. Notes per run in `notes/a3/<run-id>.md`; curated copies with
  completed interpretation in `results/curated/a3/tune/`. S: baseline 0.825 (20090005Z-db076d4e), core 0.983
  (20090019Z-2fd0001f), absolute 0.883 (20090041Z-ca216224), energy 0.942 (20090101Z-a77c5a47), geometry 0.367
  (20090122Z-1d62eb05), no_pin 0.925 (20090143Z-72fd92a1), asym 0.967 (20090203Z-660fa82a), alternative 0.950
  (20090223Z-2d4269cc). All complete, no failures, no rerolls. Wall 12.3-20.7 s each (incl. runner overhead).

## F1 · 09ed12823af744379409f34a5aec8408 · curated figures v1

- Plan (written 2026-12-17T09:05:11Z, before computing): `.venv/bin/python approaches/a3/figures.py` regenerates
  figures/curated/a3/fig1-fig4 (PDF + 200 dpi PNG) from curated aggregates (audit_diag, diag_eval, tune records)
  and one clean theory render per eps for fig 4. No per-case data. Rights: figures show derived aggregates of the
  public IPT theory grid and A3's own synthetic draws; no experimental (Xiao 2026, Yu 2022) or third-party images.
- F1 status complete: 19.3 s, re-rendered after layout fixes (17.2 s) and once more from the committed script after the B = 0 caption note (F1-figures-r3). Outputs
  figures/curated/a3/fig1-fig4 (.pdf vector, .png 200 dpi), each < 0.4 MB.

## Q1 · e2359c10e8a745b7874a70663580484e · qualitative CT-QMC structural check (after lock)

- Plan (written 2026-12-17T09:07:14Z, before computing): apply the locked extractor (REF_CFG, four phases) to public CT-QMC
  `theory/qmc/cascade_plot_2` (THF, strain 0, 11.6 K, symmetric, total local A) rendered exactly like a reference,
  and compare core and selected raw features with the range of the 86 IPT references. Unmatched conditions known
  in advance: the parameter point (theta, eps, w0/w1) is not stated in the README or for_ai.pdf; observable is total
  A rather than f-projected. Therefore qualitative only, no attribution to the solver, no parameter prediction
  reported, no use in fitting or selection. Command `.venv/bin/python approaches/a3/qmc_check.py
  scratch/a3/refs_v3.npz scratch/a3/qmc_check.json`.
- Q1 status complete, 5.0 s, 129 MiB. CT-QMC grid nu -3.9995..4.0012 (325 points), w step 0.5 meV, +-250 meV.
  Landmarks resolved (R1 11.25 V, R2 21.6 V, plateaus) but 15 of 19 checked features fall outside the IPT
  reference range (e.g. P1 0.735 vs <= 0.511, J1 18.9 vs >= 22.1 meV, R1 11.25 vs >= 12.9 V, Lb 0.245 vs
  <= 0.177). Interpretation: qualitative only; parameters unverified and observable mismatched, so no solver
  attribution. Curated: `results/curated/a3/qmc_check.json`. Not used for any setting.

## Handoff checks (2026-12-17)

- Final A3 tests 15/15 pass (21.6 s) and theory check passes at the handoff revision; worker-staged sources and
  configs unchanged since the lock `34c2833` (empty `git diff 34c2833 HEAD` on method, extract, refs, matcher,
  variants, tests and configs).
- Unwrapped helper calls (not in the wrapper ledger, each < 1 s, total < 10 s): UUID generation, two
  `make_configs.py` invocations, record/table summaries and note generation from curated aggregates.
